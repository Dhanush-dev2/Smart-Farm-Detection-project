"""Core backend service layer wrapping SFIDS modules safely for HTTP/WS use.

Reuses the existing Database, EventManager, DecisionEngine, ObjectDetector and
LocalAlertSystem without modifying them. Adds:
  * thread-safe locking around AI inference + cooldown evaluation
  * persistent ESP32 / IoT device registry table (``backend_devices``)
  * path-traversal-safe image lookup
  * richer aggregate statistics for dashboards
"""
from __future__ import annotations

import base64
from contextlib import contextmanager
import sqlite3
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from core.event_manager import EventManager
from database.db import Database, DatabaseError
from detection.image_processing import ImageProcessingError, encode_jpeg
from detection.object_detection import ObjectDetector
from utils.config import BASE_DIR, ensure_directories, resolve_path
from .config import BackendConfig
from .schemas import serialize_event
from .ws_manager import EventBroadcaster


class BackendService:
    """Shared stateful service container attached to ``app.state.service``."""

    def __init__(
        self,
        config: BackendConfig,
        db: Database | None = None,
        event_manager: EventManager | None = None,
    ) -> None:
        ensure_directories()
        self.config = config
        self.started_at = time.monotonic()
        self.db = db or Database(config.db_path)
        if event_manager is not None:
            self.event_manager = event_manager
        elif config.auto_load_model:
            self.event_manager = EventManager(db=self.db)
        else:
            unloaded_detector = ObjectDetector(
                self.db.get_model_path(),
                self.db.get_float("confidence_threshold", 0.45),
            )
            self.event_manager = EventManager(db=self.db, detector=unloaded_detector)
        self.broadcaster = EventBroadcaster()
        self._pipeline_lock = threading.Lock()
        self._init_device_table()

    # ------------------------------------------------------------ device DB
    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db.db_path), timeout=10)
        conn.row_factory = sqlite3.Row
        return conn

    @contextmanager
    def _session(self):
        conn = self._connect()
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_device_table(self) -> None:
        try:
            with self._session() as conn:
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS backend_devices (
                        device_id TEXT PRIMARY KEY,
                        name TEXT NOT NULL DEFAULT '',
                        ip_address TEXT NOT NULL DEFAULT '',
                        firmware TEXT NOT NULL DEFAULT '',
                        rssi INTEGER,
                        last_seen TEXT NOT NULL,
                        last_seen_epoch REAL NOT NULL,
                        last_motion_at TEXT,
                        last_event_id INTEGER,
                        motion_count INTEGER NOT NULL DEFAULT 0,
                        upload_count INTEGER NOT NULL DEFAULT 0
                    )
                    """
                )
        except sqlite3.Error as exc:
            raise DatabaseError(f"Could not initialize device registry: {exc}") from exc

    def record_device_heartbeat(
        self,
        device_id: str,
        *,
        name: str = "",
        ip_address: str = "",
        firmware: str = "",
        rssi: int | None = None,
        motion: bool = False,
        upload: bool = False,
        event_id: int | None = None,
    ) -> dict[str, Any]:
        """Register or update an ESP32-CAM / IoT device in SQLite."""
        now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        now_epoch = time.time()
        with self._session() as conn:
            existing = conn.execute(
                "SELECT * FROM backend_devices WHERE device_id = ?", (device_id,)
            ).fetchone()
            if existing is None:
                conn.execute(
                    """
                    INSERT INTO backend_devices
                        (device_id, name, ip_address, firmware, rssi,
                         last_seen, last_seen_epoch, last_motion_at,
                         last_event_id, motion_count, upload_count)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        device_id,
                        name or device_id,
                        ip_address,
                        firmware,
                        rssi,
                        now_str,
                        now_epoch,
                        now_str if motion else None,
                        event_id,
                        1 if motion else 0,
                        1 if upload else 0,
                    ),
                )
            else:
                conn.execute(
                    """
                    UPDATE backend_devices
                    SET name = ?,
                        ip_address = ?,
                        firmware = ?,
                        rssi = ?,
                        last_seen = ?,
                        last_seen_epoch = ?,
                        last_motion_at = ?,
                        last_event_id = ?,
                        motion_count = motion_count + ?,
                        upload_count = upload_count + ?
                    WHERE device_id = ?
                    """,
                    (
                        name or existing["name"],
                        ip_address or existing["ip_address"],
                        firmware or existing["firmware"],
                        rssi if rssi is not None else existing["rssi"],
                        now_str,
                        now_epoch,
                        now_str if motion else existing["last_motion_at"],
                        event_id if event_id is not None else existing["last_event_id"],
                        1 if motion else 0,
                        1 if upload else 0,
                        device_id,
                    ),
                )
            row = conn.execute(
                "SELECT * FROM backend_devices WHERE device_id = ?", (device_id,)
            ).fetchone()
        return self._serialize_device(row, now_epoch)

    def list_devices(self) -> list[dict[str, Any]]:
        now_epoch = time.time()
        with self._session() as conn:
            rows = conn.execute(
                "SELECT * FROM backend_devices ORDER BY last_seen_epoch DESC"
            ).fetchall()
        return [self._serialize_device(row, now_epoch) for row in rows]

    def _serialize_device(self, row: sqlite3.Row, now_epoch: float) -> dict[str, Any]:
        age_s = max(0.0, now_epoch - float(row["last_seen_epoch"]))
        return {
            "device_id": row["device_id"],
            "name": row["name"],
            "ip_address": row["ip_address"],
            "firmware": row["firmware"],
            "rssi": row["rssi"],
            "last_seen": row["last_seen"],
            "last_motion_at": row["last_motion_at"],
            "last_event_id": row["last_event_id"],
            "motion_count": int(row["motion_count"]),
            "upload_count": int(row["upload_count"]),
            "seconds_since_seen": round(age_s, 1),
            "online": age_s <= self.config.device_online_timeout_s,
        }

    # ------------------------------------------------------------ detection
    def detect_image_bytes(
        self,
        data: bytes,
        *,
        source: str = "API Upload",
        force_save: bool = True,
        trigger_alert: bool | None = None,
        include_annotated_b64: bool = False,
        filename: str = "upload.jpg",
    ) -> dict[str, Any]:
        """Run the full SFIDS pipeline safely under a lock."""
        use_sound = (
            self.config.trigger_local_sound
            if trigger_alert is None
            else (bool(trigger_alert) and self.config.trigger_local_sound)
        )
        with self._pipeline_lock:
            result = self.event_manager.process_image_bytes(
                data,
                source=source,
                force_save=force_save,
                trigger_alert=use_sound,
                filename=filename,
            )

        if not result.get("success"):
            return {
                "success": False,
                "error": result.get("error") or "Detection failed.",
                "detections": [],
                "decision": None,
                "event": None,
                "event_id": None,
                "alert": None,
                "suppressed": False,
                "image_saved": False,
                "inference_ms": 0.0,
            }

        annotated_b64: str | None = None
        annotated_jpeg: bytes | None = None
        annotated_frame = result.get("annotated")
        if annotated_frame is not None and include_annotated_b64:
            try:
                annotated_jpeg = encode_jpeg(annotated_frame)
                annotated_b64 = base64.b64encode(annotated_jpeg).decode("ascii")
            except ImageProcessingError:
                annotated_b64 = None

        event_dict = result.get("event")
        serialized_event = serialize_event(event_dict) if event_dict else None

        # Always attach alert metadata for living-being intrusions even when
        # server-side Windows sound playback is disabled.
        decision = result.get("decision") or {}
        alert_obj = result.get("alert")
        if alert_obj is None and serialized_event is not None and decision.get("is_intrusion"):
            alert_obj = self.event_manager.alert_system.build_alert(
                decision, timestamp=serialized_event.get("timestamp")
            )

        payload: dict[str, Any] = {
            "success": True,
            "error": None,
            "inference_ms": result.get("inference_ms", 0.0),
            "detections": result.get("detections", []),
            "decision": decision,
            "event_id": result.get("event_id"),
            "event": serialized_event,
            "image_path": result.get("image_path"),
            "image_url": serialized_event.get("image_url") if serialized_event else None,
            "image_saved": bool(result.get("image_saved")),
            "suppressed": bool(result.get("suppressed")),
            "alert": alert_obj,
            "sound_played": bool(result.get("sound_played")),
        }
        if include_annotated_b64:
            payload["annotated_image_base64"] = annotated_b64
            payload["annotated_content_type"] = "image/jpeg" if annotated_b64 else None
        return payload

    def detect_image_annotated_jpeg(
        self,
        data: bytes,
        *,
        source: str = "API Upload",
        force_save: bool = True,
    ) -> tuple[bool, bytes | None, dict[str, Any]]:
        """Run detection and return raw annotated JPEG bytes + metadata."""
        with self._pipeline_lock:
            result = self.event_manager.process_image_bytes(
                data,
                source=source,
                force_save=force_save,
                trigger_alert=self.config.trigger_local_sound,
            )
        if not result.get("success") or result.get("annotated") is None:
            return False, None, {"error": result.get("error") or "Detection failed."}
        jpeg = encode_jpeg(result["annotated"])
        decision = result.get("decision") or {}
        meta = {
            "event_id": result.get("event_id"),
            "event_type": decision.get("event_type", ""),
            "detection_status": decision.get("detection_status", ""),
            "object_count": decision.get("object_count", 0),
            "suppressed": bool(result.get("suppressed")),
            "inference_ms": result.get("inference_ms", 0.0),
        }
        return True, jpeg, meta

    # -------------------------------------------------------------- images
    def resolve_safe_image_path(self, rel_path: str) -> Path | None:
        """Resolve an event image path only if it stays inside allowed roots."""
        if not rel_path:
            return None
        candidate = resolve_path(rel_path).resolve()
        allowed_roots = [
            BASE_DIR.resolve(),
            self.db.get_image_dir().resolve(),
        ]
        for root in allowed_roots:
            try:
                candidate.relative_to(root)
                return candidate if candidate.exists() and candidate.is_file() else None
            except ValueError:
                continue
        return None

    # --------------------------------------------------------------- stats
    def get_rich_stats(self) -> dict[str, Any]:
        stats = self.db.get_stats()
        latest = stats.get("latest_event")
        by_type: dict[str, int] = {
            "HUMAN_INTRUSION": 0,
            "ANIMAL_INTRUSION": 0,
            "MIXED_INTRUSION": 0,
            "NO_RELEVANT_INTRUSION": 0,
        }
        today_str = datetime.now().strftime("%Y-%m-%d")
        today_events = 0
        today_intrusions = 0
        try:
            with self._session() as conn:
                for row in conn.execute(
                    "SELECT event_type, COUNT(*) AS cnt FROM detection_events "
                    "GROUP BY event_type"
                ).fetchall():
                    by_type[row["event_type"]] = int(row["cnt"])
                today_row = conn.execute(
                    """
                    SELECT
                        COUNT(*) AS total,
                        COALESCE(SUM(CASE WHEN event_type != 'NO_RELEVANT_INTRUSION'
                                     THEN 1 ELSE 0 END), 0) AS intrusions
                    FROM detection_events
                    WHERE substr(timestamp, 1, 10) = ?
                    """,
                    (today_str,),
                ).fetchone()
                today_events = int(today_row["total"])
                today_intrusions = int(today_row["intrusions"])
        except sqlite3.Error:
            pass

        return {
            "total_events": stats["total_events"],
            "total_intrusions": stats["total_intrusions"],
            "total_human": stats["total_human"],
            "total_animal": stats["total_animal"],
            "total_other": stats["total_other"],
            "by_event_type": by_type,
            "today": {
                "date": today_str,
                "events": today_events,
                "intrusions": today_intrusions,
            },
            "latest_event": serialize_event(latest) if latest else None,
        }

    # -------------------------------------------------------------- health
    def health(self) -> dict[str, Any]:
        db_ok = True
        try:
            with self._session() as conn:
                conn.execute("SELECT 1").fetchone()
        except sqlite3.Error:
            db_ok = False
        model = self.event_manager.detector.status()
        return {
            "status": "ok" if db_ok else "degraded",
            "service": "SFIDS Backend API",
            "version": self.config.version,
            "uptime_s": round(time.monotonic() - self.started_at, 1),
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "db_ok": db_ok,
            "model_loaded": bool(model.get("loaded")),
            "auth_enabled": self.config.auth_enabled,
        }

    def status(self) -> dict[str, Any]:
        devices = self.list_devices()
        online_devices = sum(1 for d in devices if d["online"])
        return {
            **self.health(),
            "pipeline": self.event_manager.status(),
            "stats": self.get_rich_stats(),
            "devices": {
                "total": len(devices),
                "online": online_devices,
            },
            "websocket_clients": self.broadcaster.client_count,
            "max_upload_mb": round(self.config.max_upload_bytes / (1024 * 1024), 2),
        }
