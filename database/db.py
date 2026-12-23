"""SQLite database layer for SFIDS.

Stores detection events and persistent system settings. Every public method
catches sqlite errors and raises DatabaseError with a readable message, so the
UI can show an error instead of crashing.
"""
from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from dataclasses import dataclass, asdict
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable

from utils.config import DATABASE_PATH, DEFAULT_SETTINGS, resolve_path

EVENT_TYPES = (
    "HUMAN_INTRUSION",
    "ANIMAL_INTRUSION",
    "MIXED_INTRUSION",
    "NO_RELEVANT_INTRUSION",
)

# Mapping from UI category filter to SQL condition.
CATEGORY_FILTERS = {
    "all": "1=1",
    "human": "human_count > 0",
    "animal": "animal_count > 0",
    "other": "other_count > 0",
    "intrusion": "event_type != 'NO_RELEVANT_INTRUSION'",
}

EVENT_COLUMNS = (
    "event_id",
    "timestamp",
    "event_type",
    "object_class",
    "confidence",
    "object_count",
    "image_path",
    "source",
    "detection_status",
    "human_count",
    "animal_count",
    "other_count",
)


class DatabaseError(RuntimeError):
    """Raised when a database operation fails."""


@dataclass
class EventRecord:
    event_id: int | None = None
    timestamp: str = ""
    event_type: str = ""
    object_class: str = ""
    confidence: float = 0.0
    object_count: int = 0
    image_path: str = ""
    source: str = ""
    detection_status: str = ""
    human_count: int = 0
    animal_count: int = 0
    other_count: int = 0

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["image_abs_path"] = str(resolve_path(self.image_path)) if self.image_path else ""
        return data


class Database:
    """Small SQLite wrapper. Creates one short-lived connection per operation."""

    def __init__(self, db_path: str | Path | None = None):
        self.db_path = Path(db_path) if db_path else DATABASE_PATH
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.initialize()

    # ------------------------------------------------------------------ setup
    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=10)
        conn.row_factory = sqlite3.Row
        return conn

    @contextmanager
    def _session(self):
        """Open a short-lived connection, commit on success and always close it."""
        conn = self._connect()
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def initialize(self) -> None:
        """Create tables and default settings if they do not exist."""
        try:
            with self._session() as conn:
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS detection_events (
                        event_id INTEGER PRIMARY KEY AUTOINCREMENT,
                        timestamp TEXT NOT NULL,
                        event_type TEXT NOT NULL,
                        object_class TEXT NOT NULL DEFAULT '',
                        confidence REAL NOT NULL DEFAULT 0,
                        object_count INTEGER NOT NULL DEFAULT 0,
                        image_path TEXT NOT NULL DEFAULT '',
                        source TEXT NOT NULL DEFAULT '',
                        detection_status TEXT NOT NULL DEFAULT '',
                        human_count INTEGER NOT NULL DEFAULT 0,
                        animal_count INTEGER NOT NULL DEFAULT 0,
                        other_count INTEGER NOT NULL DEFAULT 0
                    )
                    """
                )
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS system_settings (
                        setting_id INTEGER PRIMARY KEY AUTOINCREMENT,
                        setting_name TEXT NOT NULL UNIQUE,
                        setting_value TEXT NOT NULL
                    )
                    """
                )
                conn.execute(
                    "CREATE INDEX IF NOT EXISTS idx_events_timestamp "
                    "ON detection_events(timestamp)"
                )
                for name, value in DEFAULT_SETTINGS.items():
                    conn.execute(
                        "INSERT OR IGNORE INTO system_settings "
                        "(setting_name, setting_value) VALUES (?, ?)",
                        (name, str(value)),
                    )
        except sqlite3.Error as exc:
            raise DatabaseError(f"Could not initialize database: {exc}") from exc

    # ----------------------------------------------------------------- events
    def insert_event(self, event: dict[str, Any] | EventRecord) -> int:
        """Insert one detection event and return its new event_id."""
        data = event.to_dict() if isinstance(event, EventRecord) else dict(event)
        data.setdefault("timestamp", datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
        data.setdefault("event_type", "NO_RELEVANT_INTRUSION")
        data.setdefault("object_class", "")
        data.setdefault("confidence", 0.0)
        data.setdefault("object_count", 0)
        data.setdefault("image_path", "")
        data.setdefault("source", "")
        data.setdefault("detection_status", "")
        data.setdefault("human_count", 0)
        data.setdefault("animal_count", 0)
        data.setdefault("other_count", 0)
        try:
            with self._session() as conn:
                cur = conn.execute(
                    """
                    INSERT INTO detection_events
                        (timestamp, event_type, object_class, confidence,
                         object_count, image_path, source, detection_status,
                         human_count, animal_count, other_count)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        data["timestamp"],
                        data["event_type"],
                        data["object_class"],
                        float(data["confidence"]),
                        int(data["object_count"]),
                        data["image_path"],
                        data["source"],
                        data["detection_status"],
                        int(data["human_count"]),
                        int(data["animal_count"]),
                        int(data["other_count"]),
                    ),
                )
                return int(cur.lastrowid)
        except (sqlite3.Error, ValueError, TypeError) as exc:
            raise DatabaseError(f"Could not save detection event: {exc}") from exc

    def get_events(
        self,
        category: str = "all",
        date_from: str | None = None,
        date_to: str | None = None,
        limit: int | None = None,
    ) -> list[EventRecord]:
        """Return detection events, newest first, with optional filters.

        category: one of CATEGORY_FILTERS keys.
        date_from / date_to: 'YYYY-MM-DD' strings, inclusive.
        """
        condition = CATEGORY_FILTERS.get(category, CATEGORY_FILTERS["all"])
        clauses = [condition]
        params: list[Any] = []
        if date_from:
            clauses.append("substr(timestamp, 1, 10) >= ?")
            params.append(date_from)
        if date_to:
            clauses.append("substr(timestamp, 1, 10) <= ?")
            params.append(date_to)
        query = (
            f"SELECT {', '.join(EVENT_COLUMNS)} FROM detection_events "
            f"WHERE {' AND '.join(clauses)} ORDER BY event_id DESC"
        )
        if limit is not None:
            query += " LIMIT ?"
            params.append(int(limit))
        try:
            with self._session() as conn:
                rows = conn.execute(query, params).fetchall()
            return [EventRecord(**{k: row[k] for k in EVENT_COLUMNS}) for row in rows]
        except sqlite3.Error as exc:
            raise DatabaseError(f"Could not read detection history: {exc}") from exc

    def get_event(self, event_id: int) -> EventRecord | None:
        try:
            with self._session() as conn:
                row = conn.execute(
                    f"SELECT {', '.join(EVENT_COLUMNS)} FROM detection_events "
                    "WHERE event_id = ?",
                    (int(event_id),),
                ).fetchone()
            return EventRecord(**{k: row[k] for k in EVENT_COLUMNS}) if row else None
        except sqlite3.Error as exc:
            raise DatabaseError(f"Could not read event {event_id}: {exc}") from exc

    def delete_event(self, event_id: int) -> bool:
        """Delete one event row. Returns True if a row was removed."""
        try:
            with self._session() as conn:
                cur = conn.execute(
                    "DELETE FROM detection_events WHERE event_id = ?", (int(event_id),)
                )
                return cur.rowcount > 0
        except sqlite3.Error as exc:
            raise DatabaseError(f"Could not delete event {event_id}: {exc}") from exc

    def clear_events(self) -> int:
        """Delete all events. Returns the number of deleted rows."""
        try:
            with self._session() as conn:
                cur = conn.execute("DELETE FROM detection_events")
                return cur.rowcount
        except sqlite3.Error as exc:
            raise DatabaseError(f"Could not clear detection history: {exc}") from exc

    # ------------------------------------------------------------------ stats
    def get_stats(self) -> dict[str, Any]:
        """Aggregate dashboard statistics from the database."""
        empty = {
            "total_events": 0,
            "total_intrusions": 0,
            "total_human": 0,
            "total_animal": 0,
            "total_other": 0,
            "latest_event": None,
        }
        try:
            with self._session() as conn:
                row = conn.execute(
                    """
                    SELECT
                        COUNT(*) AS total_events,
                        COALESCE(SUM(CASE WHEN event_type != 'NO_RELEVANT_INTRUSION'
                                     THEN 1 ELSE 0 END), 0) AS total_intrusions,
                        COALESCE(SUM(human_count), 0) AS total_human,
                        COALESCE(SUM(animal_count), 0) AS total_animal,
                        COALESCE(SUM(other_count), 0) AS total_other
                    FROM detection_events
                    """
                ).fetchone()
                latest = conn.execute(
                    f"SELECT {', '.join(EVENT_COLUMNS)} FROM detection_events "
                    "ORDER BY event_id DESC LIMIT 1"
                ).fetchone()
            stats = dict(empty)
            stats.update(
                total_events=int(row["total_events"]),
                total_intrusions=int(row["total_intrusions"]),
                total_human=int(row["total_human"]),
                total_animal=int(row["total_animal"]),
                total_other=int(row["total_other"]),
                latest_event=(
                    EventRecord(**{k: latest[k] for k in EVENT_COLUMNS})
                    if latest
                    else None
                ),
            )
            return stats
        except sqlite3.Error:
            return empty

    # --------------------------------------------------------------- settings
    def get_setting(self, name: str, default: Any = None) -> Any:
        try:
            with self._session() as conn:
                row = conn.execute(
                    "SELECT setting_value FROM system_settings WHERE setting_name = ?",
                    (name,),
                ).fetchone()
            if row is not None:
                return row["setting_value"]
        except sqlite3.Error:
            pass
        if default is not None:
            return default
        return DEFAULT_SETTINGS.get(name)

    def set_setting(self, name: str, value: Any) -> None:
        try:
            with self._session() as conn:
                conn.execute(
                    """
                    INSERT INTO system_settings (setting_name, setting_value)
                    VALUES (?, ?)
                    ON CONFLICT(setting_name) DO UPDATE SET setting_value = excluded.setting_value
                    """,
                    (name, str(value)),
                )
        except sqlite3.Error as exc:
            raise DatabaseError(f"Could not save setting '{name}': {exc}") from exc

    def get_all_settings(self) -> dict[str, str]:
        settings = dict(DEFAULT_SETTINGS)
        try:
            with self._session() as conn:
                rows = conn.execute(
                    "SELECT setting_name, setting_value FROM system_settings"
                ).fetchall()
            settings.update({row["setting_name"]: row["setting_value"] for row in rows})
        except sqlite3.Error:
            pass
        return settings

    # -------------------------------------------------------- typed helpers
    def get_float(self, name: str, default: float | None = None) -> float:
        value = self.get_setting(name)
        try:
            return float(value)
        except (TypeError, ValueError):
            return float(default if default is not None else DEFAULT_SETTINGS.get(name, 0.0))

    def get_int(self, name: str, default: int | None = None) -> int:
        value = self.get_setting(name)
        try:
            return int(float(value))
        except (TypeError, ValueError):
            return int(default if default is not None else DEFAULT_SETTINGS.get(name, 0))

    def get_bool(self, name: str, default: bool | None = None) -> bool:
        value = self.get_setting(name)
        if value is None:
            return bool(default if default is not None else False)
        return str(value).strip().lower() in ("1", "true", "yes", "on")

    def get_image_dir(self) -> Path:
        return resolve_path(str(self.get_setting("image_storage_dir")))

    def get_model_path(self) -> Path:
        return resolve_path(str(self.get_setting("model_path")))

    def default_event_lookup(self, ids: Iterable[int]) -> list[EventRecord]:
        return [e for e in (self.get_event(i) for i in ids) if e is not None]
