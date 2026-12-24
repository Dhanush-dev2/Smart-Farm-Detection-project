"""Tests for the SFIDS free backend API service (REST + WebSocket + auth)."""
from __future__ import annotations

import cv2
import numpy as np
import pytest
from starlette.testclient import TestClient

from backend.config import BackendConfig
from backend.server import create_app
from core.decision_engine import DecisionEngine
from core.event_manager import EventManager
from tests.conftest import FakeDetector, make_detection


def _encode_png(frame: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".png", frame)
    assert ok
    return buf.tobytes()


@pytest.fixture()
def api_client(temp_db, sample_frame):
    detector = FakeDetector(
        [
            make_detection("cow", 0.91, (20, 20, 120, 160)),
            make_detection("person", 0.84, (130, 10, 220, 180)),
        ]
    )
    engine = DecisionEngine(cooldown_seconds=0.0)
    em = EventManager(db=temp_db, detector=detector, decision_engine=engine)
    cfg = BackendConfig(
        db_path=temp_db.db_path,
        auto_load_model=False,
        trigger_local_sound=False,
    )
    app = create_app(cfg, db=temp_db, event_manager=em)
    with TestClient(app) as client:
        yield client


def test_root_docs_openapi_and_health(api_client):
    r_root = api_client.get("/")
    assert r_root.status_code == 200
    assert r_root.json()["docs"] == "/docs"

    r_docs = api_client.get("/docs")
    assert r_docs.status_code == 200
    assert "SFIDS Backend API" in r_docs.text

    r_spec = api_client.get("/openapi.json")
    assert r_spec.status_code == 200
    assert r_spec.json()["openapi"] == "3.1.0"
    assert "/api/detect" in r_spec.json()["paths"]

    r_health = api_client.get("/api/health")
    assert r_health.status_code == 200
    body = r_health.json()
    assert body["status"] == "ok"
    assert body["db_ok"] is True
    assert body["auth_enabled"] is False


def test_detect_multipart_and_events_crud(api_client, sample_frame):
    png = _encode_png(sample_frame)
    r = api_client.post(
        "/api/detect?include_image=true&source=TestCam",
        files={"file": ("farm.png", png, "image/png")},
    )
    assert r.status_code == 200
    data = r.json()
    assert data["success"] is True
    assert data["decision"]["event_type"] == "MIXED_INTRUSION"
    assert data["decision"]["human_count"] == 1
    assert data["decision"]["animal_count"] == 1
    assert data["alert"] is not None
    assert data["annotated_image_base64"]
    event_id = data["event_id"]
    assert event_id is not None

    # Fetch single event
    r_one = api_client.get(f"/api/events/{event_id}")
    assert r_one.status_code == 200
    assert r_one.json()["source"] == "TestCam"
    assert r_one.json()["image_url"] == f"/api/events/{event_id}/image"

    # Fetch event image
    r_img = api_client.get(f"/api/events/{event_id}/image")
    assert r_img.status_code == 200
    assert r_img.headers["content-type"].startswith("image/")
    assert len(r_img.content) > 0

    # List events with category filter
    r_list = api_client.get("/api/events?category=animal&limit=10&offset=0")
    assert r_list.status_code == 200
    assert r_list.json()["total"] == 1

    # Stats reflect the recorded event
    r_stats = api_client.get("/api/stats")
    assert r_stats.status_code == 200
    assert r_stats.json()["total_events"] == 1
    assert r_stats.json()["total_intrusions"] == 1
    assert r_stats.json()["by_event_type"]["MIXED_INTRUSION"] == 1

    # Clear without confirm is blocked
    r_block = api_client.delete("/api/events")
    assert r_block.status_code == 400

    # Delete single event + image file
    r_del = api_client.delete(f"/api/events/{event_id}?delete_file=true")
    assert r_del.status_code == 200
    assert r_del.json()["deleted"] is True
    assert r_del.json()["file_removed"] is True

    assert api_client.get(f"/api/events/{event_id}").status_code == 404


def test_detect_raw_jpeg_and_annotated_endpoint(api_client, sample_frame):
    ok, buf = cv2.imencode(".jpg", sample_frame)
    assert ok
    jpeg = buf.tobytes()

    r = api_client.post(
        "/api/detect/annotated",
        content=jpeg,
        headers={"Content-Type": "image/jpeg"},
    )
    assert r.status_code == 200
    assert r.headers["content-type"] == "image/jpeg"
    assert r.headers["x-sfids-event-type"] == "MIXED_INTRUSION"
    assert len(r.content) > 100


def test_detect_rejects_invalid_payload(api_client):
    r_bad_ct = api_client.post("/api/detect", content=b"hello", headers={"Content-Type": "text/plain"})
    assert r_bad_ct.status_code == 400

    r_bad_img = api_client.post(
        "/api/detect",
        content=b"not-an-image",
        headers={"Content-Type": "image/jpeg"},
    )
    assert r_bad_img.status_code == 400


def test_settings_validation_and_persistence(api_client):
    r_get = api_client.get("/api/settings")
    assert r_get.status_code == 200
    assert "confidence_threshold" in r_get.json()["settings"]

    r_patch = api_client.patch(
        "/api/settings",
        json={"confidence_threshold": 0.62, "cooldown_seconds": 15, "alert_sound_name": "bell"},
    )
    assert r_patch.status_code == 200
    settings = r_patch.json()["settings"]
    assert float(settings["confidence_threshold"]) == pytest.approx(0.62)
    assert settings["cooldown_seconds"] == "15"
    assert settings["alert_sound_name"] == "bell"

    # Out of bounds & disallowed keys rejected
    assert api_client.patch("/api/settings", json={"confidence_threshold": 1.5}).status_code == 400
    assert api_client.patch("/api/settings", json={"alert_sound_name": "dubstep"}).status_code == 400
    assert api_client.patch("/api/settings", json={"model_path": "evil.pt"}).status_code == 400
    assert api_client.patch("/api/settings", json={"image_storage_dir": "../escape"}).status_code == 400


def test_categories_model_and_alert_sounds(api_client):
    r_cat = api_client.get("/api/categories")
    assert r_cat.status_code == 200
    assert "cow" in r_cat.json()["ANIMALS"]

    r_model = api_client.get("/api/model/status")
    assert r_model.status_code == 200
    assert r_model.json()["loaded"] is True

    r_sounds = api_client.get("/api/alerts/sounds")
    assert r_sounds.status_code == 200
    names = [s["name"] for s in r_sounds.json()["sounds"]]
    assert "chime" in names

    r_wav = api_client.get("/api/alerts/sounds/chime")
    assert r_wav.status_code == 200
    assert r_wav.headers["content-type"] == "audio/wav"

    assert api_client.get("/api/alerts/sounds/missing").status_code == 404


def test_esp32_device_endpoints_and_websocket(api_client, sample_frame):
    with api_client.websocket_connect("/ws/events") as ws:
        hello = ws.receive_json()
        assert hello["type"] == "connected"

        ws.send_text("ping")
        assert ws.receive_json() == {"type": "pong"}

        # Heartbeat
        r_hb = api_client.post(
            "/api/device/heartbeat",
            json={"device_id": "cam-north", "name": "North Gate", "rssi": -62, "firmware": "1.0"},
        )
        assert r_hb.status_code == 200
        assert r_hb.json()["device"]["online"] is True

        # PIR motion pushes WS message
        r_mot = api_client.post(
            "/api/device/motion",
            json={"device_id": "cam-north", "note": "Fence trigger"},
        )
        assert r_mot.status_code == 200
        ws_mot = ws.receive_json()
        assert ws_mot["type"] == "pir_motion"
        assert ws_mot["device"]["device_id"] == "cam-north"

        # Raw JPEG upload from ESP32-CAM runs pipeline & pushes WS detection_event
        ok, buf = cv2.imencode(".jpg", sample_frame)
        assert ok
        r_up = api_client.post(
            "/api/device/upload?device_id=cam-north",
            content=buf.tobytes(),
            headers={"Content-Type": "image/jpeg"},
        )
        assert r_up.status_code == 200
        assert r_up.json()["device"]["upload_count"] == 1
        assert r_up.json()["event"]["source"] == "ESP32-CAM (cam-north)"

        ws_evt = ws.receive_json()
        assert ws_evt["type"] == "detection_event"
        assert ws_evt["event"]["event_id"] == r_up.json()["event_id"]

    r_devs = api_client.get("/api/devices")
    assert r_devs.status_code == 200
    assert r_devs.json()["count"] == 1


def test_api_key_auth_when_enabled(temp_db):
    detector = FakeDetector([make_detection("cow", 0.9)])
    em = EventManager(db=temp_db, detector=detector, decision_engine=DecisionEngine(0.0))
    cfg = BackendConfig(
        db_path=temp_db.db_path,
        api_key="super-secret-farm-key",
        auto_load_model=False,
    )
    app = create_app(cfg, db=temp_db, event_manager=em)
    with TestClient(app) as client:
        # Health stays public
        assert client.get("/api/health").status_code == 200

        # Protected endpoints reject missing/wrong key
        assert client.get("/api/events").status_code == 401
        assert client.get("/api/events", headers={"X-API-Key": "wrong"}).status_code == 401

        # Header & Bearer auth work
        assert client.get("/api/events", headers={"X-API-Key": "super-secret-farm-key"}).status_code == 200
        assert (
            client.get(
                "/api/stats",
                headers={"Authorization": "Bearer super-secret-farm-key"},
            ).status_code
            == 200
        )

        # WebSocket rejects unauthorized and accepts query param api_key
        with pytest.raises(Exception):
            with client.websocket_connect("/ws/events"):
                pass

        with client.websocket_connect("/ws/events?api_key=super-secret-farm-key") as ws:
            assert ws.receive_json()["type"] == "connected"


def test_backend_client_detect_and_errors(monkeypatch, sample_frame):
    import base64
    from backend.client import BackendClient

    ok, buf = cv2.imencode(".png", sample_frame)
    assert ok
    png_bytes = buf.tobytes()
    b64 = base64.b64encode(png_bytes).decode("ascii")

    class _FakeResp:
        def __init__(self, status_code, payload):
            self.status_code = status_code
            self._payload = payload
            self.text = str(payload)

        def json(self):
            return self._payload

    def _fake_request(method, url, headers=None, timeout=None, **kwargs):
        if url.endswith("/api/health"):
            return _FakeResp(200, {"status": "ok", "version": "1.0.0"})
        if url.endswith("/api/devices"):
            assert headers.get("X-API-Key") == "demo-key"
            return _FakeResp(200, {"count": 1, "devices": [{"device_id": "cam-1", "online": True}]})
        if url.endswith("/api/detect"):
            return _FakeResp(
                200,
                {
                    "success": True,
                    "detections": [{"class_name": "cow", "confidence": 0.9, "category": "ANIMAL", "bbox": [1, 2, 30, 40]}],
                    "decision": {"event_type": "ANIMAL_INTRUSION", "detection_status": "ANIMAL INTRUSION"},
                    "event_id": 7,
                    "event": {"event_id": 7, "timestamp": "2026-12-24 05:30:00"},
                    "image_path": "captured_images/x.jpg",
                    "image_saved": True,
                    "suppressed": False,
                    "alert": {"event_type": "ANIMAL_INTRUSION"},
                    "inference_ms": 12.3,
                    "annotated_image_base64": b64,
                },
            )
        return _FakeResp(401, {"error": "Unauthorized"})

    monkeypatch.setattr("backend.client.requests.request", _fake_request)
    client = BackendClient("http://example.local:8000/", api_key="demo-key")

    ok_h, h = client.health()
    assert ok_h is True and h["status"] == "ok"

    ok_d, devs = client.list_devices()
    assert ok_d is True and devs["count"] == 1

    res = client.detect_image_bytes(png_bytes, filename="cow.png")
    assert res["success"] is True
    assert res["via_backend"] is True
    assert res["event_id"] == 7
    assert res["annotated"] is not None
    assert isinstance(res["annotated"], np.ndarray)
    assert res["annotated"].shape == sample_frame.shape

    ok_bad, msg = client._request_json("GET", "/api/secret")
    assert ok_bad is False
    assert "401" in msg

