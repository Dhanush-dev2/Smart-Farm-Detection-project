"""Shared pytest fixtures for SFIDS tests."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from database.db import Database  # noqa: E402
from core.decision_engine import DecisionEngine  # noqa: E402
from core.event_manager import EventManager  # noqa: E402
from detection.object_detection import Detection, DetectionResult  # noqa: E402


@pytest.fixture()
def sample_frame() -> np.ndarray:
    """A synthetic BGR test image (no webcam needed)."""
    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    frame[:] = (30, 60, 30)
    frame[60:180, 100:200] = (200, 200, 200)
    return frame


@pytest.fixture()
def temp_db(tmp_path) -> Database:
    db = Database(tmp_path / "test_sfids.db")
    db.set_setting("image_storage_dir", str(tmp_path / "images"))
    db.set_setting("alert_sound", "false")
    db.set_setting("cooldown_seconds", "10")
    db.set_setting("confidence_threshold", "0.45")
    return db


class FakeDetector:
    """Detector stub that returns preset detections. Useful for pipeline tests."""

    def __init__(self, detections=None, error=None, model_path="fake-model.pt"):
        self._detections = detections or []
        self._error = error
        self.model_path = Path(model_path)
        self.model_name = "fake-model.pt"
        self.is_loaded = error is None
        self.confidence_threshold = 0.45
        self.error = error

    def detect(self, image, confidence_threshold=None, allow_download=False):
        if self._error:
            return DetectionResult(error=self._error)
        return DetectionResult(detections=list(self._detections), inference_ms=5.0)

    def load(self, allow_download=False):
        return self._error is None

    def unload(self):
        pass

    def status(self):
        return {
            "loaded": self.is_loaded,
            "model_name": self.model_name,
            "model_path": str(self.model_path),
            "model_exists": True,
            "confidence_threshold": self.confidence_threshold,
            "error": self.error,
        }


def make_detection(label: str, confidence: float = 0.8, bbox=(10, 10, 80, 120)) -> Detection:
    from detection.classification import classify_label

    return Detection(
        class_name=label,
        class_id=0,
        confidence=confidence,
        bbox=bbox,
        category=classify_label(label),
    )


@pytest.fixture()
def fake_detector_factory():
    def _factory(detections=None, error=None):
        return FakeDetector(detections=detections, error=error)

    return _factory


@pytest.fixture()
def event_manager(temp_db, fake_detector_factory):
    detector = fake_detector_factory([])
    engine = DecisionEngine(cooldown_seconds=10.0)
    return EventManager(db=temp_db, detector=detector, decision_engine=engine)
