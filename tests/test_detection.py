"""Tests for image processing, YOLO detection and the event pipeline."""
from __future__ import annotations

import numpy as np
import pytest

from core.decision_engine import DecisionEngine
from core.event_manager import EventManager
from detection.image_processing import (
    ImageProcessingError,
    MotionDetector,
    bgr_to_rgb,
    draw_detections,
    load_image,
    load_image_from_bytes,
    save_frame,
)
from detection.object_detection import ObjectDetector, get_model_path
from utils.config import BASE_DIR


# --------------------------------------------------------- image processing
def test_load_and_save_image_roundtrip(sample_frame, tmp_path):
    path = save_frame(sample_frame, tmp_path / "sample.jpg")
    assert path.exists()
    loaded = load_image(path)
    assert loaded.shape == sample_frame.shape


def test_load_invalid_image_raises(tmp_path):
    bad = tmp_path / "bad.jpg"
    bad.write_bytes(b"this is not an image")
    with pytest.raises(ImageProcessingError):
        load_image(bad)
    with pytest.raises(ImageProcessingError):
        load_image(tmp_path / "missing.jpg")
    with pytest.raises(ImageProcessingError):
        load_image_from_bytes(b"")


def test_draw_detections_preserves_shape(sample_frame):
    annotated = draw_detections(
        sample_frame,
        [{"class_name": "person", "confidence": 0.9, "bbox": [20, 30, 120, 200], "category": "HUMAN"}],
    )
    assert annotated.shape == sample_frame.shape
    assert not np.array_equal(annotated, sample_frame)


def test_bgr_to_rgb_conversion(sample_frame):
    rgb = bgr_to_rgb(sample_frame)
    assert rgb.shape == sample_frame.shape
    assert tuple(rgb[0, 0]) == (sample_frame[0, 0][2], sample_frame[0, 0][1], sample_frame[0, 0][0])


def test_motion_detector_detects_change():
    detector = MotionDetector()
    static = np.zeros((240, 320, 3), dtype=np.uint8)
    for _ in range(5):
        detector.detect(static)
    moving = static.copy()
    moving[60:160, 80:180] = 255
    assert detector.detect(moving) is True


# ------------------------------------------------------------ YOLO detector
def test_detector_handles_missing_model(tmp_path):
    detector = ObjectDetector(tmp_path / "missing_model.pt")
    result = detector.detect(np.zeros((64, 64, 3), dtype=np.uint8))
    assert result.success is False
    assert "missing" in result.error.lower()
    assert not detector.is_loaded


def test_detector_handles_invalid_image_input():
    detector = ObjectDetector()
    result = detector.detect(None)
    assert result.success is False


@pytest.mark.skipif(
    not get_model_path().exists(), reason="YOLO model not downloaded (run setup_model.py)"
)
def test_real_yolo_inference_runs_locally(sample_frame):
    """Offline inference smoke test: the local model loads and returns structured output."""
    detector = ObjectDetector(get_model_path())
    assert detector.load() is True
    result = detector.detect(sample_frame)
    assert result.success is True
    assert isinstance(result.detections, list)
    for det in result.detections:
        assert det.class_name
        assert 0.0 <= det.confidence <= 1.0
        assert len(det.bbox) == 4


# -------------------------------------------------------------- pipeline
def test_event_manager_records_human_event(temp_db, fake_detector_factory, sample_frame):
    detector = fake_detector_factory([_fake_det("person", 0.92)])
    manager = EventManager(db=temp_db, detector=detector, decision_engine=DecisionEngine(10))
    result = manager.process_frame(sample_frame, source="Test Cam")
    assert result["success"] is True
    assert result["event_id"] is not None
    assert result["decision"]["event_type"] == "HUMAN_INTRUSION"
    assert result["image_saved"] is True
    assert result["image_path"] is not None
    assert (BASE_DIR / result["image_path"]).exists()
    assert result["alert"] is not None
    assert result["alert"]["human_count"] == 1
    events = temp_db.get_events(category="human")
    assert len(events) == 1
    assert events[0].detection_status == "HUMAN INTRUSION"


def test_event_manager_suppresses_duplicate_within_cooldown(
    temp_db, fake_detector_factory, sample_frame
):
    detector = fake_detector_factory([_fake_det("dog", 0.88)])
    manager = EventManager(db=temp_db, detector=detector, decision_engine=DecisionEngine(60))
    first = manager.process_frame(sample_frame, source="Test Cam")
    second = manager.process_frame(sample_frame, source="Test Cam")
    assert first["event_id"] is not None
    assert second["suppressed"] is True
    assert second["event_id"] is None
    assert len(temp_db.get_events()) == 1


def test_event_manager_no_relevant_object_recorded_without_alert(
    temp_db, fake_detector_factory, sample_frame
):
    detector = fake_detector_factory([_fake_det("car", 0.8)])
    manager = EventManager(db=temp_db, detector=detector, decision_engine=DecisionEngine(10))
    result = manager.process_frame(sample_frame, source="Test Cam")
    assert result["success"] is True
    assert result["decision"]["event_type"] == "NO_RELEVANT_INTRUSION"
    assert result["alert"] is None
    assert temp_db.get_stats()["total_intrusions"] == 0


def test_event_manager_handles_inference_failure(temp_db, fake_detector_factory, sample_frame):
    detector = fake_detector_factory(error="Model inference failed: simulated crash")
    manager = EventManager(db=temp_db, detector=detector, decision_engine=DecisionEngine(10))
    result = manager.process_frame(sample_frame, source="Test Cam")
    assert result["success"] is False
    assert "inference failed" in result["error"].lower()
    assert temp_db.get_stats()["total_events"] == 0


def test_event_manager_handles_missing_image_file(temp_db, fake_detector_factory, tmp_path):
    detector = fake_detector_factory([])
    manager = EventManager(db=temp_db, detector=detector, decision_engine=DecisionEngine(10))
    result = manager.process_image_path(tmp_path / "nope.jpg")
    assert result["success"] is False
    assert "not found" in result["error"].lower()


def _fake_det(label: str, confidence: float):
    from detection.classification import classify_label
    from detection.object_detection import Detection

    return Detection(
        class_name=label, class_id=0, confidence=confidence,
        bbox=(10, 10, 100, 150), category=classify_label(label),
    )
