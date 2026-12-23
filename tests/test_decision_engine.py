"""Tests for human/animal classification and the decision engine."""
from __future__ import annotations

from core.decision_engine import (
    EVENT_ANIMAL,
    EVENT_HUMAN,
    EVENT_MIXED,
    EVENT_NONE,
    DecisionEngine,
)
from detection.classification import (
    ANIMAL_CLASSES,
    CATEGORY_ANIMAL,
    CATEGORY_HUMAN,
    CATEGORY_OTHER,
    classify_detections,
    classify_label,
    register_animal_class,
)


# ------------------------------------------------------------ classification
def test_human_classification():
    assert classify_label("person") == CATEGORY_HUMAN
    assert classify_label("Person") == CATEGORY_HUMAN


def test_animal_classification():
    for animal in ("dog", "cat", "cow", "sheep", "horse", "bird", "bear", "elephant"):
        assert classify_label(animal) == CATEGORY_ANIMAL


def test_other_classification():
    assert classify_label("car") == CATEGORY_OTHER
    assert classify_label("truck") == CATEGORY_OTHER
    assert classify_label("unknown_thing") == CATEGORY_OTHER


def test_classify_detections_counts_multiple():
    dets = [
        {"class_name": "person", "confidence": 0.9},
        {"class_name": "dog", "confidence": 0.8},
        {"class_name": "dog", "confidence": 0.7},
        {"class_name": "car", "confidence": 0.6},
    ]
    result = classify_detections(dets)
    assert result["human_count"] == 1
    assert result["animal_count"] == 2
    assert result["other_count"] == 1
    assert result["total_count"] == 4


def test_custom_animal_registration_is_extensible():
    assert "wild boar" not in ANIMAL_CLASSES
    register_animal_class("wild boar")
    assert classify_label("wild boar") == CATEGORY_ANIMAL


# --------------------------------------------------------------- decision
def test_human_intrusion_decision():
    engine = DecisionEngine(cooldown_seconds=10)
    decision = engine.evaluate([{"class_name": "person", "confidence": 0.9}])
    assert decision["event_type"] == EVENT_HUMAN
    assert decision["human_count"] == 1
    assert decision["is_intrusion"] is True
    assert decision["should_record"] is True
    assert decision["alert_level"] == "HIGH"


def test_animal_intrusion_counts_multiple_animals():
    engine = DecisionEngine(cooldown_seconds=10)
    decision = engine.evaluate([
        {"class_name": "cow", "confidence": 0.85},
        {"class_name": "cow", "confidence": 0.8},
        {"class_name": "dog", "confidence": 0.7},
    ])
    assert decision["event_type"] == EVENT_ANIMAL
    assert decision["animal_count"] == 3
    assert decision["object_count"] == 3
    assert "cow x2" in decision["object_class"]
    assert "dog x1" in decision["object_class"]
    assert decision["is_intrusion"] is True


def test_mixed_intrusion_records_both_categories():
    engine = DecisionEngine(cooldown_seconds=10)
    decision = engine.evaluate([
        {"class_name": "person", "confidence": 0.9},
        {"class_name": "dog", "confidence": 0.8},
    ])
    assert decision["event_type"] == EVENT_MIXED
    assert decision["human_count"] == 1
    assert decision["animal_count"] == 1
    assert decision["detection_status"] == "HUMAN AND ANIMAL INTRUSION"


def test_no_relevant_intrusion_for_other_object():
    engine = DecisionEngine(cooldown_seconds=10)
    decision = engine.evaluate([{"class_name": "car", "confidence": 0.9}])
    assert decision["event_type"] == EVENT_NONE
    assert decision["is_intrusion"] is False
    assert decision["other_count"] == 1
    assert decision["should_record"] is True
    assert decision["alert_level"] == "NONE"


def test_no_detections_does_not_record():
    engine = DecisionEngine(cooldown_seconds=10)
    decision = engine.evaluate([])
    assert decision["event_type"] == EVENT_NONE
    assert decision["should_record"] is False


def test_duplicate_event_suppressed_by_cooldown():
    clock = {"t": 100.0}
    engine = DecisionEngine(cooldown_seconds=10, clock=lambda: clock["t"])
    first = engine.evaluate([{"class_name": "person", "confidence": 0.9}])
    assert first["should_record"] is True

    clock["t"] = 105.0
    second = engine.evaluate([{"class_name": "person", "confidence": 0.9}])
    assert second["should_record"] is False
    assert second["suppressed"] is True

    clock["t"] = 111.0
    third = engine.evaluate([{"class_name": "person", "confidence": 0.9}])
    assert third["should_record"] is True


def test_zero_cooldown_never_suppresses():
    engine = DecisionEngine(cooldown_seconds=0)
    assert engine.evaluate([{"class_name": "dog", "confidence": 0.9}])["should_record"]
    assert engine.evaluate([{"class_name": "dog", "confidence": 0.9}])["should_record"]
