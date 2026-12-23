"""Tests for the SQLite database layer."""
from __future__ import annotations

import pytest

from database.db import Database, DatabaseError


def test_database_initializes_tables_and_defaults(temp_db):
    settings = temp_db.get_all_settings()
    assert "confidence_threshold" in settings
    assert "cooldown_seconds" in settings
    assert temp_db.get_float("confidence_threshold") == pytest.approx(0.45)
    assert temp_db.get_stats()["total_events"] == 0


def test_insert_and_retrieve_event(temp_db):
    event_id = temp_db.insert_event({
        "timestamp": "2026-12-23 10:00:00",
        "event_type": "HUMAN_INTRUSION",
        "object_class": "person x1",
        "confidence": 0.91,
        "object_count": 1,
        "image_path": "captured_images/test.jpg",
        "source": "Simulated PIR + Webcam",
        "detection_status": "HUMAN INTRUSION",
        "human_count": 1,
        "animal_count": 0,
        "other_count": 0,
    })
    assert event_id >= 1
    events = temp_db.get_events()
    assert len(events) == 1
    event = events[0]
    assert event.event_type == "HUMAN_INTRUSION"
    assert event.object_class == "person x1"
    assert event.confidence == pytest.approx(0.91)
    assert event.human_count == 1


def test_stats_counts_categories(temp_db):
    temp_db.insert_event({"event_type": "HUMAN_INTRUSION", "human_count": 1, "object_count": 1})
    temp_db.insert_event({"event_type": "ANIMAL_INTRUSION", "animal_count": 2, "object_count": 2})
    temp_db.insert_event({"event_type": "NO_RELEVANT_INTRUSION", "other_count": 1, "object_count": 1})
    stats = temp_db.get_stats()
    assert stats["total_events"] == 3
    assert stats["total_intrusions"] == 2
    assert stats["total_human"] == 1
    assert stats["total_animal"] == 2
    assert stats["total_other"] == 1
    assert stats["latest_event"] is not None


def test_filter_by_category_and_date(temp_db):
    temp_db.insert_event({
        "timestamp": "2026-12-20 08:00:00", "event_type": "HUMAN_INTRUSION", "human_count": 1
    })
    temp_db.insert_event({
        "timestamp": "2026-12-22 09:00:00", "event_type": "ANIMAL_INTRUSION", "animal_count": 1
    })
    assert len(temp_db.get_events(category="human")) == 1
    assert len(temp_db.get_events(category="animal")) == 1
    assert len(temp_db.get_events(category="all")) == 2
    assert len(temp_db.get_events(date_from="2026-12-21")) == 1
    assert len(temp_db.get_events(date_from="2026-12-19", date_to="2026-12-21")) == 1


def test_delete_event(temp_db):
    event_id = temp_db.insert_event({"event_type": "ANIMAL_INTRUSION", "animal_count": 1})
    assert temp_db.delete_event(event_id) is True
    assert temp_db.get_event(event_id) is None
    assert temp_db.delete_event(event_id) is False


def test_settings_persist(temp_db, tmp_path):
    temp_db.set_setting("confidence_threshold", "0.6")
    temp_db.set_setting("auto_capture", "false")
    reopened = Database(temp_db.db_path)
    assert reopened.get_float("confidence_threshold") == pytest.approx(0.6)
    assert reopened.get_bool("auto_capture") is False


def test_invalid_database_path_raises(tmp_path):
    with pytest.raises(DatabaseError):
        # A directory cannot be opened as a SQLite database file.
        Database(tmp_path)
