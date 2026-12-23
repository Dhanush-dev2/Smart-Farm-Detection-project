"""Tests for the intelligent alert sound system and its settings."""
from __future__ import annotations

import wave

import numpy as np
import pytest

import alerts.local_alert as local_alert_module
from alerts.local_alert import (
    LIVING_EVENT_TYPES,
    LocalAlertSystem,
    clamp_volume,
    scaled_sound_path,
)
from core.decision_engine import DecisionEngine
from core.event_manager import EventManager
from database.db import Database
from detection.classification import classify_label
from detection.object_detection import Detection
from utils.config import (
    ALERT_SOUNDS,
    DEFAULT_ALERT_SOUND,
    DEFAULT_SETTINGS,
    ensure_directories,
    get_alert_sound_path,
    resolve_sound_name,
)


class SpyAlertSystem(LocalAlertSystem):
    """Records play_sound calls and never touches real audio hardware."""

    def __init__(self) -> None:
        super().__init__()
        self.calls: list[dict] = []

    def play_sound(self, sound_name=None, volume=100, muted=False) -> bool:
        self.calls.append(
            {"sound_name": sound_name, "volume": volume, "muted": muted}
        )
        return True


def _det(label: str, confidence: float = 0.9) -> Detection:
    return Detection(
        class_name=label,
        class_id=0,
        confidence=confidence,
        bbox=(10, 10, 100, 150),
        category=classify_label(label),
    )


def _manager(db, fake_detector_factory, detections, alert_system, cooldown=10.0):
    detector = fake_detector_factory(detections)
    engine = DecisionEngine(cooldown_seconds=cooldown)
    return EventManager(
        db=db, detector=detector, decision_engine=engine, alert_system=alert_system
    )


def _enable_sound(db, name="chime", volume=70, muted=False):
    db.set_setting("alert_sound", "true")
    db.set_setting("alert_sound_name", name)
    db.set_setting("alert_volume", str(volume))
    db.set_setting("alert_muted", str(muted).lower())


class FakeWinsound:
    """Stub for the Windows winsound module used by playback tests."""

    SND_FILENAME = 0x00020000
    SND_ASYNC = 0x0001
    SND_NODEFAULT = 0x0002
    MB_ICONEXCLAMATION = 0x30

    def __init__(self) -> None:
        self.calls: list[tuple[str, int]] = []
        self.beeps = 0

    def PlaySound(self, sound, flags):
        self.calls.append((sound, flags))

    def MessageBeep(self, kind):
        self.beeps += 1


# ----------------------------------------------------------- sound library
def test_builtin_sound_library_has_at_least_three_distinct_sounds():
    ensure_directories()
    assert len(ALERT_SOUNDS) >= 3
    labels = [info["label"] for info in ALERT_SOUNDS.values()]
    filenames = [info["filename"] for info in ALERT_SOUNDS.values()]
    assert len(set(labels)) == len(labels)
    assert len(set(filenames)) == len(filenames)
    for key, info in ALERT_SOUNDS.items():
        path = get_alert_sound_path(key)
        assert path.exists(), f"Missing local sound file for {key}"
        assert path.name == info["filename"]
        assert path.stat().st_size > 1000


def test_default_settings_include_sound_choice_volume_and_mute():
    assert DEFAULT_SETTINGS["alert_sound_name"] == DEFAULT_ALERT_SOUND
    assert "alert_volume" in DEFAULT_SETTINGS
    assert "alert_muted" in DEFAULT_SETTINGS
    assert DEFAULT_ALERT_SOUND in ALERT_SOUNDS


def test_unknown_sound_name_falls_back_to_default():
    assert resolve_sound_name("chime") == "chime"
    assert resolve_sound_name("does_not_exist") == DEFAULT_ALERT_SOUND
    assert resolve_sound_name(None) == DEFAULT_ALERT_SOUND
    assert resolve_sound_name("") == DEFAULT_ALERT_SOUND


def test_volume_clamp_and_scaled_wav_creation():
    assert clamp_volume(150) == 100
    assert clamp_volume(-10) == 0
    assert clamp_volume("40") == 40
    assert clamp_volume("not a number") == 100

    original = get_alert_sound_path("chime")
    scaled = scaled_sound_path("chime", 50)
    assert scaled.exists()
    with wave.open(str(original), "rb") as reader:
        original_frames = reader.readframes(reader.getnframes())
    with wave.open(str(scaled), "rb") as reader:
        scaled_frames = reader.readframes(reader.getnframes())
    original_peak = np.abs(np.frombuffer(original_frames, dtype=np.int16)).max()
    scaled_peak = np.abs(np.frombuffer(scaled_frames, dtype=np.int16)).max()
    assert scaled_peak < original_peak
    assert scaled_peak > 0


# -------------------------------------------------------- playback control
def test_play_sound_uses_selected_file_with_scaled_volume(monkeypatch):
    fake = FakeWinsound()
    monkeypatch.setattr(local_alert_module, "winsound", fake)
    alert = LocalAlertSystem()

    assert alert.play_sound("bird", 60) is True
    assert len(fake.calls) == 1
    played_path, flags = fake.calls[0]
    assert "bird" in played_path and "v60" in played_path
    assert flags == (
        FakeWinsound.SND_FILENAME | FakeWinsound.SND_ASYNC | FakeWinsound.SND_NODEFAULT
    )


def test_muted_or_zero_volume_never_plays_sound(monkeypatch):
    fake = FakeWinsound()
    monkeypatch.setattr(local_alert_module, "winsound", fake)
    alert = LocalAlertSystem()

    assert alert.play_sound("chime", 70, muted=True) is False
    assert alert.play_sound("chime", 0) is False
    assert fake.calls == []
    assert fake.beeps == 0


def test_preview_sound_plays_even_when_called_for_muted_setting(monkeypatch):
    fake = FakeWinsound()
    monkeypatch.setattr(local_alert_module, "winsound", fake)
    alert = LocalAlertSystem()
    assert alert.preview_sound("bell", 80) is True
    assert len(fake.calls) == 1
    assert "bell" in fake.calls[0][0]


def test_build_alert_only_for_living_beings():
    for event_type in LIVING_EVENT_TYPES:
        decision = {
            "is_intrusion": True,
            "event_type": event_type,
            "human_count": 1,
            "animal_count": 0,
        }
        assert LocalAlertSystem.build_alert(decision) is not None
    assert LocalAlertSystem.build_alert(
        {"is_intrusion": True, "event_type": "NO_RELEVANT_INTRUSION"}
    ) is None
    assert LocalAlertSystem.build_alert({"is_intrusion": False}) is None


# ------------------------------------------------------- pipeline alerts
def test_human_detection_plays_selected_sound(temp_db, fake_detector_factory, sample_frame):
    _enable_sound(temp_db, name="bird", volume=55)
    spy = SpyAlertSystem()
    manager = _manager(temp_db, fake_detector_factory, [_det("person")], spy)

    result = manager.process_frame(sample_frame, source="Test Cam")

    assert result["decision"]["event_type"] == "HUMAN_INTRUSION"
    assert result["alert"] is not None
    assert result["sound_played"] is True
    assert spy.calls[-1]["sound_name"] == "bird"
    assert spy.calls[-1]["volume"] == pytest.approx(55.0)
    assert temp_db.get_stats()["total_intrusions"] == 1


def test_animal_detection_plays_sound(temp_db, fake_detector_factory, sample_frame):
    _enable_sound(temp_db, name="chime", volume=80)
    spy = SpyAlertSystem()
    manager = _manager(temp_db, fake_detector_factory, [_det("cow")], spy)

    result = manager.process_frame(sample_frame, source="Test Cam")

    assert result["decision"]["event_type"] == "ANIMAL_INTRUSION"
    assert result["alert"] is not None
    assert result["sound_played"] is True
    assert len(spy.calls) == 1


def test_mixed_detection_plays_sound(temp_db, fake_detector_factory, sample_frame):
    _enable_sound(temp_db, name="bell", volume=70)
    spy = SpyAlertSystem()
    manager = _manager(
        temp_db, fake_detector_factory, [_det("person"), _det("dog")], spy
    )

    result = manager.process_frame(sample_frame, source="Test Cam")

    assert result["decision"]["event_type"] == "MIXED_INTRUSION"
    assert result["sound_played"] is True
    assert result["alert"]["human_count"] == 1
    assert result["alert"]["animal_count"] == 1


def test_non_living_object_never_plays_sound(temp_db, fake_detector_factory, sample_frame):
    _enable_sound(temp_db, name="chime", volume=90)
    spy = SpyAlertSystem()
    manager = _manager(temp_db, fake_detector_factory, [_det("car")], spy)

    result = manager.process_frame(sample_frame, source="Test Cam")

    assert result["decision"]["event_type"] == "NO_RELEVANT_INTRUSION"
    assert result["alert"] is None
    assert result["sound_played"] is False
    assert spy.calls == []


def test_no_detection_never_plays_sound(temp_db, fake_detector_factory, sample_frame):
    _enable_sound(temp_db, name="chime", volume=90)
    spy = SpyAlertSystem()
    manager = _manager(temp_db, fake_detector_factory, [], spy)

    result = manager.process_frame(sample_frame, source="Test Cam")

    assert result["event_id"] is None
    assert result["alert"] is None
    assert result["sound_played"] is False
    assert spy.calls == []


def test_cooldown_suppresses_duplicate_sound(temp_db, fake_detector_factory, sample_frame):
    _enable_sound(temp_db, name="chime", volume=70)
    spy = SpyAlertSystem()
    manager = _manager(
        temp_db, fake_detector_factory, [_det("dog")], spy, cooldown=60.0
    )

    first = manager.process_frame(sample_frame, source="Test Cam")
    second = manager.process_frame(sample_frame, source="Test Cam")

    assert first["sound_played"] is True
    assert second["suppressed"] is True
    assert second["sound_played"] is False
    assert second["event_id"] is None
    assert len(spy.calls) == 1
    assert len(temp_db.get_events()) == 1


def test_muted_stops_sound_but_keeps_screen_alert(
    temp_db, fake_detector_factory, sample_frame
):
    _enable_sound(temp_db, name="chime", volume=70, muted=True)
    spy = SpyAlertSystem()
    manager = _manager(temp_db, fake_detector_factory, [_det("person")], spy)

    result = manager.process_frame(sample_frame, source="Test Cam")

    assert result["alert"] is not None
    assert result["sound_played"] is False
    assert spy.calls == []
    assert len(temp_db.get_events()) == 1


def test_alert_sound_switch_off_stops_sound_but_keeps_alert(
    temp_db, fake_detector_factory, sample_frame
):
    _enable_sound(temp_db, name="chime", volume=70)
    temp_db.set_setting("alert_sound", "false")
    spy = SpyAlertSystem()
    manager = _manager(temp_db, fake_detector_factory, [_det("person")], spy)

    result = manager.process_frame(sample_frame, source="Test Cam")

    assert result["alert"] is not None
    assert result["sound_played"] is False
    assert spy.calls == []


def test_unknown_saved_sound_uses_default(temp_db, fake_detector_factory, sample_frame):
    _enable_sound(temp_db, name="unknown_sound", volume=70)
    spy = SpyAlertSystem()
    manager = _manager(temp_db, fake_detector_factory, [_det("person")], spy)

    result = manager.process_frame(sample_frame, source="Test Cam")

    assert result["sound_played"] is True
    assert spy.calls[-1]["sound_name"] == DEFAULT_ALERT_SOUND


# ----------------------------------------------------------- persistence
def test_alert_sound_settings_persist_across_restart(temp_db):
    temp_db.set_setting("alert_sound_name", "bird")
    temp_db.set_setting("alert_volume", "40")
    temp_db.set_setting("alert_muted", "true")

    reopened = Database(temp_db.db_path)

    assert reopened.get_setting("alert_sound_name") == "bird"
    assert reopened.get_int("alert_volume") == 40
    assert reopened.get_bool("alert_muted") is True
    assert reopened.get_all_settings()["alert_sound_name"] == "bird"


def test_saved_sound_settings_are_used_after_restart(
    temp_db, fake_detector_factory, sample_frame
):
    _enable_sound(temp_db, name="bell", volume=35)
    temp_db.set_setting("alert_sound", "true")

    # Simulate an app restart: new Database object and new EventManager.
    reopened = Database(temp_db.db_path)
    spy = SpyAlertSystem()
    manager = _manager(reopened, fake_detector_factory, [_det("dog")], spy)

    result = manager.process_frame(sample_frame, source="Test Cam")

    assert result["sound_played"] is True
    assert spy.calls[-1]["sound_name"] == "bell"
    assert spy.calls[-1]["volume"] == pytest.approx(35.0)
