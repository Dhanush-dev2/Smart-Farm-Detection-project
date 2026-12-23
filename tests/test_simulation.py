"""Tests for simulated PIR, camera capture and image saving."""
from __future__ import annotations

import cv2
import numpy as np

from hardware.simulated_camera import SimulatedCamera
from hardware.simulated_pir import SimulatedPIR


# ---------------------------------------------------------------- PIR sensor
def test_pir_motion_ignored_before_start():
    pir = SimulatedPIR()
    assert pir.is_active() is False
    assert pir.simulate_motion() is False
    assert pir.read() is False


def test_pir_detects_simulated_motion():
    pir = SimulatedPIR()
    pir.start()
    assert pir.is_active() is True
    assert pir.read() is False
    frame = pir.simulate_motion()
    assert frame is True
    assert pir.read() is True
    status = pir.status()
    assert status["monitoring"] is True
    assert status["motion_detected"] is True
    assert status["motion_events"] == 1


def test_pir_no_motion_and_stop():
    pir = SimulatedPIR()
    pir.start()
    pir.simulate_motion()
    pir.simulate_no_motion()
    assert pir.read() is False
    pir.simulate_motion()
    pir.stop()
    assert pir.is_active() is False
    assert pir.read() is False
    assert pir.simulate_motion() is False


# ------------------------------------------------------------------- camera
def test_camera_save_image_creates_unique_files(sample_frame, tmp_path):
    camera = SimulatedCamera(0)
    p1 = camera.save_image(sample_frame, tmp_path)
    p2 = camera.save_image(sample_frame, tmp_path)
    assert p1 is not None and p2 is not None
    assert p1.exists() and p2.exists()
    assert p1 != p2
    assert p1.suffix == ".jpg"
    loaded = cv2.imread(str(p1))
    assert loaded is not None and loaded.shape == sample_frame.shape


def test_camera_save_rejects_empty_image(tmp_path):
    camera = SimulatedCamera(0)
    assert camera.save_image(np.array([], dtype=np.uint8), tmp_path) is None


def test_camera_capture_frame_without_connection_returns_none():
    camera = SimulatedCamera(99)
    assert camera.capture_frame() is None
    assert camera.is_connected() is False


def test_camera_connect_handles_missing_device(monkeypatch):
    camera = SimulatedCamera(99)

    class FakeCapture:
        def __init__(self, *args, **kwargs):
            pass

        def isOpened(self):
            return False

        def release(self):
            pass

    monkeypatch.setattr(cv2, "VideoCapture", FakeCapture)
    assert camera.connect() is False
    assert camera.is_connected() is False
    assert "could not be opened" in camera.status()["error"]


def test_camera_capture_frame_from_mocked_webcam(monkeypatch, sample_frame):
    camera = SimulatedCamera(0)

    class FakeCapture:
        def __init__(self, *args, **kwargs):
            pass

        def isOpened(self):
            return True

        def read(self):
            return True, sample_frame.copy()

        def release(self):
            pass

    monkeypatch.setattr(cv2, "VideoCapture", FakeCapture)
    assert camera.connect() is True
    frame = camera.capture_frame()
    assert frame is not None and frame.shape == sample_frame.shape
    camera.stop()
    assert camera.is_connected() is False
