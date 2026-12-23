"""Future ESP32-CAM controller placeholder.

This module defines the interface for a real ESP32-CAM (OV2640) + HC-SR501 PIR
device. It is NOT active yet: no ESP32 hardware is required and the current
application runs fully without it.

Planned flow (all on the local network, no internet):
  1. ESP32-CAM detects PIR motion and posts a motion event to the PC app, or
     the PC app polls the board's status endpoint.
  2. The PC app requests the captured JPEG from the board
     (``GET http://<esp32-ip>/capture``) and saves it locally.
  3. The saved image goes through the same ObjectDetector -> DecisionEngine ->
     EventManager pipeline as webcam captures.

To implement later, replace the ``NotImplementedError`` bodies with HTTP calls
(standard library ``urllib`` or ``requests``) using ``local_ip`` as base URL.
Detection, decision, database and dashboard modules need no changes.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from .base_camera import BaseCamera
from .base_sensor import BaseSensor


class ESP32ControllerError(RuntimeError):
    """Raised when the ESP32 controller is used before implementation."""


class ESP32MotionSensor(BaseSensor):
    """Future driver for a PIR sensor connected to an ESP32 board."""

    name = "ESP32 PIR Sensor (not connected)"
    is_simulated = False

    def __init__(self, host: str = "192.168.4.1", port: int = 80) -> None:
        self.host = host
        self.port = int(port)
        self.base_url = f"http://{self.host}:{self.port}"
        self.available = False
        self._active = False

    # Interface methods. Replace the placeholder bodies in the hardware phase.
    def start(self) -> None:
        raise ESP32ControllerError(
            "ESP32 hardware integration is not implemented yet. "
            "Keep Simulation Mode enabled."
        )

    def stop(self) -> None:
        self._active = False

    def is_active(self) -> bool:
        return False

    def read(self) -> bool:
        raise ESP32ControllerError("ESP32 motion sensor is not implemented yet.")

    def status(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "mode": "HARDWARE (placeholder)",
            "connected": False,
            "host": self.host,
            "port": self.port,
            "note": "Placeholder only. No ESP32 hardware is connected.",
        }

    # Planned methods for the hardware phase.
    def health_check(self) -> bool:
        """Planned: GET {base_url}/status and return True when the board answers."""
        raise ESP32ControllerError("health_check() is a placeholder for future hardware.")

    def poll_motion_event(self) -> bool:
        """Planned: read a motion flag posted by the board or query /motion."""
        raise ESP32ControllerError("poll_motion_event() is a placeholder for future hardware.")


class ESP32Camera(BaseCamera):
    """Future camera driver that fetches JPEG frames from an ESP32-CAM."""

    name = "ESP32-CAM OV2640 (not connected)"
    is_simulated = False

    def __init__(self, host: str = "192.168.4.1", port: int = 80) -> None:
        self.host = host
        self.port = int(port)
        self.base_url = f"http://{self.host}:{self.port}"
        self.available = False

    def connect(self) -> bool:
        raise ESP32ControllerError(
            "ESP32-CAM integration is not implemented yet. "
            "Keep Simulation Mode enabled."
        )

    def start(self) -> bool:
        return self.connect()

    def stop(self) -> None:
        pass

    def is_connected(self) -> bool:
        return False

    def capture_frame(self) -> np.ndarray | None:
        raise ESP32ControllerError("ESP32-CAM capture is not implemented yet.")

    def save_image(self, frame: np.ndarray, directory: str | Path) -> Path | None:
        raise ESP32ControllerError("ESP32-CAM image saving is not implemented yet.")

    def status(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "mode": "HARDWARE (placeholder)",
            "connected": False,
            "host": self.host,
            "port": self.port,
            "note": "Placeholder only. No ESP32 hardware is connected.",
        }

    # Planned hardware-phase methods.
    def fetch_jpeg(self) -> bytes:
        """Planned: GET {base_url}/capture and return raw JPEG bytes."""
        raise ESP32ControllerError("fetch_jpeg() is a placeholder for future hardware.")

    def receive_push_event(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Planned: accept a motion event pushed by the board over the LAN."""
        raise ESP32ControllerError(
            "receive_push_event() is a placeholder for future hardware."
        )


class ESP32Controller:
    """Combined placeholder controller for future ESP32-CAM + PIR integration."""

    def __init__(self, host: str = "192.168.4.1", port: int = 80) -> None:
        self.host = host
        self.port = int(port)
        self.sensor = ESP32MotionSensor(host, port)
        self.camera = ESP32Camera(host, port)
        self.available = False

    def status(self) -> dict[str, Any]:
        return {
            "name": "ESP32-CAM Controller",
            "mode": "HARDWARE (placeholder)",
            "connected": False,
            "sensor": self.sensor.status(),
            "camera": self.camera.status(),
            "note": (
                "Future integration point. Current version uses the webcam and "
                "simulated PIR only."
            ),
        }
