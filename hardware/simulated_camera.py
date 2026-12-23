"""Laptop webcam camera driver used as the simulated farm camera.

It implements BaseCamera, so it can be replaced by an ESP32-CAM driver later.
The camera is a real laptop webcam; the "simulated" part is the trigger source
(simulated PIR instead of a physical PIR sensor).
"""
from __future__ import annotations

import threading
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from utils.config import ensure_directories
from .base_camera import BaseCamera


class SimulatedCamera(BaseCamera):
    name = "Laptop Webcam (simulated field camera)"
    is_simulated = True

    def __init__(self, device_index: int = 0) -> None:
        self.device_index = int(device_index)
        self._cap: cv2.VideoCapture | None = None
        self._connected = False
        self._error: str | None = None
        self._lock = threading.Lock()

    # ----------------------------------------------------------- BaseCamera
    def connect(self) -> bool:
        """Open the webcam with OpenCV. Returns False on failure."""
        with self._lock:
            if self._cap is not None and self._cap.isOpened():
                self._connected = True
                return True
            self._error = None
            try:
                # CAP_DSHOW gives faster opening on Windows; fall back if needed.
                cap = cv2.VideoCapture(self.device_index, cv2.CAP_DSHOW)
                if not cap.isOpened():
                    cap.release()
                    cap = cv2.VideoCapture(self.device_index)
                if not cap.isOpened():
                    cap.release()
                    self._cap = None
                    self._connected = False
                    self._error = (
                        f"Camera {self.device_index} could not be opened. "
                        "It may be missing or in use by another application."
                    )
                    return False
                self._cap = cap
                self._connected = True
                return True
            except cv2.error as exc:
                self._connected = False
                self._cap = None
                self._error = f"Camera error: {exc}"
                return False

    def start(self) -> bool:
        return self.connect()

    def stop(self) -> None:
        with self._lock:
            if self._cap is not None:
                try:
                    self._cap.release()
                except Exception:
                    pass
                self._cap = None
            self._connected = False

    def is_connected(self) -> bool:
        return self._connected and self._cap is not None and self._cap.isOpened()

    def capture_frame(self) -> np.ndarray | None:
        """Grab one BGR frame from the webcam, or reconnect once on failure."""
        with self._lock:
            if self._cap is None or not self._cap.isOpened():
                # Try to (re)connect.
                self._error = "Camera is not connected."
                return None
            try:
                ok, frame = self._cap.read()
            except cv2.error as exc:
                self._error = f"Camera read error: {exc}"
                return None
            if not ok or frame is None:
                self._error = "Camera returned an empty frame."
                return None
            self._error = None
            return frame

    def save_image(self, frame: np.ndarray, directory: str | Path) -> Path | None:
        """Save a BGR frame as JPEG with a unique filename."""
        if frame is None or not isinstance(frame, np.ndarray) or frame.size == 0:
            self._error = "No valid image to save."
            return None
        try:
            ensure_directories()
            target_dir = Path(directory)
            target_dir.mkdir(parents=True, exist_ok=True)
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            filename = f"capture_{stamp}_{uuid.uuid4().hex[:6]}.jpg"
            path = target_dir / filename
            ok = cv2.imwrite(str(path), frame)
            if not ok:
                self._error = f"Could not write image file: {path}"
                return None
            return path
        except (OSError, cv2.error) as exc:
            self._error = f"Image save error: {exc}"
            return None

    def status(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "mode": "SIMULATION",
            "device_index": self.device_index,
            "connected": self.is_connected(),
            "error": self._error,
        }
