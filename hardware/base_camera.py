"""Common interface for cameras (simulated webcam, future ESP32-CAM)."""
from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import numpy as np


class BaseCamera(ABC):
    """Abstract camera interface.

    Implementations must return OpenCV-style BGR frames (numpy arrays) from
    ``capture_frame`` and save images through ``save_image``. The rest of the
    application never talks to OpenCV or ESP32 directly.
    """

    name: str = "base_camera"
    is_simulated: bool = False

    @abstractmethod
    def connect(self) -> bool:
        """Open the camera device. Return True on success."""

    @abstractmethod
    def start(self) -> bool:
        """Start the camera stream. Return True on success."""

    @abstractmethod
    def stop(self) -> None:
        """Stop the stream and release camera resources."""

    @abstractmethod
    def is_connected(self) -> bool:
        """Return True when a frame source is available."""

    @abstractmethod
    def capture_frame(self) -> np.ndarray | None:
        """Return one BGR frame, or None when capture fails."""

    @abstractmethod
    def save_image(self, frame: np.ndarray, directory: str | Path) -> Path | None:
        """Save a frame to disk with a unique filename. Return the path or None."""

    @abstractmethod
    def status(self) -> dict[str, Any]:
        """Return a status dictionary for the user interface."""
