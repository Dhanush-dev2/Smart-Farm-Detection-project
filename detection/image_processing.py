"""OpenCV image helpers: loading, validation, drawing boxes, motion detection."""
from __future__ import annotations

import io
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .classification import CATEGORY_COLORS_BGR, CATEGORY_OTHER, classify_label


class ImageProcessingError(RuntimeError):
    """Raised when an image cannot be read or processed."""


def validate_frame(frame: Any) -> bool:
    """Return True if the object is a usable non-empty image array."""
    return isinstance(frame, np.ndarray) and frame.size > 0 and frame.ndim in (2, 3)


def load_image(path: str | Path) -> np.ndarray:
    """Read an image file as BGR. Raises ImageProcessingError on failure."""
    p = Path(path)
    if not p.exists():
        raise ImageProcessingError(f"Image file not found: {p}")
    try:
        data = np.fromfile(str(p), dtype=np.uint8)  # supports non-ASCII paths
        frame = cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None
    except (OSError, cv2.error) as exc:
        raise ImageProcessingError(f"Could not read image {p.name}: {exc}") from exc
    if frame is None or frame.size == 0:
        raise ImageProcessingError(f"Invalid or unsupported image file: {p.name}")
    return frame


def load_image_from_bytes(data: bytes) -> np.ndarray:
    """Decode uploaded image bytes as BGR. Raises ImageProcessingError."""
    if not data:
        raise ImageProcessingError("Uploaded file is empty.")
    try:
        arr = np.frombuffer(data, dtype=np.uint8)
        frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    except (ValueError, cv2.error) as exc:
        raise ImageProcessingError(f"Invalid image data: {exc}") from exc
    if frame is None or frame.size == 0:
        raise ImageProcessingError("Invalid image. Use a JPG, PNG, BMP or WebP file.")
    return frame


def bgr_to_rgb(frame: np.ndarray) -> np.ndarray:
    """Convert an OpenCV BGR frame to RGB for Streamlit display."""
    if frame.ndim == 2:
        return cv2.cvtColor(frame, cv2.COLOR_GRAY2RGB)
    if frame.shape[2] == 4:
        return cv2.cvtColor(frame, cv2.COLOR_BGRA2RGB)
    return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)


def encode_jpeg(frame: np.ndarray, quality: int = 88) -> bytes:
    """Encode a BGR frame as JPEG bytes (for st.image)."""
    ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        raise ImageProcessingError("Could not encode image as JPEG.")
    return buf.tobytes()


def save_frame(frame: np.ndarray, path: str | Path) -> Path:
    """Save a BGR frame to a file. Raises ImageProcessingError on failure."""
    if not validate_frame(frame):
        raise ImageProcessingError("Cannot save an empty image.")
    p = Path(path)
    try:
        p.parent.mkdir(parents=True, exist_ok=True)
        ok, buf = cv2.imencode(p.suffix or ".jpg", frame)
        if not ok:
            raise ImageProcessingError("Image encoding failed.")
        buf.tofile(str(p))  # supports non-ASCII paths on Windows
        return p
    except OSError as exc:
        raise ImageProcessingError(f"Could not save image: {exc}") from exc


def draw_detections(frame: np.ndarray, detections: list[dict[str, Any]]) -> np.ndarray:
    """Return a copy of the frame with bounding boxes, labels and confidence."""
    if not validate_frame(frame):
        return frame
    canvas = frame.copy()
    height, width = canvas.shape[:2]
    thickness = max(2, int(round(min(height, width) / 320)))
    font_scale = max(0.45, min(height, width) / 1100.0)
    for det in detections:
        bbox = det.get("bbox")
        if not bbox or len(bbox) != 4:
            continue
        x1, y1, x2, y2 = [int(v) for v in bbox]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(width - 1, x2), min(height - 1, y2)
        category = det.get("category") or classify_label(det.get("class_name", ""))
        color = CATEGORY_COLORS_BGR.get(category, CATEGORY_COLORS_BGR[CATEGORY_OTHER])
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, thickness)
        name = str(det.get("class_name", "object"))
        conf = float(det.get("confidence", 0.0))
        label = f"{name} {conf * 100:.0f}%"
        (tw, th), baseline = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness
        )
        text_y = max(y1, th + 8)
        cv2.rectangle(
            canvas, (x1, text_y - th - 8), (x1 + tw + 8, text_y + baseline - 2), color, -1
        )
        cv2.putText(
            canvas, label, (x1 + 4, text_y - 4), cv2.FONT_HERSHEY_SIMPLEX,
            font_scale, (20, 20, 20), max(1, thickness - 1), cv2.LINE_AA,
        )
    return canvas


class MotionDetector:
    """Optional webcam motion detector using OpenCV background subtraction."""

    def __init__(self, min_area_ratio: float = 0.006, threshold: int = 25) -> None:
        self.min_area_ratio = min_area_ratio
        self.threshold = threshold
        self._bg = cv2.createBackgroundSubtractorMOG2(
            history=300, varThreshold=threshold, detectShadows=False
        )
        self._kernel = np.ones((5, 5), np.uint8)

    def detect(self, frame: np.ndarray) -> bool:
        """Return True if enough moving pixels are found in this frame."""
        if not validate_frame(frame):
            return False
        try:
            small = cv2.resize(frame, (320, 240))
            gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
            gray = cv2.GaussianBlur(gray, (5, 5), 0)
            mask = self._bg.apply(gray)
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self._kernel)
            mask = cv2.dilate(mask, self._kernel, iterations=2)
            changed = cv2.countNonZero(mask)
            return (changed / float(mask.size)) > self.min_area_ratio
        except cv2.error:
            return False

    def reset(self) -> None:
        self._bg = cv2.createBackgroundSubtractorMOG2(
            history=300, varThreshold=self.threshold, detectShadows=False
        )


def frame_to_uploaded_bytes(image_bytes: bytes, filename: str = "upload.jpg") -> io.BytesIO:
    """Small helper for tests: wrap bytes in a file-like object."""
    buffer = io.BytesIO(image_bytes)
    buffer.name = filename
    return buffer
