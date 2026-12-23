"""YOLO object detection module.

Loads a local Ultralytics YOLOv8 nano model from the models/ folder. After the
one-time model download during setup, inference works fully offline.
The model object is cached so repeated calls do not reload the weights.
"""
from __future__ import annotations

import shutil
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from utils.config import MODELS_DIR, MODEL_FILENAME, ensure_directories, get_model_path
from .classification import classify_label

DEFAULT_CONFIDENCE = 0.45
# Official Ultralytics asset URL, used only by ensure_model(download=True) at setup.
MODEL_DOWNLOAD_URL = (
    "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8n.pt"
)


class ModelNotFoundError(FileNotFoundError):
    """Raised when the local YOLO model file is missing."""


class DetectionError(RuntimeError):
    """Raised when model inference fails."""


@dataclass
class Detection:
    class_name: str
    class_id: int
    confidence: float
    bbox: tuple[int, int, int, int]
    category: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "class_name": self.class_name,
            "class_id": self.class_id,
            "confidence": round(float(self.confidence), 4),
            "bbox": [int(v) for v in self.bbox],
            "category": self.category,
        }


@dataclass
class DetectionResult:
    detections: list[Detection] = field(default_factory=list)
    error: str | None = None
    inference_ms: float = 0.0

    @property
    def success(self) -> bool:
        return self.error is None

    def to_dicts(self) -> list[dict[str, Any]]:
        return [d.to_dict() for d in self.detections]


def ensure_model(
    model_path: str | Path | None = None, download: bool = False
) -> Path:
    """Return the local model path. Optionally download it once (needs internet).

    Called by the setup step and by the Settings page. Normal inference never
    downloads anything when the file already exists.
    """
    ensure_directories()
    target = Path(model_path) if model_path else get_model_path()
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() and target.stat().st_size > 0:
        return target
    if not download:
        raise ModelNotFoundError(
            f"YOLO model not found at {target}. Run 'python setup_model.py' once "
            "while online, or use the Download Model button on the Settings page."
        )

    # Preferred method: let Ultralytics fetch the official asset.
    try:
        from ultralytics.utils.downloads import attempt_download_asset

        downloaded = Path(attempt_download_asset(str(target)))
        if downloaded.exists() and downloaded.resolve() != target.resolve():
            shutil.copy2(downloaded, target)
        if target.exists() and target.stat().st_size > 0:
            return target
    except Exception:
        pass

    # Fallback: plain download of the official asset.
    import urllib.request

    tmp = target.with_suffix(".part")
    try:
        urllib.request.urlretrieve(MODEL_DOWNLOAD_URL, tmp)
        if tmp.exists() and tmp.stat().st_size > 0:
            tmp.replace(target)
            return target
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass
    raise ModelNotFoundError(f"Could not download the YOLO model to {target}.")


class ObjectDetector:
    """Thin wrapper around an Ultralytics YOLO model with structured output."""

    def __init__(self, model_path: str | Path | None = None,
                 confidence_threshold: float = DEFAULT_CONFIDENCE) -> None:
        self.model_path = Path(model_path) if model_path else get_model_path()
        self.confidence_threshold = float(confidence_threshold)
        self.model_name = MODEL_FILENAME
        self._model: Any = None
        self._loaded = False
        self._error: str | None = None

    # -------------------------------------------------------------- loading
    def load(self, allow_download: bool = False) -> bool:
        """Load the YOLO weights. Returns True on success and sets ``error`` otherwise."""
        if self._loaded and self._model is not None:
            return True
        self._error = None
        try:
            if not self.model_path.exists():
                if allow_download:
                    ensure_model(self.model_path, download=True)
                else:
                    raise ModelNotFoundError(
                        f"AI model file is missing: {self.model_path}. "
                        "Run 'python setup_model.py' once with internet access."
                    )
            from ultralytics import YOLO  # imported lazily (slow import)

            self._model = YOLO(str(self.model_path))
            self._loaded = True
            self.model_name = self.model_path.name
            return True
        except Exception as exc:  # missing file, broken weights, torch errors
            self._model = None
            self._loaded = False
            self._error = str(exc)
            return False

    def unload(self) -> None:
        self._model = None
        self._loaded = False

    @property
    def is_loaded(self) -> bool:
        return self._loaded and self._model is not None

    @property
    def error(self) -> str | None:
        return self._error

    def status(self) -> dict[str, Any]:
        return {
            "loaded": self.is_loaded,
            "model_name": self.model_name,
            "model_path": str(self.model_path),
            "model_exists": self.model_path.exists(),
            "confidence_threshold": self.confidence_threshold,
            "error": self._error,
        }

    # ------------------------------------------------------------ inference
    def detect(
        self,
        image: np.ndarray,
        confidence_threshold: float | None = None,
        allow_download: bool = False,
    ) -> DetectionResult:
        """Run detection on a BGR image. Never raises; errors go to result.error."""
        if image is None or not isinstance(image, np.ndarray) or image.size == 0:
            return DetectionResult(error="No valid image supplied for detection.")
        if not self.is_loaded:
            if not self.load(allow_download=allow_download):
                return DetectionResult(error=self._error or "AI model not loaded.")
        conf = float(
            self.confidence_threshold
            if confidence_threshold is None
            else confidence_threshold
        )
        conf = max(0.01, min(0.99, conf))
        started = time.perf_counter()
        try:
            results = self._model.predict(
                source=image, conf=conf, verbose=False, device="cpu"
            )
            detections: list[Detection] = []
            for result in results or []:
                boxes = getattr(result, "boxes", None)
                if boxes is None:
                    continue
                names = result.names if hasattr(result, "names") else self._model.names
                for box in boxes:
                    cls_id = int(box.cls[0].item()) if hasattr(box.cls[0], "item") else int(box.cls[0])
                    conf_val = (
                        float(box.conf[0].item())
                        if hasattr(box.conf[0], "item")
                        else float(box.conf[0])
                    )
                    if conf_val < conf:
                        continue
                    x1, y1, x2, y2 = [
                        int(round(float(v))) for v in box.xyxy[0].tolist()
                    ]
                    class_name = str(names.get(cls_id, str(cls_id))).lower()
                    detections.append(
                        Detection(
                            class_name=class_name,
                            class_id=cls_id,
                            confidence=conf_val,
                            bbox=(x1, y1, x2, y2),
                            category=classify_label(class_name),
                        )
                    )
            elapsed = (time.perf_counter() - started) * 1000.0
            return DetectionResult(detections=detections, inference_ms=elapsed)
        except Exception as exc:
            return DetectionResult(error=f"Model inference failed: {exc}")


# ------------------------------------------------ cached shared detector
_CACHE: dict[str, ObjectDetector] = {}
_CACHE_LOCK = threading.Lock()


def get_detector(
    model_path: str | Path | None = None,
    confidence_threshold: float = DEFAULT_CONFIDENCE,
    allow_download: bool = False,
) -> ObjectDetector:
    """Return a cached ObjectDetector for this model path (loads weights once)."""
    path = Path(model_path) if model_path else get_model_path()
    key = str(path.resolve())
    with _CACHE_LOCK:
        detector = _CACHE.get(key)
        if detector is None:
            detector = ObjectDetector(path, confidence_threshold)
            detector.load(allow_download=allow_download)
            _CACHE[key] = detector
        else:
            detector.confidence_threshold = confidence_threshold
            if not detector.is_loaded:
                detector.load(allow_download=allow_download)
        return detector


def clear_detector_cache() -> None:
    """Drop cached models (used by tests or after changing the model)."""
    with _CACHE_LOCK:
        for detector in _CACHE.values():
            detector.unload()
        _CACHE.clear()
