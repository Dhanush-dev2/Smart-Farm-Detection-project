"""Central configuration and path helpers for SFIDS.

All paths are relative to the project root. No absolute Windows paths are
hardcoded, so the project can be moved to another folder or machine.
"""
from __future__ import annotations

import wave
import struct
import math
from pathlib import Path

# Project root = parent folder of this package.
BASE_DIR: Path = Path(__file__).resolve().parent.parent

MODELS_DIR: Path = BASE_DIR / "models"
CAPTURED_IMAGES_DIR: Path = BASE_DIR / "captured_images"
ASSETS_DIR: Path = BASE_DIR / "assets"
SOUNDS_DIR: Path = ASSETS_DIR / "sounds"
DATABASE_PATH: Path = BASE_DIR / "database" / "sfids.db"

# Local, offline YOLO model file (downloaded once during setup).
MODEL_FILENAME: str = "yolov8n.pt"
ALERT_SOUND_PATH: Path = SOUNDS_DIR / "alert.wav"
ALERT_SOUND_FILENAME: str = "alert.wav"

# Default application settings. Stored in the SQLite "system_settings" table.
DEFAULT_SETTINGS: dict[str, str] = {
    "confidence_threshold": "0.45",
    "cooldown_seconds": "10",
    "camera_index": "0",
    "image_storage_dir": "captured_images",
    "auto_capture": "true",
    "simulation_mode": "true",
    "alert_sound": "true",
    "model_path": f"models/{MODEL_FILENAME}",
}

# Setting metadata for the Settings page (type + description).
SETTING_SCHEMA: dict[str, dict] = {
    "confidence_threshold": {
        "label": "AI Confidence Threshold",
        "type": "float",
        "min": 0.05,
        "max": 0.95,
        "help": "Minimum confidence for a detected object to be counted.",
    },
    "cooldown_seconds": {
        "label": "Motion Detection Cooldown (seconds)",
        "type": "int",
        "min": 0,
        "max": 3600,
        "help": "Minimum time between two recorded intrusion events.",
    },
    "camera_index": {
        "label": "Camera Device Index",
        "type": "int",
        "min": 0,
        "max": 10,
        "help": "OpenCV camera index. 0 is usually the built-in webcam.",
    },
    "image_storage_dir": {
        "label": "Image Storage Directory",
        "type": "str",
        "help": "Folder for captured images. Relative to the project root.",
    },
    "auto_capture": {
        "label": "Automatic Image Capture",
        "type": "bool",
        "help": "Save an image automatically when motion is simulated.",
    },
    "simulation_mode": {
        "label": "Simulation Mode",
        "type": "bool",
        "help": "Use simulated PIR and laptop webcam instead of ESP32 hardware.",
    },
    "alert_sound": {
        "label": "Alert Sound",
        "type": "bool",
        "help": "Play a local beep when an intrusion is detected.",
    },
}


def resolve_path(path_value: str | Path) -> Path:
    """Resolve a possibly-relative path against the project root."""
    p = Path(path_value)
    if p.is_absolute():
        return p
    return (BASE_DIR / p).resolve()


def get_model_path() -> Path:
    """Return the absolute path of the local YOLO model."""
    return resolve_path(f"models/{MODEL_FILENAME}")


def get_alert_sound_path() -> Path:
    return ALERT_SOUND_PATH


def _write_tone_wav(path: Path, frequency_hz: float = 880.0, duration_s: float = 0.35,
                    volume: float = 0.5, sample_rate: int = 22050) -> None:
    """Create a small beep WAV file locally so sound alerts work offline."""
    n_samples = int(sample_rate * duration_s)
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(sample_rate)
        frames = bytearray()
        for i in range(n_samples):
            # Fade in/out to avoid clicks.
            envelope = min(1.0, i / 400.0, (n_samples - i) / 400.0)
            sample = volume * envelope * math.sin(2 * math.pi * frequency_hz * i / sample_rate)
            frames += struct.pack("<h", int(sample * 32767))
        wav.writeframes(bytes(frames))


def ensure_directories() -> None:
    """Create all folders the application needs and a default alert sound."""
    for directory in (MODELS_DIR, CAPTURED_IMAGES_DIR, ASSETS_DIR, SOUNDS_DIR,
                      DATABASE_PATH.parent):
        directory.mkdir(parents=True, exist_ok=True)
    if not ALERT_SOUND_PATH.exists():
        try:
            _write_tone_wav(ALERT_SOUND_PATH)
        except OSError:
            # A missing sound file is not fatal; alerts still show on screen.
            pass
