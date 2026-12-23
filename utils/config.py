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
DEFAULT_ALERT_SOUND: str = "chime"

# Built-in alert sounds. Each sound is generated locally as a WAV file, so no
# internet connection or extra audio package is needed. ``notes`` is a list of
# (frequency_hz, duration_s) pairs; frequency 0 means a short rest.
ALERT_SOUNDS: dict[str, dict] = {
    "chime": {
        "label": "Gentle Chime",
        "filename": "chime.wav",
        "description": "Soft rising tones. Pleasant and calm.",
        "notes": [(523.25, 0.16), (0.0, 0.04), (659.25, 0.16), (0.0, 0.04), (783.99, 0.32)],
    },
    "alert": {
        "label": "Classic Beep",
        "filename": "alert.wav",
        "description": "Two clear beeps. Easy to notice from far away.",
        "notes": [(880.0, 0.18), (0.0, 0.08), (880.0, 0.24)],
    },
    "bird": {
        "label": "Bird Chirp",
        "filename": "bird.wav",
        "description": "Quick high chirps. Fits a farm setting.",
        "notes": [(1800.0, 0.08), (0.0, 0.04), (2200.0, 0.08), (0.0, 0.04),
                  (1900.0, 0.08), (0.0, 0.04), (2400.0, 0.16)],
    },
    "bell": {
        "label": "Farm Bell",
        "filename": "bell.wav",
        "description": "Warm bell-like tones with a soft decay.",
        "notes": [(440.0, 0.22), (554.37, 0.22), (659.25, 0.36)],
    },
}

# Default application settings. Stored in the SQLite "system_settings" table.
DEFAULT_SETTINGS: dict[str, str] = {
    "confidence_threshold": "0.45",
    "cooldown_seconds": "10",
    "camera_index": "0",
    "image_storage_dir": "captured_images",
    "auto_capture": "true",
    "simulation_mode": "true",
    "alert_sound": "true",
    "alert_sound_name": DEFAULT_ALERT_SOUND,
    "alert_volume": "70",
    "alert_muted": "false",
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
        "help": "Play a local sound when an intrusion is detected.",
    },
    "alert_sound_name": {
        "label": "Alert Sound Style",
        "type": "str",
        "help": "Name of the selected built-in alert sound.",
    },
    "alert_volume": {
        "label": "Alert Volume",
        "type": "int",
        "min": 0,
        "max": 100,
        "help": "Alert sound volume from 0 (silent) to 100 (full).",
    },
    "alert_muted": {
        "label": "Mute Alert Sounds",
        "type": "bool",
        "help": "Stop all alert sounds. On-screen alerts still show.",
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


def get_alert_sound_path(sound_name: str | None = None) -> Path:
    """Return the local WAV path for a built-in sound name (or the default)."""
    if sound_name and sound_name in ALERT_SOUNDS:
        return SOUNDS_DIR / ALERT_SOUNDS[sound_name]["filename"]
    if sound_name:
        return SOUNDS_DIR / ALERT_SOUNDS[DEFAULT_ALERT_SOUND]["filename"]
    return ALERT_SOUND_PATH


def resolve_sound_name(sound_name: str | None) -> str:
    """Return a valid sound key. Unknown or empty names fall back to the default."""
    if sound_name and str(sound_name) in ALERT_SOUNDS:
        return str(sound_name)
    return DEFAULT_ALERT_SOUND


def _write_tone_wav(path: Path, frequency_hz: float = 880.0, duration_s: float = 0.35,
                    volume: float = 0.5, sample_rate: int = 22050) -> None:
    """Create a small beep WAV file locally so sound alerts work offline."""
    _write_sequence_wav(
        path, [(frequency_hz, duration_s)], volume=volume, sample_rate=sample_rate
    )


def _write_sequence_wav(path: Path, notes: list[tuple[float, float]], volume: float = 0.6,
                        sample_rate: int = 22050) -> None:
    """Create a WAV file from a list of (frequency_hz, duration_s) notes."""
    frames = bytearray()
    for frequency_hz, duration_s in notes:
        n_samples = int(sample_rate * duration_s)
        for i in range(n_samples):
            if frequency_hz <= 0:
                frames += struct.pack("<h", 0)
                continue
            # Fade in/out to avoid clicks.
            fade = min(400.0, n_samples / 3.0)
            envelope = min(1.0, i / fade, (n_samples - i) / fade)
            sample = volume * envelope * math.sin(
                2 * math.pi * frequency_hz * i / sample_rate
            )
            frames += struct.pack("<h", int(sample * 32767))
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(sample_rate)
        wav.writeframes(bytes(frames))


def ensure_alert_sounds() -> None:
    """Create any missing built-in alert sound file in assets/sounds/."""
    SOUNDS_DIR.mkdir(parents=True, exist_ok=True)
    for sound in ALERT_SOUNDS.values():
        path = SOUNDS_DIR / sound["filename"]
        if path.exists():
            continue
        try:
            _write_sequence_wav(path, sound["notes"])
        except OSError:
            # A missing sound file is not fatal; alerts still show on screen.
            pass


def ensure_directories() -> None:
    """Create all folders the application needs and the alert sound files."""
    for directory in (MODELS_DIR, CAPTURED_IMAGES_DIR, ASSETS_DIR, SOUNDS_DIR,
                      DATABASE_PATH.parent):
        directory.mkdir(parents=True, exist_ok=True)
    ensure_alert_sounds()
