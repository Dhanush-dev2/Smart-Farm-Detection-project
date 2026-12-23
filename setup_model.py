"""One-time offline model setup for SFIDS.

Run this once while you have internet access:

    python setup_model.py

It downloads the lightweight YOLOv8 nano model (yolov8n.pt) into models/.
After that, the application and AI inference work offline.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from utils.config import ensure_directories, get_model_path  # noqa: E402


def main() -> int:
    ensure_directories()
    target = get_model_path()
    if target.exists() and target.stat().st_size > 0:
        print(f"[OK] Model already present: {target} ({target.stat().st_size / 1e6:.1f} MB)")
        return 0

    print(f"Downloading YOLOv8n model to {target} ...")
    try:
        from detection.object_detection import ensure_model
        from ultralytics import YOLO

        path = ensure_model(target, download=True)
        # Verify that the weights load locally.
        model = YOLO(str(path))
        names = getattr(model, "names", {}) or {}
        print(f"[OK] Model saved: {path} ({path.stat().st_size / 1e6:.1f} MB)")
        print(f"[OK] Model loaded locally with {len(names)} COCO classes.")
        return 0
    except Exception as exc:
        print(f"[ERROR] Model setup failed: {exc}")
        print("Check your internet connection and run 'python setup_model.py' again.")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
