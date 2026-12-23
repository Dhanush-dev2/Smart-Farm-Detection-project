"""Local alert system: on-screen alerts (shown by the UI) and optional sound.

No cloud or internet notifications are used. Sound playback uses the Windows
``winsound`` module when available and silently skips otherwise.
"""
from __future__ import annotations

import sys
from datetime import datetime
from pathlib import Path
from typing import Any

from utils.config import get_alert_sound_path

try:  # Windows only
    import winsound  # type: ignore
except ImportError:  # pragma: no cover - non-Windows
    winsound = None


class LocalAlertSystem:
    """Creates alert data for the UI and plays an optional local sound."""

    def __init__(self, sound_path: str | Path | None = None) -> None:
        self.sound_path = Path(sound_path) if sound_path else get_alert_sound_path()

    def play_sound(self) -> bool:
        """Play the local WAV file (async, non-blocking). Returns True if started."""
        if winsound is None:
            return False
        try:
            if self.sound_path.exists():
                winsound.PlaySound(
                    str(self.sound_path),
                    winsound.SND_FILENAME | winsound.SND_ASYNC | winsound.SND_NODEFAULT,
                )
            else:
                winsound.MessageBeep(winsound.MB_ICONEXCLAMATION)
            return True
        except Exception:
            return False

    @staticmethod
    def build_alert(decision: dict[str, Any], timestamp: str | None = None) -> dict[str, Any] | None:
        """Return alert details for an intrusion decision, or None for no alert."""
        if not decision or not decision.get("is_intrusion"):
            return None
        return {
            "timestamp": timestamp or datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "event_type": decision.get("event_type", ""),
            "status": decision.get("detection_status", ""),
            "category": decision.get("detection_status", ""),
            "message": decision.get("message", ""),
            "human_count": int(decision.get("human_count", 0)),
            "animal_count": int(decision.get("animal_count", 0)),
            "object_count": int(decision.get("object_count", 0)),
            "object_class": decision.get("object_class", ""),
            "alert_level": decision.get("alert_level", "NONE"),
        }

    def trigger(self, decision: dict[str, Any], sound_enabled: bool = True,
                timestamp: str | None = None) -> dict[str, Any]:
        """Build an alert and play the sound if enabled.

        Returns ``{"alert": dict|None, "sound_played": bool}``. Never raises.
        """
        alert = self.build_alert(decision, timestamp)
        sound_played = False
        if alert is not None and sound_enabled:
            sound_played = self.play_sound()
        return {"alert": alert, "sound_played": sound_played}
