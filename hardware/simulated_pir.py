"""Software-simulated PIR motion sensor.

This is a simulator, not a physical HC-SR501 sensor. The user triggers motion
manually from the Hardware Simulation page. The interface matches BaseSensor
so a real ESP32/PIR driver can replace it later.
"""
from __future__ import annotations

import threading
import time
from datetime import datetime
from typing import Any

from .base_sensor import BaseSensor


class SimulatedPIR(BaseSensor):
    name = "Simulated PIR (HC-SR501 simulator)"
    is_simulated = True

    def __init__(self) -> None:
        self._active = False
        self._motion = False
        self._motion_events = 0
        self._last_motion_time: float | None = None
        self._last_motion_iso: str | None = None
        self._lock = threading.Lock()

    # ----------------------------------------------------------- BaseSensor
    def start(self) -> None:
        with self._lock:
            self._active = True

    def stop(self) -> None:
        with self._lock:
            self._active = False
            self._motion = False

    def is_active(self) -> bool:
        return self._active

    def read(self) -> bool:
        """Return True if simulated motion is currently present."""
        with self._lock:
            if not self._active:
                return False
            if self._motion:
                # Motion holds for a short simulated hold time (2 seconds).
                if self._last_motion_time and (time.monotonic() - self._last_motion_time) > 2.0:
                    self._motion = False
                else:
                    return True
        return False

    def status(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "mode": "SIMULATION",
            "monitoring": self._active,
            "motion_detected": self.read(),
            "motion_events": self._motion_events,
            "last_motion": self._last_motion_iso,
        }

    # ------------------------------------------------------ simulator methods
    def simulate_motion(self) -> bool:
        """Simulate a PIR motion event. Returns False when not monitoring."""
        with self._lock:
            if not self._active:
                return False
            self._motion = True
            self._motion_events += 1
            self._last_motion_time = time.monotonic()
            self._last_motion_iso = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            return True

    def simulate_no_motion(self) -> None:
        """Clear the current simulated motion state."""
        with self._lock:
            self._motion = False

    def reset(self) -> None:
        with self._lock:
            self._motion = False
            self._motion_events = 0
            self._last_motion_time = None
            self._last_motion_iso = None
