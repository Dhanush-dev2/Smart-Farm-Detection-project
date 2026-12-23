"""Common interface for motion sensors (simulated PIR, future real PIR)."""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any


class BaseSensor(ABC):
    """Abstract motion sensor interface.

    Real hardware (for example an HC-SR501 PIR connected to an ESP32) and the
    software simulator must implement the same methods. Detection, decision and
    dashboard code only use this interface.
    """

    name: str = "base_sensor"
    is_simulated: bool = False

    @abstractmethod
    def start(self) -> None:
        """Start monitoring for motion."""

    @abstractmethod
    def stop(self) -> None:
        """Stop monitoring for motion."""

    @abstractmethod
    def is_active(self) -> bool:
        """Return True when the sensor is monitoring."""

    @abstractmethod
    def read(self) -> bool:
        """Return True when motion is currently detected."""

    @abstractmethod
    def status(self) -> dict[str, Any]:
        """Return a status dictionary for the user interface."""
