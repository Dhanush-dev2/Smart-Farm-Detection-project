"""Hardware layer: interfaces plus simulated and future ESP32 drivers."""
from .base_camera import BaseCamera
from .base_sensor import BaseSensor
from .simulated_camera import SimulatedCamera
from .simulated_pir import SimulatedPIR
from .esp32_controller import (
    ESP32Camera,
    ESP32Controller,
    ESP32ControllerError,
    ESP32MotionSensor,
)

__all__ = [
    "BaseCamera",
    "BaseSensor",
    "SimulatedCamera",
    "SimulatedPIR",
    "ESP32Camera",
    "ESP32Controller",
    "ESP32ControllerError",
    "ESP32MotionSensor",
]
