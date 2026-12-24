"""Validation helpers and JSON serializers for API requests/responses."""
from __future__ import annotations

from typing import Any

from database.db import EventRecord
from utils.config import ALERT_SOUNDS, DEFAULT_SETTINGS, SETTING_SCHEMA


class ValidationError(ValueError):
    """Raised when client input fails validation."""


def serialize_event(record: EventRecord | dict[str, Any]) -> dict[str, Any]:
    """Return a JSON-safe event dict with a convenient image URL."""
    if isinstance(record, EventRecord):
        data = {
            "event_id": record.event_id,
            "timestamp": record.timestamp,
            "event_type": record.event_type,
            "object_class": record.object_class,
            "confidence": round(float(record.confidence), 4),
            "object_count": int(record.object_count),
            "image_path": record.image_path,
            "source": record.source,
            "detection_status": record.detection_status,
            "human_count": int(record.human_count),
            "animal_count": int(record.animal_count),
            "other_count": int(record.other_count),
        }
    else:
        data = {
            "event_id": record.get("event_id"),
            "timestamp": record.get("timestamp", ""),
            "event_type": record.get("event_type", ""),
            "object_class": record.get("object_class", ""),
            "confidence": round(float(record.get("confidence", 0.0)), 4),
            "object_count": int(record.get("object_count", 0)),
            "image_path": record.get("image_path", ""),
            "source": record.get("source", ""),
            "detection_status": record.get("detection_status", ""),
            "human_count": int(record.get("human_count", 0)),
            "animal_count": int(record.get("animal_count", 0)),
            "other_count": int(record.get("other_count", 0)),
        }
    event_id = data.get("event_id")
    data["image_url"] = (
        f"/api/events/{event_id}/image"
        if event_id is not None and data.get("image_path")
        else None
    )
    return data


def parse_bool_param(value: Any, default: bool = False) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in ("1", "true", "yes", "on"):
        return True
    if text in ("0", "false", "no", "off"):
        return False
    raise ValidationError(f"Expected boolean value, got '{value}'.")


def parse_int_param(
    value: Any,
    name: str,
    default: int | None = None,
    minimum: int | None = None,
    maximum: int | None = None,
) -> int | None:
    if value is None or str(value).strip() == "":
        return default
    try:
        parsed = int(value)
    except (TypeError, ValueError) as exc:
        raise ValidationError(f"Parameter '{name}' must be an integer.") from exc
    if minimum is not None and parsed < minimum:
        raise ValidationError(f"Parameter '{name}' must be >= {minimum}.")
    if maximum is not None and parsed > maximum:
        raise ValidationError(f"Parameter '{name}' must be <= {maximum}.")
    return parsed


def validate_date_str(value: str | None, name: str) -> str | None:
    if not value or not value.strip():
        return None
    text = value.strip()
    if len(text) != 10 or text[4] != "-" or text[7] != "-":
        raise ValidationError(f"Parameter '{name}' must use YYYY-MM-DD format.")
    try:
        year, month, day = int(text[:4]), int(text[5:7]), int(text[8:10])
        from datetime import date

        date(year, month, day)
    except ValueError as exc:
        raise ValidationError(f"Parameter '{name}' is not a valid date: '{text}'.") from exc
    return text


def validate_settings_patch(payload: Any) -> dict[str, str]:
    """Validate a partial settings update dict against SETTING_SCHEMA."""
    if not isinstance(payload, dict) or not payload:
        raise ValidationError("Request body must be a non-empty JSON object.")

    updates: dict[str, str] = {}
    for key, raw in payload.items():
        if key == "model_path":
            raise ValidationError(
                "Setting 'model_path' cannot be modified via the API for security."
            )
        if key not in DEFAULT_SETTINGS:
            raise ValidationError(f"Unknown setting '{key}'.")
        meta = SETTING_SCHEMA.get(key, {})
        kind = meta.get("type", "str")

        if kind == "float":
            try:
                val = float(raw)
            except (TypeError, ValueError) as exc:
                raise ValidationError(f"Setting '{key}' must be a number.") from exc
            if "min" in meta and val < meta["min"]:
                raise ValidationError(f"Setting '{key}' must be >= {meta['min']}.")
            if "max" in meta and val > meta["max"]:
                raise ValidationError(f"Setting '{key}' must be <= {meta['max']}.")
            updates[key] = str(round(val, 4))
        elif kind == "int":
            try:
                val = int(float(raw))
            except (TypeError, ValueError) as exc:
                raise ValidationError(f"Setting '{key}' must be an integer.") from exc
            if "min" in meta and val < meta["min"]:
                raise ValidationError(f"Setting '{key}' must be >= {meta['min']}.")
            if "max" in meta and val > meta["max"]:
                raise ValidationError(f"Setting '{key}' must be <= {meta['max']}.")
            updates[key] = str(val)
        elif kind == "bool":
            val = parse_bool_param(raw)
            updates[key] = "true" if val else "false"
        else:
            text = str(raw).strip()
            if key == "alert_sound_name" and text not in ALERT_SOUNDS:
                allowed = ", ".join(sorted(ALERT_SOUNDS))
                raise ValidationError(
                    f"Setting 'alert_sound_name' must be one of: {allowed}."
                )
            if key == "image_storage_dir":
                if not text or ".." in text or text.startswith(("/", "\\")) or ":" in text:
                    raise ValidationError(
                        "Setting 'image_storage_dir' must be a safe relative folder name."
                    )
            updates[key] = text

    return updates
