"""Decision engine: turns raw detections into an intrusion classification.

Rules:
  * person detected                  -> HUMAN_INTRUSION
  * animal detected (no person)      -> ANIMAL_INTRUSION
  * person and animal detected       -> MIXED_INTRUSION
  * no human or animal detected      -> NO_RELEVANT_INTRUSION
  * duplicate events inside the cooldown period are suppressed (should_record False)
"""
from __future__ import annotations

import time
from collections import Counter
from typing import Any, Callable

from detection.classification import (
    CATEGORY_ANIMAL,
    CATEGORY_HUMAN,
    CATEGORY_OTHER,
    CATEGORY_LABELS,
    classify_label,
)

EVENT_HUMAN = "HUMAN_INTRUSION"
EVENT_ANIMAL = "ANIMAL_INTRUSION"
EVENT_MIXED = "MIXED_INTRUSION"
EVENT_NONE = "NO_RELEVANT_INTRUSION"

STATUS_TEXT = {
    EVENT_HUMAN: "HUMAN INTRUSION",
    EVENT_ANIMAL: "ANIMAL INTRUSION",
    EVENT_MIXED: "HUMAN AND ANIMAL INTRUSION",
    EVENT_NONE: "NO RELEVANT INTRUSION",
}


class DecisionEngine:
    """Classify detections and prevent duplicate events with a cooldown."""

    def __init__(
        self,
        cooldown_seconds: float = 10.0,
        clock: Callable[[], float] | None = None,
    ) -> None:
        self.cooldown_seconds = float(cooldown_seconds)
        self._clock = clock or time.monotonic
        self._last_record_time: float | None = None

    # -------------------------------------------------------------- cooldown
    def cooldown_remaining(self, now: float | None = None) -> float:
        """Seconds left before a new event may be recorded (0 when ready)."""
        if self._last_record_time is None or self.cooldown_seconds <= 0:
            return 0.0
        current = self._clock() if now is None else now
        remaining = self.cooldown_seconds - (current - self._last_record_time)
        return max(0.0, remaining)

    def in_cooldown(self, now: float | None = None) -> bool:
        return self.cooldown_remaining(now) > 0.0

    def mark_recorded(self, now: float | None = None) -> None:
        self._last_record_time = self._clock() if now is None else now

    def reset_cooldown(self) -> None:
        self._last_record_time = None

    def set_cooldown(self, seconds: float) -> None:
        self.cooldown_seconds = max(0.0, float(seconds))

    # ------------------------------------------------------------- evaluate
    def evaluate(
        self, detections: list[dict[str, Any]], now: float | None = None
    ) -> dict[str, Any]:
        """Build a decision from detection dicts (class_name, confidence, category).

        When ``should_record`` is True, the cooldown timer is started so the
        next call inside the cooldown period is suppressed.
        """
        current = self._clock() if now is None else now
        humans: list[dict[str, Any]] = []
        animals: list[dict[str, Any]] = []
        others: list[dict[str, Any]] = []
        for det in detections or []:
            label = str(det.get("class_name", "unknown")).lower()
            category = det.get("category") or classify_label(label)
            entry = {"class_name": label, "confidence": float(det.get("confidence", 0.0))}
            if category == CATEGORY_HUMAN:
                humans.append(entry)
            elif category == CATEGORY_ANIMAL:
                animals.append(entry)
            else:
                others.append(entry)

        human_count = len(humans)
        animal_count = len(animals)
        other_count = len(others)
        total_count = human_count + animal_count + other_count

        if human_count and animal_count:
            event_type = EVENT_MIXED
        elif human_count:
            event_type = EVENT_HUMAN
        elif animal_count:
            event_type = EVENT_ANIMAL
        else:
            event_type = EVENT_NONE

        is_intrusion = event_type != EVENT_NONE
        relevant = humans + animals
        confidences = [d["confidence"] for d in relevant] or [
            d["confidence"] for d in others
        ]
        max_confidence = max(confidences) if confidences else 0.0

        # Object label summary, ordered by category, e.g. "person x1, cow x2".
        counts: Counter[str] = Counter()
        for entry in humans + animals + others:
            counts[entry["class_name"]] += 1
        label_parts = [f"{name} x{count}" for name, count in counts.items()]

        suppressed = False
        should_record = True
        reason = ""
        if total_count == 0:
            # Nothing detected at all: do not write an empty event.
            should_record = False
            reason = "No objects detected."
        elif self.in_cooldown(current):
            should_record = False
            suppressed = True
            reason = (
                f"Duplicate event suppressed by cooldown "
                f"({self.cooldown_remaining(current):.1f}s left)."
            )

        alert_level = "NONE"
        if event_type in (EVENT_HUMAN, EVENT_MIXED):
            alert_level = "HIGH"
        elif event_type == EVENT_ANIMAL:
            alert_level = "MEDIUM"

        message = self._build_message(
            event_type, human_count, animal_count, other_count, counts
        )

        if should_record:
            self.mark_recorded(current)

        return {
            "event_type": event_type,
            "detection_status": STATUS_TEXT[event_type],
            "human_count": human_count,
            "animal_count": animal_count,
            "other_count": other_count,
            "object_count": total_count,
            "object_class": ", ".join(label_parts),
            "labels": [name for name, _ in counts.items()],
            "confidence": round(float(max_confidence), 4),
            "is_intrusion": is_intrusion,
            "alert_level": alert_level,
            "message": message,
            "should_record": should_record,
            "suppressed": suppressed,
            "reason": reason,
        }

    @staticmethod
    def _build_message(
        event_type: str,
        human_count: int,
        animal_count: int,
        other_count: int,
        counts: Counter,
    ) -> str:
        if event_type == EVENT_HUMAN:
            return f"HUMAN INTRUSION DETECTED - {human_count} person(s) detected."
        if event_type == EVENT_ANIMAL:
            detail = ", ".join(
                f"{name} x{count}" for name, count in counts.items()
            )
            return f"ANIMAL INTRUSION DETECTED - {animal_count} animal(s): {detail}."
        if event_type == EVENT_MIXED:
            return (
                f"HUMAN AND ANIMAL INTRUSION DETECTED - "
                f"{human_count} person(s) and {animal_count} animal(s)."
            )
        if other_count > 0:
            return f"NO RELEVANT INTRUSION - {other_count} other object(s) detected."
        return "NO RELEVANT INTRUSION - no relevant objects detected."


def category_display(category: str) -> str:
    return CATEGORY_LABELS.get(category, str(category))
