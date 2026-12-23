"""Extensible classification of COCO labels into humans, animals and others.

The pretrained YOLOv8n model knows the 80 COCO classes only. It cannot identify
every animal species. Regional wildlife (for example wild boar or monkey) needs
a custom-trained model later. Use ``register_animal_class`` to add new labels
after such training, without changing the rest of the application.
"""
from __future__ import annotations

from typing import Any

CATEGORY_HUMAN = "HUMAN"
CATEGORY_ANIMAL = "ANIMAL"
CATEGORY_OTHER = "OTHER"

# COCO labels grouped by category.
HUMAN_CLASSES: set[str] = {"person"}

ANIMAL_CLASSES: set[str] = {
    "dog",
    "cat",
    "cow",
    "sheep",
    "horse",
    "bird",
    "bear",
    "elephant",
}

# Display names and colors (BGR for OpenCV, hex for Streamlit).
CATEGORY_COLORS_BGR: dict[str, tuple[int, int, int]] = {
    CATEGORY_HUMAN: (82, 38, 249),    # #f92672 red-pink
    CATEGORY_ANIMAL: (46, 226, 166),  # #a6e22e green
    CATEGORY_OTHER: (239, 217, 102),  # #66d9ef cyan
}

CATEGORY_COLORS_HEX: dict[str, str] = {
    CATEGORY_HUMAN: "#f92672",
    CATEGORY_ANIMAL: "#a6e22e",
    CATEGORY_OTHER: "#66d9ef",
}

CATEGORY_LABELS: dict[str, str] = {
    CATEGORY_HUMAN: "Human",
    CATEGORY_ANIMAL: "Animal",
    CATEGORY_OTHER: "Other object",
}


def register_animal_class(label: str) -> None:
    """Add a custom animal label (for example from a custom-trained model)."""
    label = label.strip().lower()
    if label:
        ANIMAL_CLASSES.add(label)
        HUMAN_CLASSES.discard(label)


def unregister_animal_class(label: str) -> None:
    label = label.strip().lower()
    if label in ANIMAL_CLASSES and label not in {
        "dog", "cat", "cow", "sheep", "horse", "bird", "bear", "elephant"
    }:
        ANIMAL_CLASSES.discard(label)


def classify_label(label: str) -> str:
    """Map one COCO label to HUMAN, ANIMAL or OTHER."""
    key = str(label).strip().lower()
    if key in HUMAN_CLASSES:
        return CATEGORY_HUMAN
    if key in ANIMAL_CLASSES:
        return CATEGORY_ANIMAL
    return CATEGORY_OTHER


def classify_detections(detections: list[dict[str, Any]]) -> dict[str, Any]:
    """Group detection dictionaries by category and count each category.

    Each detection dict must contain at least ``class_name``. Returns a dict:
    humans, animals, others (lists of labels), counts and total.
    """
    result: dict[str, Any] = {
        "humans": [],
        "animals": [],
        "others": [],
        "human_count": 0,
        "animal_count": 0,
        "other_count": 0,
        "total_count": 0,
    }
    for det in detections:
        label = str(det.get("class_name", "unknown")).lower()
        category = det.get("category") or classify_label(label)
        if category == CATEGORY_HUMAN:
            result["humans"].append(label)
            result["human_count"] += 1
        elif category == CATEGORY_ANIMAL:
            result["animals"].append(label)
            result["animal_count"] += 1
        else:
            result["others"].append(label)
            result["other_count"] += 1
    result["total_count"] = (
        result["human_count"] + result["animal_count"] + result["other_count"]
    )
    return result


def supported_categories() -> dict[str, list[str]]:
    """Return the current label groupings for display or documentation."""
    return {
        "HUMANS": sorted(HUMAN_CLASSES),
        "ANIMALS": sorted(ANIMAL_CLASSES),
    }
