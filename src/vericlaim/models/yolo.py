"""Damage segmentation on real photos. B replaces `detect_damage` with the YOLO-seg model."""

from pathlib import Path
from typing import Literal

from pydantic import BaseModel

from vericlaim.schemas import Probability

DamageClass = Literal["scratch", "paint_chip", "dent", "puncture", "broken_glass", "broken_lamp", "missing_part"]


class ModelUnavailable(RuntimeError):
    """The model or its weights are not installed; callers fall back and say so in the trace."""


class Detection(BaseModel):
    damage_class: DamageClass
    confidence: Probability
    area_ratio: Probability  # mask area / image area
    bbox: tuple[float, float, float, float]


def detect_damage(path: Path) -> list[Detection]:
    """Stub until B ships the weights (2B.4)."""
    raise ModelUnavailable("The damage segmentation model is not available.")
