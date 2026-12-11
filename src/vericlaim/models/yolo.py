"""Optional CPU damage segmentation on real photos."""

from functools import lru_cache
from pathlib import Path
from threading import Lock
from typing import TYPE_CHECKING, Literal

from pydantic import BaseModel

from vericlaim.schemas import Probability

if TYPE_CHECKING:
    from ultralytics import YOLO

WEIGHTS = Path(__file__).resolve().parents[3] / "models/yolo/best.pt"
_PREDICT_LOCK = Lock()

DamageClass = Literal["scratch", "paint_chip", "dent", "puncture", "broken_glass", "broken_lamp", "missing_part"]


class ModelUnavailable(RuntimeError):
    """The model or its weights are not installed; callers fall back and say so in the trace."""


class Detection(BaseModel):
    damage_class: DamageClass
    confidence: Probability
    area_ratio: Probability  # mask area / image area
    bbox: tuple[float, float, float, float]


@lru_cache(maxsize=1)
def _load_model() -> "YOLO":
    return _load_weights(WEIGHTS)


def _load_weights(path: Path) -> "YOLO":
    if not path.is_file():
        raise ModelUnavailable("The YOLO damage segmentation weights are missing.")
    try:
        from ultralytics import YOLO
    except ImportError as error:
        raise ModelUnavailable("The optional vision dependencies are unavailable.") from error
    try:
        return YOLO(str(path))
    except (OSError, RuntimeError, ValueError) as error:
        raise ModelUnavailable("The YOLO damage segmentation weights could not be loaded.") from error


@lru_cache(maxsize=2)
def _load_severity_model(path: Path) -> "YOLO":
    return _load_weights(path)


def _mask_areas(result):
    height, width = result.orig_shape
    return (mask.count_nonzero().item() / (height * width)
            for mask in result.masks.data) if result.masks is not None else iter(())


def largest_damage_area(path: Path, weights: Path) -> float:
    with _PREDICT_LOCK:
        result, = _load_severity_model(weights).predict(source=str(path), device="cpu", imgsz=640,
                                                       retina_masks=True, verbose=False)
    return max(_mask_areas(result), default=0.0)


def detect_damage(path: Path) -> list[Detection]:
    with _PREDICT_LOCK:
        result, = _load_model().predict(source=str(path), device="cpu", retina_masks=True, verbose=False)
    if result.masks is None:
        return []
    return [
        Detection(
            damage_class=result.names[int(box.cls.item())],
            confidence=float(box.conf.item()),
            area_ratio=area,
            bbox=tuple(box.xyxy[0].tolist()),
        )
        for box, area in zip(result.boxes, _mask_areas(result), strict=True)
    ]
