"""Estimate photo damage severity from two calibrated segmentation areas."""

from hashlib import file_digest
from math import expm1, log1p
from pathlib import Path

from pydantic import BaseModel, Field, FiniteFloat
from typing import Annotated

from vericlaim.agents.vision import DamageSeverity
from vericlaim.models import yolo

AREA_SCALE = 100
SEVERITY_CUTS = (0.0498, 0.2718)
AreaWeight = Annotated[FiniteFloat, Field(ge=0)]


def area_severity(area: float) -> DamageSeverity:
    if area <= 0:
        return "none"
    if area >= SEVERITY_CUTS[1]:
        return "major"
    return "moderate" if area >= SEVERITY_CUTS[0] else "minor"


class AreaCalibration(BaseModel):
    weights: tuple[AreaWeight, AreaWeight]
    intercept: FiniteFloat
    candidate_sha256: str
    starting_model_sha256: str

    def estimate(self, previous: float, candidate: float) -> float:
        if previous <= 0 and candidate <= 0:
            return 0.0
        estimate = self.intercept + sum(
            weight * log1p(AREA_SCALE * area)
            for weight, area in zip(self.weights, (previous, candidate), strict=True)
        )
        return expm1(min(log1p(AREA_SCALE), max(0.0, estimate))) / AREA_SCALE


class CalibratedSeverity:
    def __init__(self, model_dir: Path):
        self.weights = (model_dir / "best.pt").resolve()
        self.calibration = AreaCalibration.model_validate_json((model_dir / "calibration.json").read_bytes())
        for path, expected in ((self.weights, self.calibration.candidate_sha256),
                               (yolo.WEIGHTS, self.calibration.starting_model_sha256)):
            with path.open("rb") as stream:
                if file_digest(stream, "sha256").hexdigest() != expected:
                    raise ValueError(f"Severity calibration does not match {path.name}.")

    def __call__(self, path: Path, previous_area: float) -> float:
        return self.calibration.estimate(previous_area, yolo.largest_damage_area(path, self.weights))
