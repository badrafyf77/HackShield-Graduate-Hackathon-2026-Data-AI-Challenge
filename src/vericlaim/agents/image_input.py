"""Read image attachments and record grounded damage observations."""

from io import BytesIO
from pathlib import Path
from collections.abc import Callable

import dspy
from defusedxml import ElementTree
from defusedxml.common import DefusedXmlException
from PIL import Image, ImageOps
from pydantic import Field

from vericlaim.agents.svg import rasterize_svg
from vericlaim.agents.vision import DamageDescriber, DamageDescription, DamageSeverity
from vericlaim.intake import Attachment, NormalizedClaim
from vericlaim.models import yolo
from vericlaim.models.calibrated_severity import area_severity
from vericlaim.schemas import AgentOutput, ErrorState, Evidence
from vericlaim import tracing
from vericlaim.config import MAJOR_MASK_AREA, MODERATE_MASK_AREA

RASTER_FORMATS = {".png": "PNG", ".jpg": "JPEG", ".jpeg": "JPEG", ".webp": "WEBP"}
SeverityEstimator = Callable[[Path, float], float]


class ImageOutput(AgentOutput):
    pngs: dict[int, bytes] = Field(default_factory=dict)
    details: list[str] = Field(default_factory=list)

    def unreadable(self, fields: dict[str, str], detail: str) -> None:
        if ErrorState.LOW_QUALITY not in self.errors:
            self.errors.append(ErrorState.LOW_QUALITY)
        self.details.append(detail)
        self.evidences.append(Evidence(
            **fields, claim="The image attachment could not be assessed.", confidence=0,
            attributes={"analysis": "unreadable"},
        ))


def _read_image(path: Path, *, encode_raster: bool) -> bytes | None:
    extension = path.suffix.lower()
    if extension == ".svg":
        return rasterize_svg(path.read_bytes())
    with Image.open(path, formats=[RASTER_FORMATS[extension]]) as image:
        image.load()
        if not encode_raster:
            return None
        pixels = ImageOps.exif_transpose(image).convert("RGBA")
        pixels.info.clear()
        buffer = BytesIO()
        pixels.save(buffer, format="PNG")
        return buffer.getvalue()


def _evidence_fields(item: Attachment, index: int) -> dict[str, str]:
    return {"evidence_id": f"ev-image-{index}-damage", "source_type": "image", "source_ref": item.source_ref}


def _damage_claim(damage: DamageDescription) -> str:
    if not damage.damage_present:
        return "The image shows no visible vehicle damage."
    parts = ", ".join(part.value.replace("_", " ") for part in damage.parts)
    location = f" to the {parts}" if parts else ""
    return f"The image shows {damage.severity} vehicle damage{location}."


def _mask_severity(detections: list[yolo.Detection]) -> DamageSeverity:
    if not detections:
        return "none"
    largest = max(detection.area_ratio for detection in detections)
    if largest >= MAJOR_MASK_AREA:
        return "major"
    if largest >= MODERATE_MASK_AREA:
        return "moderate"
    return "minor"


def _run_detector(path: Path, index: int, damage: DamageDescription, output: ImageOutput,
                  estimate_severity: SeverityEstimator | None) -> dict:
    try:
        detections = yolo.detect_damage(path)
    except (yolo.ModelUnavailable, RuntimeError, OSError, ValueError) as error:
        tracing.record_exception("yolo")
        output.details.append(f"Image {index} damage detector unavailable ({type(error).__name__}).")
        return {"detector": "unavailable"}

    detector_severity = _mask_severity(detections)
    vision_severity = damage.severity  # kept in the trace so the two models can be scored separately
    severity = detector_severity
    calibration = {}
    if estimate_severity is not None:
        try:
            previous_area = max((item.area_ratio for item in detections), default=0.0)
            area = estimate_severity(path, previous_area)
        except (yolo.ModelUnavailable, RuntimeError, OSError, ValueError) as error:
            tracing.record_exception("calibrated severity")
            output.details.append(f"Image {index} calibrated severity unavailable ({type(error).__name__}).")
            calibration["calibrated_severity_status"] = "unavailable"
        else:
            calibrated_severity = area_severity(area)
            # The fitted area can shrink a large mask below the major boundary.
            if detector_severity != "major":
                severity = calibrated_severity
            calibration.update(calibrated_area_ratio=area, calibrated_severity=calibrated_severity,
                               calibrated_severity_status="assessed" if area > 0 else "no_mask")
    if severity != "none":
        damage.damage_present = True
        damage.severity = severity
    return {
        "detector": "segmentation",
        "vision_severity": vision_severity,
        "detector_severity": detector_severity,
        **calibration,
        "detections": [
            {"class": item.damage_class, "confidence": item.confidence, "area_ratio": item.area_ratio}
            for item in detections
        ],
    }


def image_attachment_evidence(claim: NormalizedClaim, *, describe: DamageDescriber | None = None,
                              estimate_severity: SeverityEstimator | None = None) -> ImageOutput:
    output = ImageOutput()
    for index, item in enumerate(claim.attachments, start=1):
        if item.kind != "image":
            continue
        fields = _evidence_fields(item, index)
        try:
            png = _read_image(item.path, encode_raster=describe is not None)
        except (OSError, ValueError, SyntaxError, ElementTree.ParseError, DefusedXmlException,
                Image.DecompressionBombError) as error:
            tracing.record_exception("image reader")
            output.unreadable(fields, f"Image {index} could not be read ({type(error).__name__}).")
            continue
        if png is not None:
            output.pngs[index] = png
        if describe is None:
            output.evidences.append(Evidence(
                **fields, claim="The image attachment is readable. Visual damage assessment is pending.", confidence=1,
                attributes={"analysis": "attachment_only"},
            ))
            continue
        try:
            damage = describe(dspy.Image(png))
        except Exception as error:
            tracing.record_exception("vision")
            # Provider errors may include request data, so the trace records only the error type.
            output.unreadable(fields, f"Image {index} vision assessment failed ({type(error).__name__}).")
            continue
        detector = {}
        if damage.is_photograph and item.path.suffix.lower() != ".svg":
            detector = _run_detector(item.path, index, damage, output, estimate_severity)
        output.evidences.append(Evidence(
            **fields, claim=_damage_claim(damage), confidence=damage.confidence,
            attributes={**damage.model_dump(mode="json", exclude={"confidence"}), "analysis": "vision", **detector},
        ))
    return output
