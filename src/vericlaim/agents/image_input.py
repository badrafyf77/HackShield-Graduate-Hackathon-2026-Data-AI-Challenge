"""Check whether an image attachment is readable before it counts as evidence."""

from pathlib import Path

from pydantic import Field

from defusedxml import ElementTree
from defusedxml.common import DefusedXmlException
from PIL import Image

from vericlaim.agents.svg import rasterize_svg
from vericlaim.intake import NormalizedClaim
from vericlaim.schemas import AgentOutput, ErrorState, Evidence

RASTER_FORMATS = {".png": "PNG", ".jpg": "JPEG", ".jpeg": "JPEG", ".webp": "WEBP"}


class ImageOutput(AgentOutput):
    pngs: dict[int, bytes] = Field(default_factory=dict)
    details: list[str] = Field(default_factory=list)


def _read_image(path: Path) -> bytes | None:
    extension = path.suffix.lower()
    if extension == ".svg":
        return rasterize_svg(path.read_bytes())
    with Image.open(path, formats=[RASTER_FORMATS[extension]]) as image:
        image.load()
    return None


def image_attachment_evidence(claim: NormalizedClaim) -> ImageOutput:
    """Record readable attachments while the vision analyst is unavailable."""
    output = ImageOutput()
    for index, item in enumerate(claim.attachments, start=1):
        if item.kind != "image":
            continue
        try:
            if (png := _read_image(item.path)) is not None:
                output.pngs[index] = png
        except (OSError, ValueError, SyntaxError, ElementTree.ParseError, DefusedXmlException,
                Image.DecompressionBombError) as error:
            output.details.append(f"Image {index} could not be read ({type(error).__name__}).")
            if ErrorState.LOW_QUALITY not in output.errors:
                output.errors.append(ErrorState.LOW_QUALITY)
            # Recorded so routing can see the unusable photo from the EvidenceStore alone.
            output.evidences.append(Evidence(
                evidence_id=f"ev-image-attachment-{index}", source_type="image", source_ref=item.source_ref,
                claim="The image attachment could not be read.", confidence=0, attributes={"analysis": "unreadable"},
            ))
            continue
        output.evidences.append(Evidence(
            evidence_id=f"ev-image-attachment-{index}", source_type="image", source_ref=item.source_ref,
            claim="The image attachment is readable. Visual damage assessment is pending.", confidence=1,
            attributes={"analysis": "attachment_only"},
        ))
    return output
