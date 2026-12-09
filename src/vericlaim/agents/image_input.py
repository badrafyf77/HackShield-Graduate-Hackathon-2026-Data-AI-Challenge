"""Check whether an image attachment is readable before it counts as evidence."""

from pathlib import Path

from defusedxml import ElementTree
from defusedxml.common import DefusedXmlException
from PIL import Image

from vericlaim.intake import NormalizedClaim
from vericlaim.schemas import AgentOutput, ErrorState, Evidence

SVG_NAMESPACE = "{http://www.w3.org/2000/svg}"
RASTER_FORMATS = {".png": "PNG", ".jpg": "JPEG", ".jpeg": "JPEG", ".webp": "WEBP"}


def _is_readable(path: Path) -> bool:
    extension = path.suffix.lower()
    try:
        if extension == ".svg":
            root = ElementTree.parse(path).getroot()
            return root.tag in {"svg", f"{SVG_NAMESPACE}svg"}
        with Image.open(path, formats=[RASTER_FORMATS[extension]]) as image:
            image.load()
            return True
    except (OSError, ValueError, SyntaxError, ElementTree.ParseError, DefusedXmlException, Image.DecompressionBombError):
        return False


def image_attachment_evidence(claim: NormalizedClaim) -> AgentOutput:
    """Record readable attachments while the vision analyst is unavailable."""
    output = AgentOutput()
    for index, item in enumerate(claim.attachments, start=1):
        if item.kind != "image" or not item.path.is_file():
            continue
        if not _is_readable(item.path):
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
