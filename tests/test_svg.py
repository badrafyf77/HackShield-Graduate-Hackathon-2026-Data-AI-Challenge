from io import BytesIO
from pathlib import Path
from xml.etree import ElementTree

import pytest
from PIL import Image

from vericlaim.cli import main

from vericlaim.agents.image_input import image_attachment_evidence
from vericlaim.agents.svg import rasterize_svg, sanitize_svg
from vericlaim.intake import load_submissions, normalize_claim
from vericlaim.schemas import ErrorState

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
SAMPLE = DATA / "sample-claim"
LABELS = (
    "DONNEE SYNTHETIQUE", "aucun dommage", "portiere avant gauche", "pare-chocs intact", "zone rouge",
    "carrosserie intacte", "Pare-chocs avant", "Zone a analyser",
)


@pytest.mark.parametrize("name", ["damage-front-bumper.svg", "damage-left-side.svg", "damage-rear-view.svg"])
def test_sample_svg_renders_without_labels(name):
    source = (SAMPLE / name).read_bytes()
    sanitized = sanitize_svg(source)
    assert all(label not in sanitized for label in LABELS)
    svg = ElementTree.fromstring(source)
    with Image.open(BytesIO(rasterize_svg(source))) as png:
        assert png.format == "PNG"
        assert png.size == (int(svg.attrib["width"]), int(svg.attrib["height"]))
        png.load()


def test_sanitizer_removes_nonvisual_elements_and_external_links():
    source = b"""<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink"
        aria-label="label" role="img">
      <!-- comment --><tspan>span</tspan><textPath>path</textPath><foreignObject>foreign</foreignObject>
      <metadata>data</metadata><script>code</script>
      <use href="#shape" xlink:href="https://example.invalid/shape" aria-hidden="true"/>
      <image href="other.png"/><rect id="shape" width="10" height="10"/>
    </svg>"""
    sanitized = sanitize_svg(source)
    assert all(token not in sanitized for token in (
        "aria-", "role=", "comment", "tspan", "textPath", "foreignObject", "metadata", "script",
        "example.invalid", "other.png",
    ))
    assert 'href="#shape"' in sanitized


@pytest.mark.parametrize("entities", [
    '<!ENTITY e0 "ha">' + "".join(f'<!ENTITY e{i} "{f"&e{i - 1};" * 10}">' for i in range(1, 10)),
    '<!ENTITY e9 SYSTEM "file:///etc/passwd">',
])
def test_entity_declarations_are_low_quality(tmp_path, entities):
    (submission,) = load_submissions(SAMPLE, DATA)
    claim = normalize_claim(submission)
    svg = tmp_path / "unsafe.svg"
    svg.write_text(f'<!DOCTYPE svg [{entities}]><svg xmlns="http://www.w3.org/2000/svg"><text>&e9;</text></svg>')
    claim.attachments[0].path = svg

    output = image_attachment_evidence(claim)
    assert output.errors == [ErrorState.LOW_QUALITY]
    assert output.evidences[0].attributes["analysis"] == "unreadable"
    assert set(output.pngs) == {2, 3}


def test_cli_saves_png_next_to_decision(tmp_path):
    assert main([str(SAMPLE), "--output", str(tmp_path)]) == 0
    (decision,) = tmp_path.glob("run-*/*/decision.json")
    with Image.open(decision.with_name("image-1.png")) as png:
        assert png.size == (1200, 700)
    evidence = decision.with_name("evidence-store.json").read_text()
    assert "image-1.png" not in evidence
    assert "iVBOR" not in evidence
