from functools import partial
from io import BytesIO

import dspy
import pytest
from dspy.utils import DummyLM
from PIL import Image

from test_day_two import _ground, run_claim
from vericlaim.agents.arbiter import BlindArbiter, Judgment
from vericlaim.agents.image_input import image_attachment_evidence
from vericlaim.agents.vision import dspy_damage_describer
from vericlaim.schemas import ErrorState, EvidenceStore

DAMAGE = {
    "view": "left", "damage_present": True, "parts": ["front_left_door"],
    "severity": "moderate", "is_photograph": False, "confidence": 0.91,
}


def test_vision_evidence_is_typed_and_arbiter_has_no_image_paths():
    calls = []
    fake_lm = DummyLM([{"damage": DAMAGE}])

    def predict(serialized, _feedback):
        calls.append(serialized)
        store = EvidenceStore.model_validate_json(serialized)
        return Judgment(decision="covered", confidence=0.9, grounds=[_ground(store, "C-01"), _ground(store, "C-05")])

    state = run_claim(
        analyze_images=partial(image_attachment_evidence, describe=dspy_damage_describer(fake_lm)),
        arbitrate_store=BlindArbiter(predict),
    )

    (evidence,) = [item for item in state.store.evidences if item.source_type == "image"]
    assert evidence.evidence_id == "ev-image-1-damage"
    assert evidence.confidence == 0.91
    assert evidence.attributes == {key: value for key, value in DAMAGE.items() if key != "confidence"} | {"analysis": "vision"}
    assert evidence.claim == "The image shows moderate vehicle damage to the front left door."
    (serialized,) = calls
    for fragment in ("source_ref", "damage-left-side.svg", "image-1.png", "base64", "iVBOR"):
        assert fragment not in serialized


def test_vision_receives_png_and_only_png():
    def describe(image):
        assert isinstance(image, dspy.Image)
        assert image.url.startswith("data:image/png;base64,")
        with image.to_pil() as pixels:
            assert pixels.size == (1200, 700)
        return dspy_damage_describer(DummyLM([{"damage": DAMAGE}]))(image)

    state = run_claim(analyze_images=partial(image_attachment_evidence, describe=describe))
    assert next(ev for ev in state.store.evidences if ev.source_type == "image").attributes["analysis"] == "vision"
    with Image.open(BytesIO(state.image_pngs[1])) as png:
        assert png.format == "PNG"


def test_image_without_vision_has_no_damage_judgment():
    state = run_claim()
    (evidence,) = [item for item in state.store.evidences if item.source_type == "image"]
    assert evidence.evidence_id == "ev-image-1-damage"
    assert evidence.attributes == {"analysis": "attachment_only"}
    assert state.decision.route == "automatic"


def test_vision_failure_records_unreadable_and_routes_to_review():
    def describe(_image):
        raise TimeoutError("Vision service timed out")

    state = run_claim(analyze_images=partial(image_attachment_evidence, describe=describe))
    (evidence,) = [item for item in state.store.evidences if item.source_type == "image"]
    assert evidence.evidence_id == "ev-image-1-damage"
    assert evidence.attributes == {"analysis": "unreadable"}
    assert evidence.confidence == 0
    assert state.decision.route == "human_review"
    assert state.decision.citations == ["C-03", "ev-form-damage-evidence-check", evidence.evidence_id]
    assert "could not be read or assessed" in state.decision.explanation
    event = next(event for event in state.trace if event.node == "image")
    assert event.errors == [ErrorState.LOW_QUALITY]
    assert "vision assessment failed (TimeoutError)" in event.detail


def _photo_analyzer(tmp_path, *, estimate_severity=None):
    photo = tmp_path / "original-picture.jpg"
    Image.new("RGB", (64, 48), "gray").save(photo)

    def analyze(claim):
        claim = claim.model_copy(deep=True)
        claim.attachments[0].path = photo
        return image_attachment_evidence(
            claim, describe=dspy_damage_describer(DummyLM([{"damage": {**DAMAGE, "is_photograph": True}}])),
            estimate_severity=estimate_severity,
        )

    return photo, analyze


def test_photo_detector_receives_original_and_reports_largest_mask(tmp_path, monkeypatch):
    from vericlaim.models import yolo

    photo, analyze = _photo_analyzer(tmp_path)

    def detect(path):
        assert path == photo
        return [
            yolo.Detection(damage_class="dent", confidence=0.89, area_ratio=0.3, bbox=(1, 2, 40, 45)),
            yolo.Detection(damage_class="scratch", confidence=0.8, area_ratio=0.001, bbox=(1, 2, 4, 5)),
        ]

    monkeypatch.setattr(yolo, "detect_damage", detect)
    state = run_claim(analyze_images=analyze)
    (evidence,) = [ev for ev in state.store.evidences if ev.source_type == "image"]
    assert evidence.attributes["detections"] == [
        {"class": "dent", "confidence": 0.89, "area_ratio": 0.3},
        {"class": "scratch", "confidence": 0.8, "area_ratio": 0.001},
    ]
    assert evidence.attributes["detector_severity"] == evidence.attributes["severity"] == "major"


def test_missing_detector_keeps_vision_result_and_routes_to_review(tmp_path, monkeypatch):
    from vericlaim.models import yolo

    _, analyze = _photo_analyzer(tmp_path)

    def unavailable(_path):
        raise yolo.ModelUnavailable("Test detector unavailable")

    monkeypatch.setattr(yolo, "detect_damage", unavailable)
    state = run_claim(analyze_images=analyze)
    (evidence,) = [ev for ev in state.store.evidences if ev.source_type == "image"]
    assert evidence.attributes["detector"] == "unavailable"
    assert evidence.attributes["analysis"] == "vision"
    assert evidence.attributes["damage_present"] is True
    assert evidence.attributes["severity"] == "moderate"
    assert state.decision.route == "human_review"
    assert state.decision.citations == ["C-03", "ev-form-damage-evidence-check", evidence.evidence_id]
    assert "detector was unavailable" in state.decision.explanation
    assert "detector unavailable (ModelUnavailable)" in next(event for event in state.trace if event.node == "image").detail


@pytest.mark.parametrize("detector_area, detector_label, effective", [
    (0.28, "major", "major"), (0.03, "minor", "moderate"),
])
def test_calibrated_photo_severity_preserves_original_major_predictions(
        tmp_path, monkeypatch, detector_area, detector_label, effective):
    from vericlaim.models import yolo

    def calibrate(path, area):
        assert path == photo
        assert area == detector_area
        return 0.10

    photo, analyze = _photo_analyzer(tmp_path, estimate_severity=calibrate)
    detection = yolo.Detection(damage_class="dent", confidence=0.9, area_ratio=detector_area, bbox=(1, 2, 40, 45))
    monkeypatch.setattr(yolo, "detect_damage", lambda path: [detection])
    state = run_claim(analyze_images=analyze)
    evidence, = [ev for ev in state.store.evidences if ev.source_type == "image"]
    assert evidence.attributes["detector_severity"] == detector_label
    assert evidence.attributes["calibrated_severity"] == "moderate"
    assert evidence.attributes["severity"] == effective
    assert evidence.attributes["calibrated_area_ratio"] == 0.10
    assert evidence.claim == f"The image shows {effective} vehicle damage to the front left door."


def test_svg_never_calls_detector_even_if_vision_says_photograph(monkeypatch):
    from vericlaim.models import yolo

    def detect(_path):
        raise AssertionError("The detector must only see original raster photos")

    monkeypatch.setattr(yolo, "detect_damage", detect)
    describe = dspy_damage_describer(DummyLM([{"damage": {**DAMAGE, "is_photograph": True}}]))
    state = run_claim(analyze_images=partial(image_attachment_evidence, describe=describe))
    (evidence,) = [ev for ev in state.store.evidences if ev.source_type == "image"]
    assert "detector" not in evidence.attributes
