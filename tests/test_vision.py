from functools import partial
from io import BytesIO

import dspy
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
    assert (state.decision.route, state.decision.citations) == ("human_review", ["C-03"])
    event = next(event for event in state.trace if event.node == "image")
    assert event.errors == [ErrorState.LOW_QUALITY]
    assert "vision assessment failed (TimeoutError)" in event.detail
