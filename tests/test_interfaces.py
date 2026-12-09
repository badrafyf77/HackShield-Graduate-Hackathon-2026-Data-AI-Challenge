"""Contract tests for the hooks B delivers (PLAN_V2 §2). Run them before handing over a replacement."""

import inspect
import json
from pathlib import Path
from typing import get_type_hints

import pytest
from jsonschema import Draft202012Validator
from PIL import Image

from vericlaim.agents.document import extract_demo_estimate
from vericlaim.agents.fraud import score_fraud
from vericlaim.graph import PipelineState, build_graph
from vericlaim.intake import load_submissions
from vericlaim.models.yolo import Detection, ModelUnavailable, detect_damage
from vericlaim.retrieval import ClauseIndex, read_clauses
from vericlaim.schemas import ConsistencyAssessment, Evidence, EvidenceStore, FraudAssessment

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
BATCH = DATA / "synthetic-dataset"
SCHEMA = ROOT / "contracts/evidence-store.schema.json"
HISTORY = Evidence(
    evidence_id="ev-form-claim-history", source_type="form", confidence=1, claim="Claim history: past_claims 2.",
    attributes={"past_claims": 2, "police_report": False, "witness": None, "fault_policyholder": True,
                "accident_urban": None, "vehicle_age_years": 7, "address_change_years": None, "supplements": 1},
)


def _store(position: int) -> EvidenceStore:
    index = ClauseIndex(read_clauses(BATCH / "contracts/auto-policy-synthetic.md", DATA))
    validator = Draft202012Validator(json.loads(SCHEMA.read_text(encoding="utf-8")))
    graph = build_graph(extract_demo_estimate, index, validator)
    return PipelineState.model_validate(graph.invoke({"submission": load_submissions(BATCH, DATA)[position]})).store


def test_score_fraud_signature():
    assert list(inspect.signature(score_fraud).parameters) == ["evidences", "consistency"]
    hints = get_type_hints(score_fraud)
    assert hints == {"evidences": list[Evidence], "consistency": ConsistencyAssessment, "return": FraudAssessment}


@pytest.mark.parametrize("position", [0, 2])
@pytest.mark.parametrize("with_history", [False, True])
def test_score_fraud_output_contract(position, with_history):
    store = _store(position)
    evidences = [*store.evidences, HISTORY] if with_history else store.evidences

    result = score_fraud(evidences, store.consistency)

    assert isinstance(result, FraudAssessment)
    assert 0 <= result.score <= 0.95
    assert result.risk_level in {"low", "medium", "high"}
    if result.score > 0:
        assert result.contributions, "a non-zero score must list its contributions"
    ids = {item.evidence_id for item in evidences}
    for item in result.contributions:
        assert item.evidence_ids and set(item.evidence_ids) <= ids, f"{item.signal!r} cites evidence not in the store"
    assert all("fraud" not in text.casefold() for text in [*result.signals, *(c.signal for c in result.contributions)])
    if any(item.severity == "material" for item in store.consistency.findings):
        assert result.risk_level == "high"


def test_score_fraud_without_history_never_flags_a_clean_claim():
    store = _store(0)
    assert score_fraud(store.evidences, store.consistency).risk_level == "low"


def test_detect_damage_signature():
    assert list(inspect.signature(detect_damage).parameters) == ["path"]
    assert get_type_hints(detect_damage)["return"] == list[Detection]
    assert set(Detection.model_fields) == {"damage_class", "confidence", "area_ratio", "bbox"}


def test_detect_damage_returns_detections_or_says_it_is_unavailable(tmp_path):
    photo = tmp_path / "photo.jpg"
    Image.new("RGB", (64, 48), "gray").save(photo)
    try:
        detections = detect_damage(photo)
    except ModelUnavailable:
        return
    assert all(isinstance(item, Detection) for item in detections)
