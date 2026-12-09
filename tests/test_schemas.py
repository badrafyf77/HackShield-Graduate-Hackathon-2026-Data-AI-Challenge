import json
from pathlib import Path

import pytest
from jsonschema import Draft202012Validator
from langgraph.graph import END, START, StateGraph
from pydantic import ValidationError

from vericlaim.schemas import AgentOutput, ClaimState, Decision, ErrorState, Evidence, EvidenceStore, Finding, FraudContribution

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def official_store():
    return json.loads((ROOT / "data/sample-claim/expected-evidence-store.json").read_text())


@pytest.fixture
def evidence_store_validator():
    schema = json.loads((ROOT / "contracts/evidence-store.schema.json").read_text())
    return Draft202012Validator(schema)


def test_official_evidence_store_round_trips(official_store, evidence_store_validator):
    payload = EvidenceStore.model_validate(official_store).model_dump(mode="json")

    evidence_store_validator.validate(payload)
    assert payload == official_store


def test_extended_store_still_validates_against_the_organiser_schema(official_store, evidence_store_validator):
    store = EvidenceStore.model_validate(official_store)
    ids = [store.evidences[0].evidence_id, store.evidences[1].evidence_id]
    store.fraud.risk_level = "medium"
    store.fraud.contributions = [FraudContribution(signal="Example signal.", weight=0.12, source="rule", evidence_ids=ids)]
    store.consistency.findings = [Finding(code="C04-DATE", severity="minor", message="Example.", evidence_ids=ids)]

    payload = store.model_dump(mode="json")

    evidence_store_validator.validate(payload)
    assert EvidenceStore.model_validate(payload) == store


def test_evidence_serializes_without_optional_source_ref(official_store, evidence_store_validator):
    del official_store["evidences"][0]["source_ref"]
    del official_store["evidences"][0]["attributes"]

    payload = EvidenceStore.model_validate(official_store).model_dump(mode="json")

    evidence_store_validator.validate(payload)
    assert "source_ref" not in payload["evidences"][0]


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("evidence_id", "C-01"),
        ("source_type", "unknown"),
        ("source_ref", None),
        ("confidence", -0.1),
        ("confidence", 1.1),
        ("confidence", True),
        ("confidence", "0.5"),
    ],
)
def test_evidence_rejects_invalid_values(official_store, field, value):
    evidence = official_store["evidences"][0]
    evidence[field] = value

    with pytest.raises(ValidationError, match=field):
        Evidence.model_validate(evidence)


@pytest.mark.parametrize(
    ("route", "requires_review"),
    [("automatic", False), ("human_review", True), ("fraud_review", True)],
)
def test_decision_serializes_review_status_from_route(route, requires_review):
    decision = Decision(
        claim_id="CLM-TEST",
        decision="undetermined" if requires_review else "not_covered",
        route=route,
        fraud_score=None if requires_review else 0.1,
        citations=[],
        confidence=0.8,
        explanation="Schema test decision.",
    )

    payload = decision.model_dump(mode="json")
    assert payload["needs_human_review"] is requires_review
    assert (payload["fraud_score"] is None) is requires_review


def test_claim_state_merges_parallel_specialist_outputs(official_store):
    form_evidence, document_evidence = map(Evidence.model_validate, official_store["evidences"][:2])
    form_output = AgentOutput(evidences=[form_evidence], errors=[ErrorState.LOW_QUALITY])
    document_output = AgentOutput(
        evidences=[document_evidence], errors=[ErrorState.EXTRACTION_FAILED]
    )

    graph = StateGraph(ClaimState)
    graph.add_node("form", lambda _: form_output.model_dump())
    graph.add_node("document", lambda _: document_output.model_dump())
    graph.add_edge(START, "form")
    graph.add_edge(START, "document")
    graph.add_edge("form", END)
    graph.add_edge("document", END)

    state = ClaimState.model_validate(graph.compile().invoke({"claim_id": "CLM-TEST"}))

    assert {evidence.evidence_id for evidence in state.evidences} == {
        form_evidence.evidence_id,
        document_evidence.evidence_id,
    }
    assert set(state.errors) == {ErrorState.LOW_QUALITY, ErrorState.EXTRACTION_FAILED}
