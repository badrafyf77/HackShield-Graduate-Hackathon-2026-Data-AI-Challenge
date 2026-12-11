import json
import shutil
from pathlib import Path

import pytest
from dspy.utils import DummyLM
from jsonschema import Draft202012Validator

from vericlaim import cli
from vericlaim.agents.document import DSPyEstimateExtractor, extract_demo_estimate

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
BATCH = DATA / "synthetic-dataset"
SCHEMA = ROOT / "contracts/evidence-store.schema.json"


def _json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _run(input_path, output, dataset_root=DATA, extra=()):
    assert cli.main([
        str(input_path), "--dataset-root", str(dataset_root), "--schema", str(SCHEMA),
        "--output", str(output), *extra,
    ]) == 0
    return next(output.glob("run-*"))


@pytest.fixture
def dataset(tmp_path):
    return shutil.copytree(DATA, tmp_path / "data", ignore=shutil.ignore_patterns("raw"))


def test_official_cases_through_cli_with_fake_lm(tmp_path, monkeypatch):
    estimate = DATA / "sample-claim/repair-estimate.txt"
    expected_fields = extract_demo_estimate(estimate.read_text(encoding="utf-8"))
    fake_lm = DummyLM([{"estimate": expected_fields.model_dump()}] * 3)
    monkeypatch.setattr(cli, "extract_demo_estimate", DSPyEstimateExtractor(fake_lm))

    run = _run(BATCH, tmp_path / "results")

    validator = Draft202012Validator(_json(SCHEMA))
    for expected in _json(BATCH / "expected-results.json"):
        case = run / expected["claim_id"]
        decision = _json(case / "decision.json")
        assert decision["decision"] == expected["coverage_decision"]
        assert decision["route"] == expected["route"]
        assert set(expected["required_citations"]) <= set(decision["citations"])
        trace = [json.loads(line) for line in (case / "trace.jsonl").read_text(encoding="utf-8").splitlines()]
        assert {event["node"] for event in trace} >= {"intake", "form", "document", "image", "evidence_gate"}
        store = _json(case / "evidence-store.json")
        validator.validate(store)
        assert store["fraud"]["risk_level"] == expected["fraud_risk"]
        assert (decision["fraud_score"] is None) == (expected["fraud_risk"] == "unknown")
        evidence_ids = {item["evidence_id"] for item in store["evidences"]}
        clause_ids = {item["attributes"]["clause_id"] for item in store["evidences"] if item["source_type"] == "contract"}
        assert set(decision["citations"]) <= evidence_ids | clause_ids
        nodes = [event["node"] for event in trace]
        assert nodes[:2] == ["intake", "classify"] and set(nodes[2:5]) == {"form", "document", "image"}
        assert nodes[5:] == ["contract", "consistency", "fraud", "evidence_gate", "arbitrate", "output_check",
                             "citation_check", "letter", "router"]

    assert _json(run / "CLM-SYN-001/decision.json")["eligible_amount_eur"] == 1550
    fraud = _json(run / "CLM-SYN-003/decision.json")
    assert any("predates" in signal for signal in fraud["fraud_signals"])
    assert any("amount differs" in signal for signal in fraud["fraud_signals"])


def test_inline_policy_and_nested_form_normalize_through_cli(tmp_path):
    run = _run(DATA / "sample-claim", tmp_path / "results")
    case = run / "CLM-DEMO-001"
    assert _json(case / "decision.json")["route"] == "human_review"
    store = _json(case / "evidence-store.json")
    fields = {item["evidence_id"]: item for item in store["evidences"]}
    assert fields["ev-form-declared-amount"]["attributes"]["amount_eur"] == 1850
    assert fields["ev-form-incident-type"]["attributes"]["incident_type"] == "collision"
    assert fields["ev-pdf-damaged-parts"]["attributes"]["parts"] == ["aile avant gauche", "portiere avant gauche"]


def test_official_demo_runs_without_answer_files(dataset, tmp_path):
    (dataset / "synthetic-dataset/expected-results.json").unlink()
    (dataset / "sample-claim/expected-evidence-store.json").unlink()

    run = _run(dataset / "synthetic-dataset", tmp_path / "results", dataset)

    decisions = [_json(path)["route"] for path in sorted(run.glob("*/decision.json"))]
    assert decisions == ["automatic", "human_review", "fraud_review", "automatic"]


def test_unavailable_extraction_reaches_review(dataset, tmp_path, monkeypatch):
    def unavailable(_text):
        raise TimeoutError("Test model timeout")

    monkeypatch.setattr(cli, "extract_demo_estimate", unavailable)
    run = _run(dataset / "synthetic-dataset", tmp_path / "results", dataset)

    case = run / "CLM-SYN-001"
    decision = _json(case / "decision.json")
    trace = [json.loads(line) for line in (case / "trace.jsonl").read_text(encoding="utf-8").splitlines()]
    assert decision["route"] == "human_review"
    assert "extraction_failed" in next(event for event in trace if event["node"] == "document")["errors"]


def test_deleted_estimate_routes_to_review(dataset, tmp_path):
    (dataset / "sample-claim/repair-estimate.txt").unlink()
    run = _run(dataset / "synthetic-dataset", tmp_path / "results", dataset)
    case = run / "CLM-SYN-001"
    decision = _json(case / "decision.json")
    assert decision["route"] == "human_review"
    assert decision["fraud_score"] is None
    assert decision["citations"] == ["C-03", "ev-form-damage-evidence-check"]
    assert _json(case / "evidence-store.json")["fraud"]["risk_level"] == "unknown"


def test_corrupt_image_prevents_automatic_approval(dataset, tmp_path):
    (dataset / "sample-claim/damage-left-side.svg").write_text("This is not an SVG document.", encoding="utf-8")

    run = _run(dataset / "synthetic-dataset", tmp_path / "results", dataset)

    case = run / "CLM-SYN-001"
    decision = _json(case / "decision.json")
    trace = [json.loads(line) for line in (case / "trace.jsonl").read_text(encoding="utf-8").splitlines()]
    assert decision["route"] == "human_review"
    assert decision["eligible_amount_eur"] is None
    assert "low_quality" in next(event for event in trace if event["node"] == "image")["errors"]


def test_reused_clause_id_with_changed_coverage_goes_to_review(dataset, tmp_path):
    contract = dataset / "synthetic-dataset/contracts/auto-policy-synthetic.md"
    wording = contract.read_text(encoding="utf-8")
    contract.write_text(wording.replace("Collision damage is covered", "Collision damage is excluded"), encoding="utf-8")

    run = _run(dataset / "synthetic-dataset", tmp_path / "results", dataset)

    case = run / "CLM-SYN-001"
    decision = _json(case / "decision.json")
    assert decision["route"] == "human_review"
    assert decision["eligible_amount_eur"] is None
    assert {"C-01", "ev-form-policy-coverage", "ev-form-incident-type"} <= set(decision["citations"])
    assert "policy wording differs" in decision["explanation"]


@pytest.mark.parametrize("change", ["malformed_json", "out_of_domain", "outside_dataset_root"])
def test_invalid_claims_produce_a_review_artifact(dataset, tmp_path, change):
    source = dataset / "sample-claim/claim.json"
    payload = _json(source)
    if change == "out_of_domain":
        payload["domain"] = "home"
    elif change == "outside_dataset_root":
        payload["attachments"][0]["path"] = "../../outside.svg"
    source.write_text("{" if change == "malformed_json" else json.dumps(payload), encoding="utf-8")

    run = _run(source, tmp_path / "results", dataset)
    case = next(run.iterdir())
    decision = _json(case / "decision.json")
    assert decision["route"] == "human_review"
    assert decision["decision"] == "undetermined"
    intake_event = json.loads((case / "trace.jsonl").read_text(encoding="utf-8").splitlines()[0])
    assert intake_event["errors"] == ["invalid_input"]


def test_small_amount_discrepancy_does_not_flag_claim(dataset, tmp_path):
    source = dataset / "synthetic-dataset/claims.json"
    first, *_ = _json(source)
    first["estimated_amount_eur"] = 1905.5
    source.write_text(json.dumps([first]), encoding="utf-8")

    run = _run(source, tmp_path / "results", dataset)

    decision = _json(run / "CLM-SYN-001/decision.json")
    assert decision["route"] == "automatic"
    assert decision["fraud_signals"] == []


def test_claim_outside_policy_period_is_excluded(dataset, tmp_path):
    source = dataset / "synthetic-dataset/claims.json"
    first, *_ = _json(source)
    first["incident"]["date"] = "2027-01-01"
    source.write_text(json.dumps([first]), encoding="utf-8")

    run = _run(source, tmp_path / "results", dataset)

    decision = _json(run / "CLM-SYN-001/decision.json")
    assert decision["route"] == "automatic"
    assert decision["decision"] == "not_covered"
    assert "ev-form-policy-period" in decision["citations"]


GENERATED_CLAIM = {
    "claim_id": "CLM-GEN-7F3A2C", "policy_id": "POL-SYN-AUTO-001", "domain": "auto", "declared_at": "2026-11-18",
    "incident": {"date": "2026-11-17", "type": "collision", "description": "Lateral impact while parking."},
    "estimated_amount_eur": 1850,
    "attachments": ["../sample-claim/damage-left-side.svg", "../sample-claim/repair-estimate.txt"],
    "reported_by": "policyholder",
    "history": {"past_claims": 0, "police_report": True, "witness": False, "fault_policyholder": True,
                "accident_urban": True, "vehicle_age_years": 4, "address_change_years": 10, "supplements": 0},
}


def test_generated_claim_format_normalizes_with_history_and_filing_date(dataset, tmp_path):
    source = dataset / "synthetic-dataset/claims.json"
    source.write_text(json.dumps([GENERATED_CLAIM]), encoding="utf-8")

    run = _run(source, tmp_path / "results", dataset)

    case = run / "CLM-GEN-7F3A2C"
    assert _json(case / "decision.json")["route"] == "automatic"
    fields = {item["evidence_id"]: item for item in _json(case / "evidence-store.json")["evidences"]}
    assert fields["ev-form-declared-at"]["attributes"] == {"declared_at": "2026-11-18"}
    assert fields["ev-form-claim-history"]["attributes"]["past_claims"] == 0
    assert fields["ev-form-claim-history"]["attributes"]["fault_policyholder"] is True


def test_generated_out_of_domain_claim_is_invalid_input(dataset, tmp_path):
    source = dataset / "synthetic-dataset/claims.json"
    source.write_text(json.dumps([{**GENERATED_CLAIM, "domain": "home"}]), encoding="utf-8")

    run = _run(source, tmp_path / "results", dataset)

    case = run / "CLM-GEN-7F3A2C"
    assert _json(case / "decision.json")["route"] == "human_review"
    store = _json(case / "evidence-store.json")
    Draft202012Validator(_json(SCHEMA)).validate(store)
    assert store["fraud"]["risk_level"] == "unknown"
    assert json.loads((case / "trace.jsonl").read_text(encoding="utf-8").splitlines()[0])["errors"] == ["invalid_input"]


def test_clause_missing_from_the_contract_cannot_be_cited(dataset, tmp_path):
    contract = dataset / "synthetic-dataset/contracts/auto-policy-synthetic.md"
    wording = contract.read_text(encoding="utf-8")
    contract.write_text(wording[:wording.index("## Clause C-05")], encoding="utf-8")

    run = _run(dataset / "synthetic-dataset", tmp_path / "results", dataset)

    case = run / "CLM-SYN-001"
    decision = _json(case / "decision.json")
    assert decision["route"] == "human_review"
    assert decision["eligible_amount_eur"] is None
    trace = [json.loads(line) for line in (case / "trace.jsonl").read_text(encoding="utf-8").splitlines()]
    assert "citation_invalid" in next(event for event in trace if event["node"] == "citation_check")["errors"]
    assert {"C-01", "ev-pdf-estimate-amount"} <= set(decision["citations"])
    assert "C-05" not in decision["citations"]
    assert "C-05" in decision["explanation"]


def test_one_unreadable_photo_among_good_ones_goes_to_review(dataset, tmp_path):
    (dataset / "sample-claim/damage-rear-view.svg").write_text("not an svg", encoding="utf-8")
    source = dataset / "synthetic-dataset/claims.json"
    first, *_ = _json(source)
    first["attachments"].append("../sample-claim/damage-rear-view.svg")
    source.write_text(json.dumps([first]), encoding="utf-8")

    run = _run(source, tmp_path / "results", dataset)

    decision = _json(run / "CLM-SYN-001/decision.json")
    assert decision["route"] == "human_review"
    assert decision["citations"] == ["C-03", "ev-form-damage-evidence-check", "ev-image-3-damage"]
    assert "ev-image-3-damage could not be read or assessed" in decision["explanation"]
