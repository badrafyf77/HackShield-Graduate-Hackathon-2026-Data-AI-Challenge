import csv
import json
from copy import deepcopy

import pytest

from evals.evaluators.vision_part import evaluate as evaluate_part
from evals.evaluators.vision_severity import evaluate as evaluate_severity
from evals.scorecard import score, summary, write_scorecard


def evidence(evidence_id, source_type, attributes, source_ref=None, claim="Evidence text."):
    item = {"evidence_id": evidence_id, "source_type": source_type, "attributes": attributes,
            "claim": claim, "confidence": 1}
    if source_ref:
        item["source_ref"] = source_ref
    return item


def arbiter_call(decision, citation="C-02"):
    return {"program": "Arbitrate", "outputs": {"judgment": {
        "decision": decision, "confidence": 0.9,
        "grounds": [{"citation": citation, "quote": "Evidence text.", "assertion": "Evidence text."}],
    }}}


@pytest.fixture
def exclusion():
    return {
        "run": "run-dev", "claim_id": "CLM-A",
        "claim": {"domain": "auto", "incident": {"type": "mechanical_failure"},
                  "attachments": ["photo.jpg", "drawing.svg", "estimate.txt"]},
        "label": {
            "decision": "not_covered", "route": "automatic", "fraud_risk": "low",
            "contradictions": ["type_parts", "amount_mismatch"],
            "estimate": {"amount_eur": 100, "estimate_date": "2026-01-02", "parts": ["rear_bumper", "engine"]},
            "image_observations": [
                {"source": "vehide_test_photo", "part": "rear_bumper", "severity": "minor"},
                {"source": "synthetic_svg", "part": "hood", "severity": "moderate"},
            ],
        },
        "evidence_store": {
            "claim_id": "CLM-A", "domain": "auto", "fraud": {"risk_level": "low", "score": 0, "signals": []},
            "consistency": {"status": "consistent", "issues": [], "findings": [
                {"code": code, "message": "Finding.", "severity": "info", "evidence_ids": []}
                for code in ("TYPE-PARTS", "PARTS-MISMATCH")
            ]},
            "evidences": [
                evidence("ev-form-incident-date", "form", {"incident_date": "2026-01-01"}),
                evidence("ev-form-incident-type", "form", {"incident_type": "mechanical_failure"}),
                evidence("ev-contract-c02", "contract", {"clause_id": "C-02"}),
                evidence("ev-pdf-estimate-amount", "pdf", {"amount_eur": 100}),
                evidence("ev-pdf-damaged-parts", "pdf", {"parts": ["pare-chocs arrière", "moteur"]}),
                evidence("ev-image-1-damage", "image", {
                    "analysis": "vision", "parts": ["front_bumper"], "severity": "minor",
                    "vision_severity": "major", "detector_severity": "minor",
                }, "photo.jpg"),
                evidence("ev-image-2-damage", "image", {"analysis": "attachment_only"}, "drawing.svg"),
            ],
        },
        "decision_json": {"decision": "undetermined", "route": "human_review"},
        "trace": [
            *({"node": node} for node in ("intake", "classify", "document", "image", "consistency", "fraud")),
            {"node": "arbitrate", "attempts": 2,
             "llm_calls": [arbiter_call("covered"), arbiter_call("undetermined")]},
            {"node": "router", "detail": "human_review"},
        ],
    }


def test_disagreement_uses_pre_router_rules_and_counts_retry_recovery(exclusion):
    row = score(exclusion)
    arbiter = row["arbiter"]
    assert arbiter["rules_decision"] == "not_covered"
    assert arbiter["parsed_attempts"] == arbiter["wrong_attempts"] == 2
    assert arbiter["invalid_attempts"] == 1
    assert arbiter["outcome"] == "recovered"
    assert row["checks"]["arbiter_matches_rules"] is False
    assert row["checks"]["arbiter_matches_label"] is False


def test_first_pass_exhausted_and_skipped_arbiter(exclusion):
    event = exclusion["trace"][-2]
    event.update(attempts=1, llm_calls=[arbiter_call("not_covered")])
    row = score(exclusion)
    assert row["arbiter"]["outcome"] == "first_pass"
    assert row["arbiter"]["disagreed_with_rules"] is False
    assert row["checks"]["arbiter_matches_rules"] is True

    event.update(attempts=3, llm_calls=[
        arbiter_call("not_covered", "C-99"), arbiter_call("covered"), {"program": "Arbitrate", "outputs": None},
    ])
    row = score(exclusion)
    assert row["arbiter"]["outcome"] == "exhausted"
    assert row["arbiter"]["invalid_attempts"] == 2
    assert row["arbiter"]["malformed_attempts"] == 1
    assert row["checks"]["arbiter_matches_rules"] is None

    event["llm_calls"].pop()
    assert score(exclusion)["arbiter"]["outcome"] == "unavailable"
    exclusion["trace"][0] = {"node": "intake", "errors": ["invalid_input"], "detail": "Invalid domain: home"}
    assert score(exclusion)["arbiter"]["outcome"] == "skipped"


def test_vision_scores_models_independently_and_reports_coverage(exclusion):
    row = score(exclusion)
    photo, drawing = row["images"]
    assert photo["part_correct"] is False
    assert photo["llm_severity_correct"] is False
    assert photo["yolo_severity_correct"] is True
    assert drawing["part_correct"] is None
    assert drawing["llm_severity_correct"] is None
    assert evaluate_part(None, {"analysis": "vision", "parts": []}) is True
    assert evaluate_part(None, {"analysis": "vision", "parts": ["hood"]}) is False
    assert evaluate_severity("major", {"analysis": "vision", "severity": "major"}) == {"llm": True, "yolo": None}
    assert evaluate_severity("major", {"analysis": "vision", "severity": "major", "detector_severity": "major"}) == {
        "llm": None, "yolo": True,
    }

    metrics = summary([row], "run-dev")["stages"]["image"]
    assert metrics["drawing"]["part_correct"]["coverage"] == {"numerator": 0, "denominator": 1, "value": 0}
    assert metrics["photo"]["yolo_severity_correct"]["accuracy"]["value"] == 1


def test_unlabelled_claim_keeps_reference_free_checks(exclusion):
    exclusion["label"] = None
    row = score(exclusion)
    assert row["checks"]["decision"] is None
    assert row["checks"]["arbiter_matches_label"] is None
    assert row["arbiter"]["outcome"] == "recovered"
    assert row["arbiter"]["disagreed_with_rules"] is True
    assert row["vision_outputs"] == {"count": 1, "parts_in_vocabulary": 1, "severity_in_vocabulary": 1}


def test_scorecard_writes_verified_stage_and_route_counts(tmp_path, exclusion):
    automatic = deepcopy(exclusion)
    automatic["claim_id"] = "CLM-B"
    automatic["decision_json"] = {"decision": "not_covered", "route": "automatic"}
    automatic["trace"][-1]["detail"] = "automatic"
    mismatch = deepcopy(automatic)
    mismatch["claim_id"] = "CLM-C"
    mismatch["decision_json"]["decision"] = "covered"
    mismatch["label"]["estimate"]["parts"] = ["rear_bumper", "gearbox"]
    path = tmp_path / "traces.jsonl"
    path.write_text("".join(json.dumps(record) + "\n" for record in [exclusion, automatic, mismatch]))
    out = tmp_path / "report"
    metrics = write_scorecard(path, out)
    assert json.loads((out / "metrics.json").read_text()) == metrics

    stages = metrics["stages"]
    assert stages["document"]["estimate_amount_eur"]["numerator"] == 3
    assert stages["document"]["estimate_date"]["denominator"] == 3
    assert stages["document"]["estimate_date"]["numerator"] == 0
    assert stages["document"]["estimate_parts"]["numerator"] == 2
    assert stages["consistency"]["labelled_findings"]["C04-AMOUNT"]["recall"]["value"] == 0
    assert stages["consistency"]["labelled_findings"]["TYPE-PARTS"]["precision"]["value"] == 1
    assert stages["consistency"]["findings_without_reference"] == {"PARTS-MISMATCH": 3}
    assert stages["router"]["by_route"]["automatic"]["precision"]["value"] == 1
    assert stages["router"]["automatic_route_precision"] == {"numerator": 1, "denominator": 2, "value": 0.5}
    assert stages["end_to_end"]["decision_and_route"]["numerator"] == 1
    with (out / "per_claim.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert [item["claim_id"] for item in rows] == ["CLM-A", "CLM-B", "CLM-C"]
    assert [item["decision_and_route"] for item in rows] == ["False", "True", "False"]
