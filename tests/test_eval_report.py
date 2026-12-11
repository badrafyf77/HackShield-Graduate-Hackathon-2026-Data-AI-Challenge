import csv
import json
import os

from PIL import Image
from pytest import approx

from evals.bootstrap import add_intervals
from evals.report import _latest_export, _ship_check, write_report
from evals.scorecard import accuracy


def test_bootstrap_is_reproducible_with_empty_denominators():
    def measure(values):
        return {"accuracy": accuracy(values), "absent": accuracy([None for _ in values])}

    cases = [True, False, None]
    left, right = measure(cases), measure(cases)
    add_intervals(left, cases, measure)
    add_intervals(right, cases, measure)
    assert left == right
    assert left["accuracy"]["ci95"] == [0, 1]
    assert 0 < left["accuracy"]["valid_resamples"] < 1000
    assert left["absent"]["ci95"] is None
    assert left["absent"]["valid_resamples"] == 0


def test_precision_gate_is_conservative_for_a_small_perfect_sample():
    result = _ship_check({"numerator": 28, "denominator": 28, "ci95": [1, 1]})
    assert result["bootstrap_lower"] == 1
    assert result["lower_bound_used"] == approx(0.879357, abs=1e-6)
    assert result["passes"] is False
    assert _ship_check({"numerator": 0, "denominator": 0, "ci95": None})["passes"] is None
    assert _ship_check({"numerator": 100, "denominator": 100, "ci95": [1, 1]})["passes"] is True


def test_newest_completed_export_ignores_report_writes_and_incomplete_run(tmp_path):
    old, new, incomplete = [tmp_path / name for name in ("run-old", "run-new", "run-incomplete")]
    for run in (old, new, incomplete):
        run.mkdir()
    for run, time in ((old, 100), (new, 200)):
        export = run / "traces.jsonl"
        export.touch()
        os.utime(export, (time, time))
    (old / "metrics.json").touch()
    assert _latest_export(tmp_path) == new


def test_report_preserves_unknown_prices_and_writes_verified_outputs(tmp_path):
    records = []
    examples = [("CLM-A", 0.01, 10, "low", 0.0, "S12"), ("CLM-B", None, 100, "high", 0.8, "S10")]
    for claim_id, cost, duration, risk, fraud_score, scenario in examples:
        records.append({
            "claim_id": claim_id, "run": "run-fixture", "scenario_id": scenario,
            "label": {"route": "automatic", "decision": "covered", "fraud_risk": risk, "scenario_id": scenario},
            "decision_json": {"route": "automatic", "decision": "covered"},
            "evidence_store": {
                "claim_id": claim_id, "domain": "auto", "evidences": [],
                "fraud": {"score": fraud_score, "risk_level": risk, "signals": []},
                "consistency": {"status": "consistent", "issues": []},
            },
            "trace": [
                {"node": "document", "duration_ms": duration, "cost_usd": cost, "llm_calls": [
                    {"usage": [{"prompt_tokens": duration, "completion_tokens": 5}],
                     "served_model": "deepseek-ai/test-fixture"},
                ]},
                {"node": "router", "duration_ms": 2, "detail": "automatic"},
            ],
        })
    path = tmp_path / "traces.jsonl"
    path.write_text("".join(json.dumps(record) + "\n" for record in records))
    report = write_report(path, tmp_path)
    assert report == json.loads((tmp_path / "metrics.json").read_text())
    assert report["stages"]["router"]["automatic_route_precision"]["ci95"] == [1, 1]
    assert report["traceability"]["schema_error_rate"]["denominator"] == 2
    assert report["fraud_at_threshold"]["precision"]["value"] == 1
    assert report["fraud_at_threshold"]["confusion_matrix"] == {"tp": 1, "fp": 0, "tn": 1, "fn": 0}
    assert report["fraud_at_threshold"]["s12_flag_rate"]["value"] == 0
    assert report["operations"]["claims"]["unknown_cost"] == 1
    assert report["operations"]["claims"]["cost_usd"] == {"n": 1, "mean": 0.01, "p95": 0.01}
    assert report["operations"]["stages"]["document"]["latency_ms"]["p95"] == approx(95.5)
    assert report["operations"]["top_token_claims"][0]["claim_id"] == "CLM-B"
    assert report["operations"]["top_priced_claims"][0]["model_stages"][0]["stage"] == "document"
    with (tmp_path / "operations.csv").open() as source:
        assert [row["cost_usd"] for row in csv.DictReader(source)] == ["0.01", ""]
    for name in ("heatmap.png", "fraud_scores.png"):
        with Image.open(tmp_path / name) as image:
            image.verify()
