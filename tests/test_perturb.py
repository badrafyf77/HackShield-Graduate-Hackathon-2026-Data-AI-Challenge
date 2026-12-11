import csv
import json
from pathlib import Path

import pytest

from evals import perturb


def read_cases(run: Path):
    return json.loads((run / "perturbation.json").read_text(encoding="utf-8"))


def test_matrix_runs_api_and_reconciles_report_and_artifacts(tmp_path):
    assert perturb.main(["--output", str(tmp_path), "--jobs", "2"]) == 0
    run, = tmp_path.glob("run-*")
    report = read_cases(run)
    summary, rows = report["summary"], report["cases"]
    assert summary["controls"] == {"passed": 4, "total": 4, "excluded": []}
    assert summary["independent"] == {"passed": 40, "total": 40, "pass_rate": 1.0}
    independent = [row for row in rows if row["series"] == "independent"]
    assert summary["by_change"] == {
        change: {"passed": 4, "total": 4} for change in perturb.CHANGES
    }
    assert len(independent) == 40 and all(row["passed"] for row in independent)
    assert summary["unique_runs"] == len({row["artifacts"] for row in rows}) == 52
    assert summary["crashes"] == summary["wrong_automatic_decisions"] == 0
    assert summary["ladder"]["median_changes_tolerated"] == 2
    assert summary["ladder"]["median_first_loss_step"] == 3
    assert summary["ladder"]["right_censored"] == 0
    for row in rows:
        decision_file, = (run / row["artifacts"]).glob("run-*/*/decision.json")
        decision = json.loads(decision_file.read_text(encoding="utf-8"))
        assert row["observed"]["outcome"] == [decision["decision"], decision["route"],
                                              decision["eligible_amount_eur"]]
        assert decision["explanation"]
        if row["change"] in perturb.MODEL_FAILURES:
            assert row["backend_fixture"] == perturb.MODEL_FAILURES[row["change"]]
            trace = decision_file.with_name("trace.jsonl").read_text(encoding="utf-8").splitlines()
            document = next(event for event in map(json.loads, trace) if event["node"] == "document")
            assert document["errors"] == ["extraction_failed"]
            assert type(perturb.FAKES[row["backend_fixture"]]()).__name__ in document["exceptions"][0]["traceback"]
    with (run / "perturbation.csv").open(encoding="utf-8", newline="") as handle:
        csv_rows = list(csv.DictReader(handle))
    assert [(row["claim_id"], row["series"], row["change"]) for row in csv_rows] == [
        (row["claim_id"], row["series"], row["change"]) for row in rows
    ]
    assert [json.loads(row["observed"]) for row in csv_rows] == [row["observed"] for row in rows]


@pytest.mark.parametrize(("change", "changed_file", "field"), [
    ("language_swap", "estimate.pdf", None),
    ("noisy_text", "estimate.pdf", None),
    ("inflated_amount", "claim.json", "estimated_amount_eur"),
    ("shift_date", "estimate.pdf", None),
    ("missing_file", "estimate.pdf", None),
    ("unreadable_image", "image-1.svg", None),
    ("corrupt_pdf", "estimate.pdf", None),
    ("model_timeout", None, None),
    ("malformed_model_output", None, None),
    ("out_of_domain", "claim.json", "domain"),
])
def test_independent_change_touches_only_its_intended_input(tmp_path, change, changed_file, field):
    control = tmp_path / "control"
    control.mkdir()
    text = "Parts: front bumper\nSubtotal: EUR 800.00\nAmount due: EUR 1000.00\nEstimate date: April 4, 2026\n"
    source = control / "claim.json"
    claim = {"estimated_amount_eur": 1000, "domain": "auto", "incident": {"date": "2026-04-03"},
             "attachments": ["estimate.pdf", "image-1.svg"]}
    perturb.write_json(source, claim)
    perturb.write_pdf(control / "estimate.pdf", text)
    (control / "image-1.svg").write_text("<svg/>", encoding="utf-8")
    (control / "policies.json").write_text("[]", encoding="utf-8")
    label = {"estimate": {"parts": ["front_bumper"], "amount_eur": 1000, "estimate_date": "2026-04-04"}}

    changed, new_text = perturb.stage_change(tmp_path / "changed", source, text, label, change)

    before = {path.name: path.read_bytes() for path in control.iterdir()}
    after = {path.name: path.read_bytes() for path in changed.parent.iterdir()}
    assert {name for name in before.keys() | after.keys() if before.get(name) != after.get(name)} == (
        {changed_file} if changed_file else set()
    )
    if field:
        actual = perturb.read_json(changed)
        assert {key for key in claim if actual[key] != claim[key]} == {field}
    if change == "shift_date":
        assert new_text.splitlines()[:-1] == text.splitlines()[:-1]
        assert new_text.splitlines()[-1] == "Estimate date: April 2, 2026"


def test_failed_control_is_excluded_and_crash_is_reported(tmp_path, monkeypatch):
    def crash(*args, **kwargs):
        raise RuntimeError("planted crash")

    monkeypatch.setattr(perturb, "invoke_api", crash)
    assert perturb.main(["--output", str(tmp_path)]) == 1
    run, = tmp_path.glob("run-*")
    report = read_cases(run)
    assert report["summary"]["crashes"] == 4
    assert report["summary"]["independent"]["pass_rate"] is None
    assert len(report["summary"]["controls"]["excluded"]) == 4
    assert len(report["cases"]) == 4
    assert all(row["series"] == "control" and row["crash"] == "RuntimeError" for row in report["cases"])


def test_wrong_automatic_decision_is_flagged():
    expected = perturb.expectation({}, "model_timeout")
    observation = {"decision": {"decision": "covered", "route": "automatic", "eligible_amount_eur": 900,
                                "explanation": "Approved.", "citations": []},
                   "trace": {}, "findings": [], "evidence": {}}
    _, failures, wrong_automatic = perturb.assess(expected, observation)
    assert "unexpected_decision_route_or_payment" in failures
    assert wrong_automatic


def test_brittleness_keeps_right_censored_claims_in_the_median():
    baseline = {"outcome": ["covered", "automatic", 900]}
    changed = {"outcome": perturb.FRAUD}
    groups = []
    for index, trajectories in enumerate([[baseline, changed, changed], [baseline, baseline, baseline]]):
        control = {"claim_id": str(index), "series": "control", "passed": True, "crash": None,
                   "wrong_automatic": False, "observed": baseline}
        groups.append([control, *[{**control, "series": "ladder", "step": step, "observed": outcome}
                                  for step, outcome in enumerate(trajectories, start=1)]])

    ladder = perturb.summarize(groups)["ladder"]

    assert [(case["first_loss_step"], case["right_censored"]) for case in ladder["claims"]] == [(2, False), (None, True)]
    assert ladder["median_first_loss_step"] is None
    assert ladder["median_changes_tolerated"] is None
