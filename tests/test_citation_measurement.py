import json
from collections import Counter
from pathlib import Path

import pytest

from evals.judges.calibration import Verdict
from evals.judges.holdout import validate_once
from evals.judges.measurement import measure

ROOT = Path(__file__).resolve().parents[1]


def test_labelled_benchmark_has_only_reviewed_pairs_and_both_classes():
    root = ROOT / "evals" / "judges"
    pairs = [json.loads(line) for line in (root / "pairs.jsonl").read_text().splitlines()]
    labels = [json.loads(line) for line in (root / "labels.jsonl").read_text().splitlines()]
    manifest = json.loads((root / "splits.json").read_text())
    by_id = {row["pair_id"]: row for row in labels}
    assert len(pairs) == len(by_id) == 120
    assert set(by_id) == {pair["pair_id"] for pair in pairs}
    counts = Counter(row["verdict"] for row in by_id.values())
    assert set(counts) == {"pass", "fail"} and min(counts.values()) >= 30
    assert all(row["reviewer_type"] in {"assistant_rubric_review", "review_ui"} for row in by_id.values())
    for members in manifest["splits"].values():
        assert {by_id[item]["verdict"] for item in members} == {"pass", "fail"}


def test_holdout_uses_only_manifest_test_once_and_checks_stability(tmp_path):
    pairs = [{"pair_id": str(i), "claim_id": f"claim-{i}"} for i in range(14)]
    manifest = {"splits": {"train": ["0", "1"], "dev": ["2", "3"], "test": [str(i) for i in range(4, 14)]}}
    labels = [{"pair_id": str(i), "verdict": "pass" if i % 2 else "fail"} for i in range(14)]
    dev_report = {"model": "fixture", "prompt_version": "v1", "split": "dev", "passes_target": True, "independent": True}
    out = tmp_path / "judge-test.json"
    calls = Counter()

    def judge(pair):
        calls[pair["pair_id"]] += 1
        return Verdict(reasoning="Fixture answer.", answer=pair["expected"])

    metadata = {"model": "fixture", "version": "v1", "judge_family": "other", "pipeline_family": "DeepSeek"}
    report = validate_once(judge, pairs, manifest, labels, dev_report, out, **metadata)
    assert report["tpr"]["value"] == report["tnr"]["value"] == 1
    assert set(calls) == set(manifest["splits"]["test"]) and set(calls.values()) == {5}
    assert all(not record["flipped"] for record in report["stability"]["repeats"])
    assert json.loads(out.read_text()) == report
    with pytest.raises(FileExistsError):
        validate_once(judge, pairs, manifest, labels, dev_report, out, **metadata)
    with pytest.raises(ValueError, match="distinct"):
        validate_once(judge, pairs, manifest, labels, dev_report, tmp_path / "other.json",
                      **(metadata | {"judge_family": "deepseek"}))
    assert sum(calls.values()) == 50


def _artifacts():
    rows = [{"claim_id": f"p-{i}", "expected": "pass", "answer": "pass" if i < 8 else "fail"} for i in range(10)]
    rows += [{"claim_id": f"n-{i}", "expected": "fail", "answer": "fail" if i < 9 else "pass"} for i in range(10)]
    metadata = {"model": "fixture", "prompt_version": "v1"}
    validation = {**metadata, "status": "complete", "split": "test", "independent": True,
                  "judge_family": "other", "pipeline_family": "DeepSeek", "results": rows}
    predictions = {**metadata, "split": "dev", "results": [
        {"claim_id": f"dev-{i}", "answer": "pass" if i < 9 else "fail"} for i in range(20)
    ]}
    return validation, predictions


def test_correction_reports_raw_and_corrected_rates_with_reproducible_intervals():
    validation, predictions = _artifacts()
    report = measure(validation, predictions)
    assert report == measure(validation, predictions)
    assert report["raw_pass_rate"] == 0.45
    assert report["sensitivity"] == 0.8 and report["specificity"] == 0.9
    assert report["corrected_support_rate"] == pytest.approx(0.5)
    assert report["ci95"][0] < 0.5 < report["ci95"][1]
    assert 0 < report["valid_resamples"] <= 1_000


def test_correction_guards_against_diagnostic_unknown_and_mismatched_prompts():
    validation, predictions = _artifacts()
    with pytest.raises(ValueError, match="independent"):
        measure(validation | {"independent": False}, predictions)
    with pytest.raises(ValueError, match="independent"):
        measure(validation, predictions | {"prompt_version": "different"})
    predictions["results"][0]["answer"] = None
    with pytest.raises(ValueError, match="each eligible claim"):
        measure(validation, predictions)
