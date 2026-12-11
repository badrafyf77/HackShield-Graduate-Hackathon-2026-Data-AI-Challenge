import csv
import json
import subprocess
import sys

import dspy
import pytest

from evals import ablation, ablation_report
from evals.golden.run import read_json, write_json
from vericlaim.agents.arbiter import Arbitrate
from vericlaim.agents.fraud import rules_fraud


def test_each_variant_changes_only_the_target_service():
    assert {
        name: set(ablation.variant_services(name)) for name in ablation.VARIANTS
    } == {
        "baseline": set(),
        "no_image_agent": {"analyze_images"},
        "no_consistency_auditor": {"assess_consistency"},
        "no_gbm_prior": {"score_fraud"},
        "rules_only": {"arbitrate_store"},
    }
    assert ablation.variant_services("no_image_agent")["analyze_images"].keywords == {"describe": None}
    assert ablation.variant_services("no_gbm_prior")["score_fraud"] is rules_fraud
    assert ablation.variant_services("rules_only")["arbitrate_store"] is None
    assert ablation.without_findings([]).status == "ambiguous"


def test_paired_bootstrap_and_automatic_denominator():
    # Both variants see both claims. The baseline abstains from all automatic decisions.
    before = [(False, False, False, True, False, None, True, False)] * 2
    after = [(True, True, True, True, True, True, False, False)] * 2
    metrics = ablation_report.paired_metrics(before, after, resamples=40, seed=18)

    assert metrics["decision_and_route_accuracy"]["delta"] == 1
    assert metrics["decision_and_route_accuracy"]["ci95"] == [1, 1]
    assert metrics["human_review_rate"]["ci95"] == [-1, -1]
    assert metrics["automatic_precision"]["baseline"]["denominator"] == 0
    assert metrics["automatic_precision"]["variant"]["ci95"] == [1, 1]
    assert metrics["automatic_precision"]["delta"] is None
    assert metrics["automatic_precision"]["ci95"] is None


@pytest.fixture
def small_development(tmp_path, monkeypatch):
    source = tmp_path / "development"
    subprocess.run([sys.executable, str(ablation.ROOT / "evals/generator/generate.py"), "dev",
                    "--output", str(source)], check=True, capture_output=True)
    split = source / "dev"
    claims, policies, labels = ablation.members(split)
    selected = {next(row["claim_id"] for row in labels if row["scenario_id"] == scenario)
                for scenario in ("S01", "S06")}
    selected.add(next(row["claim_id"] for row in labels if row.get("contradictions")))
    write_json(split / "claims.json", [row for row in claims if row["claim_id"] in selected])
    write_json(split / "labels.json", [row for row in labels if row["claim_id"] in selected])
    monkeypatch.setattr(ablation, "SPLITS", source)
    return selected


def test_api_capture_replays_the_same_labels_and_reconciles_csv(tmp_path, small_development):
    assert ablation.main(["run", "--split", "dev", "--jobs", "2", "--output", str(tmp_path / "results")]) == 0
    directory, = (tmp_path / "results").glob("run-*")
    first = (directory / "ablation.json").read_bytes()
    report = json.loads(first)
    assert set(report["capture"]["claim_ids"]) == small_development
    for arm in ablation.VARIANTS:
        assert set(ablation_report.read_trace(directory, arm)) == small_development
    assert report["activation"]["baseline"]["claims_with_model_vision"] > 0
    assert report["activation"]["baseline"]["claims_with_consistency_findings"] > 0
    assert report["activation"]["baseline"]["claims_with_arbiter"] > 0
    assert report["activation"]["no_image_agent"]["claims_with_model_vision"] == 0
    assert report["activation"]["no_consistency_auditor"]["claims_with_consistency_findings"] == 0
    assert report["activation"]["rules_only"]["claims_with_arbiter"] == 0
    with (directory / "ablation-pairs.csv").open(encoding="utf-8", newline="") as handle:
        pairs = list(csv.DictReader(handle))
    assert len(pairs) == 4 * len(small_development)
    for name, result in report["comparisons"].items():
        matching = [row for row in pairs if row["variant"] == name]
        assert {row["claim_id"] for row in matching} == small_development
        assert result["decision_changes"] == sum(row["decision_changed"] == "True" for row in matching)
        assert result["route_changes"] == sum(row["route_changed"] == "True" for row in matching)
    assert ablation.main(["report", str(directory)]) == 0
    assert (directory / "ablation.json").read_bytes() == first

    filename = directory / "rules_only/traces.jsonl"
    lines = filename.read_text(encoding="utf-8").splitlines(keepends=True)
    filename.write_text("".join(lines[1:]), encoding="utf-8")
    with pytest.raises(ValueError, match="does not match the captured development cohort"):
        ablation_report.write_report(directory)


def test_gepa_pair_scores_matched_evidence_without_removing_the_arbiter(tmp_path, small_development):
    candidate = tmp_path / "candidate.json"
    dspy.Predict(Arbitrate.with_instructions("Follow the policy and quote the cited evidence.")).save(candidate)
    directory = ablation.capture("dev", tmp_path / "results", live=False, jobs=2,
                                 arbiter_candidate=candidate, pair_only=True)
    report = ablation_report.write_report(directory)
    assert list(report["capture"]["variants"]) == ["baseline", ablation.GEPA_ARM]
    assert set(report["capture"]["claim_ids"]) == small_development
    comparison = report["comparisons"][ablation.GEPA_ARM]
    assert comparison["isolation_check"]["evidence_store_changes"] == []
    assert comparison["metrics"]["decision_and_route_accuracy"]["delta"] == 0
    assert report["activation"][ablation.GEPA_ARM]["claims_with_arbiter"] > 0
