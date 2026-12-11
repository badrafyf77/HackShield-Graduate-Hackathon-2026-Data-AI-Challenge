from pathlib import Path
from subprocess import CompletedProcess

import dspy
import pytest

from evals import gepa_golden
from evals.gepa_experiment import distinct_validation_ids, evaluate, make_metric, split_claims, summarize
from evals.gepa_golden import candidate_instructions
from evals.golden.run import read_json, write_json
from vericlaim.agents.arbiter import Judgment
from vericlaim.agents.document import EstimateExtraction, QuotedValue, extract_demo_estimate
from vericlaim.agents.vision import DamageDescription, DescribeDamage
from vericlaim.schemas import ConsistencyAssessment, EvidenceStore, FraudAssessment


def test_gepa_split_is_seeded_disjoint_and_reserves_twenty_claims():
    labels = [{"claim_id": f"CLM-{case:03}", "scenario_id": f"S{case // 4 + 1:02}"} for case in range(60)]
    first = split_claims(labels)
    assert first == split_claims(list(reversed(labels)))
    assert {phase: len(ids) for phase, ids in first.items()} == {"train": 30, "selection": 10, "validation": 20}
    assert len({key for ids in first.values() for key in ids}) == 60
    assert {int(key.removeprefix("CLM-")) // 4 for key in first["validation"]} == set(range(15))


def test_estimate_metric_prefers_grounded_total_to_plausible_subtotal():
    text = "Zone: capot\nTotal HT: 1000 EUR\nMontant total TTC: 1200 EUR\nDate du devis: 2026-01-15\n"
    case = dspy.Example(case_id="CLM-DEV", text=text,
                        truth={"parts": ["hood"], "amount_eur": 1200, "estimate_date": "2026-01-15"})
    valid = extract_demo_estimate(text)
    bad = EstimateExtraction.model_validate(valid.model_dump())
    bad.amount = QuotedValue(value="1000", quote="Total HT: 1000 EUR")
    correct = evaluate("estimate", case, dspy.Prediction(estimate=valid))
    invalid = evaluate("estimate", case, dspy.Prediction(estimate=bad))

    assert correct["score"] == 1 and correct["exact"]
    assert invalid["score"] < correct["score"]
    assert not invalid["checks"]["amount"] and not invalid["checks"]["grounding"]
    assert "subtotal" in invalid["feedback"] and "1200" in invalid["feedback"]


def test_validation_audit_removes_shared_inputs_across_distinct_claim_ids():
    def row(case, text):
        return dspy.Example(case_id=case, text=text).with_inputs("text")

    assert distinct_validation_ids({
        "train": [row("train", "shared training input")], "selection": [row("select", "selection input")],
        "validation": [row("v1", "shared training input"), row("v2", "selection input"),
                       row("v3", "new input"), row("v4", "new input")],
    }) == {"v3"}


def test_vision_scoring_distinguishes_part_severity_and_source():
    case = dspy.Example(case_id="CLM-DEV", truth={"part": "hood", "severity": "moderate", "source": "vehide_test_photo"})
    damage = DamageDescription(view="front", damage_present=True, parts=["hood"], severity="major",
                               is_photograph=False, confidence=0.95)
    row = evaluate("vision", case, dspy.Prediction(damage=damage))
    assert row["checks"] == {"part": True, "severity": False, "photo_flag": False}
    assert summarize([row])["checks_passed"] == {"part": 1, "severity": 0, "photo_flag": 0}


def test_arbiter_metric_requires_a_valid_citation_for_the_right_decision():
    store = EvidenceStore(claim_id="claim", domain="auto", evidences=[],
                          fraud=FraudAssessment(score=0, risk_level="unknown", signals=[]),
                          consistency=ConsistencyAssessment(status="ambiguous", issues=[]))
    case = dspy.Example(case_id="CLM-DEV", evidence_store=store.model_dump_json(), truth="not_covered")
    metric = make_metric("arbiter")
    answer = metric(case, dspy.Prediction(judgment=Judgment(decision="not_covered", grounds=[], confidence=0.9)))
    assert answer.score == 0
    assert "exclusion requires" in answer.feedback


def test_candidate_must_keep_the_typed_interface_and_contain_only_instructions(tmp_path):
    candidate = tmp_path / "candidate.json"
    instructions = "Describe the visible damage using the typed fields."
    dspy.Predict(DescribeDamage.with_instructions(instructions)).save(candidate)
    assert candidate_instructions(candidate, "vision") == instructions

    state = read_json(candidate)
    state["demos"] = [{"truth": "embedded example"}]
    write_json(candidate, state)
    with pytest.raises(ValueError, match="instruction-only"):
        candidate_instructions(candidate, "vision")

    state["demos"] = []
    state["signature"]["fields"].pop()
    write_json(candidate, state)
    with pytest.raises(ValueError, match="typed prediction interface"):
        candidate_instructions(candidate, "vision")


def test_golden_verification_accepts_relative_experiment_paths(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    experiment = Path("experiment")
    experiment.mkdir()
    dspy.Predict(DescribeDamage).save(experiment / "vision-candidate.json")
    monkeypatch.setattr(gepa_golden, "build_fingerprints", lambda: None)
    monkeypatch.setattr(gepa_golden, "find_leaks", lambda *_: [])
    monkeypatch.setattr(gepa_golden, "load_cases", lambda: [{"id": "CG-1"}, {"id": "CG-2"}])

    def fake_worker(command, *, check):
        output = Path(command[6]) / "run-test"
        output.mkdir(parents=True)
        write_json(output / "golden.json", {"cases": [{"id": case, "status": "passed"} for case in command[7:]]})
        return CompletedProcess(command, 0)

    monkeypatch.setattr(gepa_golden.subprocess, "run", fake_worker)
    result = gepa_golden.verify("vision", experiment, jobs=2)
    assert result["status"] == "golden_passed" and result["first_attempt_passes"] == 2
    assert (experiment / result["artifacts"]).is_dir()
