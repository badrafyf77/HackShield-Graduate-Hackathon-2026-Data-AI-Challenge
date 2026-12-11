import csv
import json

from PIL import Image

from evals.context_swap import evaluate_case
from evals.evaluators import retrieval
from evals.evidence_checks import STAGES, transition, write_checks
from evals.traces import export
from vericlaim.agents.arbiter import BlindArbiter, Ground, Judgment
from vericlaim.schemas import Evidence, EvidenceStore


def test_retrieval_uses_best_facet_rank_and_excludes_empty_labels():
    claim = {
        "label": {"required_citations": ["C-01", "C-04", "C-04"]},
        "trace": [{"node": "contract", "retrieved": [
            {"clause_id": "C-01", "rank": 3},
            {"clause_id": "C-02", "rank": 1},
            {"clause_id": "C-01", "rank": 2},
        ]}],
    }
    first = retrieval.evaluate(claim)
    second = retrieval.evaluate(claim, k=2)
    missing = retrieval.evaluate({"label": claim["label"], "trace": []})
    unlabelled = retrieval.evaluate({"trace": []})
    assert (first["hit_at_k"], first["recall_at_k"], first["reciprocal_rank"]) == (False, 0, 0.5)
    assert (second["hit_at_k"], second["recall_at_k"], second["missing_at_k"]) == (True, 0.5, ["C-04"])
    assert unlabelled["recall_at_k"] is None
    report = retrieval.summarize([second, missing, unlabelled], k=2)
    assert report == {
        "k_per_facet": 2, "claims": 3, "eligible_claims": 2, "eligible_without_contract_stage": 1,
        "hit_rate_at_k": 0.5, "recall_at_k": 0.25, "mrr": 0.25,
    }


def test_transition_skips_unavailable_stages_and_resolves_parallel_failures():
    stages = {stage: [] for stage in STAGES}
    stages.update(intake=[False])
    assert transition(stages) == {"status": "failed", "last_passed_stage": "start", "first_failed_stage": "intake"}
    stages.update(intake=[True], classify=[None], document=[True, False], image=[False], router=[True])
    assert transition(stages) == {"status": "failed", "last_passed_stage": "intake", "first_failed_stage": "document"}
    stages.update(document=[True], image=[None])
    assert transition(stages)["status"] == "passed_scored_checks"
    assert transition({stage: [None] for stage in STAGES})["status"] == "unscorable"


def test_official_export_and_heatmap_reconcile(tmp_path):
    split, run = tmp_path / "official", tmp_path / "run-official"
    split.mkdir()
    labels = [
        {"claim_id": "CLM-A", "coverage_decision": "undetermined", "route": "human_review", "required_citations": ["C-03"]},
        {"claim_id": "CLM-B", "coverage_decision": "undetermined", "route": "human_review", "required_citations": ["C-03"]},
    ]
    (split / "expected-results.json").write_text(json.dumps(labels))
    (split / "claims.json").write_text(json.dumps([{"claim_id": label["claim_id"]} for label in labels]))
    for label, clause in zip(labels, ("C-03", "C-02"), strict=True):
        case = run / label["claim_id"]
        case.mkdir(parents=True)
        (case / "decision.json").write_text(json.dumps({
            "claim_id": label["claim_id"], "decision": "undetermined", "route": "human_review",
        }))
        (case / "evidence-store.json").write_text(json.dumps({"fraud": {"risk_level": "unknown"}}))
        (case / "trace.jsonl").write_text(json.dumps({
            "node": "contract", "duration_ms": 1, "retrieved": [{"clause_id": clause, "rank": 1}],
        }))
    assert all(row["correct"] for row in export(run, split))
    report = write_checks(run / "traces.jsonl", run)
    assert report["retrieval"]["recall_at_k"] == 0.5
    counts = report["transitions"]
    assert counts["claims"] == counts["failed"] + counts["passed_scored_checks"] + counts["unscorable"] == 2
    assert counts["matrix"]["start"]["contract"] == counts["failed"] == 1
    assert counts["passed_scored_checks"] == 1
    with (run / "first_failure.csv").open() as stream:
        assert [row["first_failed_stage"] for row in csv.DictReader(stream)] == ["", "contract"]
    with Image.open(run / "heatmap.png") as image:
        assert image.format == "PNG"
        image.verify()


def test_context_swap_keeps_claim_facts_and_replaces_an_equal_number_of_clauses():
    clauses = [
        Evidence(evidence_id=f"ev-contract-{number:02}", source_type="contract", confidence=1,
                 claim=f"Clause wording {number}.", attributes={"clause_id": f"C-{number:02}"})
        for number in range(1, 6)
    ]
    fact = Evidence(evidence_id="ev-form-incident-type", source_type="form", confidence=1, claim="Collision.")
    store = EvidenceStore.model_validate({
        "claim_id": "CLM-A", "domain": "auto", "evidences": [fact, *clauses],
        "fraud": {"score": 0, "signals": []}, "consistency": {"status": "consistent", "issues": []},
    })
    observed = []

    def predict(payload, feedback):
        items = EvidenceStore.model_validate_json(payload).evidences
        assert items[0] == fact
        observed.append([item.attributes["clause_id"] for item in items[1:]])
        decision = "covered" if observed[-1] == ["C-01", "C-05"] else "undetermined"
        return Judgment(decision=decision, confidence=0.9, grounds=[
            Ground(citation=item.evidence_id, quote=item.claim, assertion=item.claim) for item in items[1:]
        ])

    result = evaluate_case(BlindArbiter(predict), store, {
        "coverage_decision": "covered", "required_citations": ["C-01", "C-05"],
    })
    assert observed == [["C-01", "C-05"], ["C-03", "C-04"]]
    assert result["outcome"] == "accepted_decision_changed"
    assert result["baseline"]["accepted_clauses"] == ["C-01", "C-05"]
    assert result["swap"]["accepted_decision"] == "undetermined"
