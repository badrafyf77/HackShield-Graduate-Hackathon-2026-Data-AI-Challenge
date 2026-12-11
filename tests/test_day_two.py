import json
import shutil
from pathlib import Path

import pytest
from dspy.utils import DummyLM
from jsonschema import Draft202012Validator

from vericlaim import cli
from vericlaim import graph as pipeline
from vericlaim.agents.arbiter import BlindArbiter, Ground, Judgment, citation_problems
from vericlaim.agents.document import extract_demo_estimate
from vericlaim.agents.letter import dspy_letter_writer
from vericlaim.graph import PipelineState, build_graph
from vericlaim.intake import load_submissions
from vericlaim.retrieval import ClauseIndex, read_clauses
from vericlaim.schemas import ErrorState, EvidenceStore, FraudAssessment, FraudContribution

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
BATCH = DATA / "synthetic-dataset"
CONTRACT = BATCH / "contracts/auto-policy-synthetic.md"
SCHEMA = ROOT / "contracts/evidence-store.schema.json"


def contract_index(**options):
    return ClauseIndex(read_clauses(CONTRACT, DATA), **options)


def run_claim(*, position=0, **services):
    submission = load_submissions(BATCH, DATA)[position]
    schema = Draft202012Validator(json.loads(SCHEMA.read_text(encoding="utf-8")))
    graph = build_graph(extract_demo_estimate, contract_index(), schema, **services)
    return PipelineState.model_validate(graph.invoke({"submission": submission}))


def _ground(store, clause):
    evidence = next(item for item in store.evidences if item.attributes.get("clause_id") == clause)
    return Ground(citation=clause, quote=evidence.claim, assertion=evidence.claim)


def test_retrieves_policy_clauses_with_section_sources():
    index = contract_index()
    first, = index.retrieve("mechanical engine failure without an insured collision", [], limit=1)
    assert first.attributes["clause_id"] == "C-02"
    assert first.source_ref.endswith("#C-02")
    assert index.retrieve("collision", ["C-05"], limit=1)[0].attributes["clause_id"] == "C-05"


def test_hybrid_retrieval_passes_ranked_candidates_to_reranker():
    def embed(texts):
        return [[float("mechanical" in text.casefold()), 0.0] for text in texts]

    def rerank(query, clauses):
        assert query == "mechanical failure"
        return [float("deductible" in clause.casefold()) for clause in clauses]

    results = contract_index(embed=embed, rerank=rerank).retrieve("mechanical failure", [], limit=3)

    assert results[0].attributes["clause_id"] == "C-05"


def test_citation_checks_existence_support_and_completeness():
    store = run_claim().store
    supported = _ground(store, "C-01")
    bad = Judgment(decision="covered", confidence=0.9, grounds=[
        Ground(citation="ev-fake", quote="Unknown", assertion="Unknown"),
        Ground(citation="C-05", quote="Made-up quote", assertion="Made-up quote"),
        supported.model_copy(update={"assertion": "This policy covers anything."}),
    ])

    errors = citation_problems(bad, store)

    assert any("Unknown citation" in error for error in errors)
    assert any("Quote does not appear" in error for error in errors)
    assert any("does not support" in error for error in errors)
    assert any("requires both" in error for error in errors)


def test_citation_rejects_joined_ids_and_ignores_backticks_and_spacing():
    store = run_claim().store
    c01, c05 = _ground(store, "C-01"), _ground(store, "C-05")
    joined = c01.model_copy(update={"citation": "C-01; ev-form-incident-date"})
    reformatted = c05.model_copy(update={"quote": "  " + c05.quote.replace("deductible", "`deductible`", 1) + " ",
                                         "assertion": c05.assertion.replace(" ", "\n", 1)})

    errors = citation_problems(Judgment(decision="covered", confidence=0.9, grounds=[joined, c05]), store)
    assert any("Unknown citation 'C-01; ev-form-incident-date'" in e and "one ground per ID" in e for e in errors)
    assert citation_problems(Judgment(decision="covered", confidence=0.9, grounds=[c01, reformatted]), store) == []


def test_blind_arbiter_retries_and_only_passes_the_store():
    calls = []

    def predict(serialized, feedback):
        calls.append((serialized, feedback))
        store = EvidenceStore.model_validate_json(serialized)
        assert store.claim_id == "claim"
        assert all(item.source_ref is None for item in store.evidences)
        grounds = [_ground(store, "C-01"), _ground(store, "C-05")] if feedback else []
        return Judgment(decision="covered", confidence=0.9, grounds=grounds)

    state = run_claim(arbitrate_store=BlindArbiter(predict))

    assert len(calls) == 2
    assert calls[0][0] == calls[1][0]
    assert "requires both" in calls[1][1]
    assert state.decision.route == "automatic"
    assert state.decision.confidence == 0.9
    assert next(event for event in state.trace if event.node == "arbitrate").attempts == 2


def test_blind_arbiter_replays_after_the_raw_attachments_are_removed(tmp_path):
    dataset = shutil.copytree(DATA, tmp_path / "data", ignore=shutil.ignore_patterns("raw"))
    submission = load_submissions(dataset / "synthetic-dataset", dataset)[0]
    schema = Draft202012Validator(json.loads(SCHEMA.read_text(encoding="utf-8")))
    state = PipelineState.model_validate(build_graph(extract_demo_estimate, contract_index(), schema).invoke({"submission": submission}))

    def predict(serialized, _feedback):
        store = EvidenceStore.model_validate_json(serialized)
        return Judgment(decision="covered", confidence=0.9, grounds=[_ground(store, "C-01"), _ground(store, "C-05")])

    arbiter = BlindArbiter(predict)
    original = arbiter(state.store)
    for attachment in state.claim.attachments:
        attachment.path.unlink()
    replay = arbiter(EvidenceStore.model_validate_json(state.store.model_dump_json()))

    assert replay == original


def test_invalid_arbiter_output_is_bounded_and_routes_to_review():
    arbiter = BlindArbiter(lambda _store, _feedback: Judgment(decision="covered", confidence=1, grounds=[]))

    state = run_claim(arbitrate_store=arbiter)

    assert state.decision.route == "human_review"
    assert state.decision.eligible_amount_eur is None
    assert ErrorState.CITATION_INVALID in state.errors
    event = next(event for event in state.trace if event.node == "arbitrate")
    assert event.attempts == 3
    assert "requires both C-01 and C-05" in event.detail


def test_fraud_model_hook_does_not_override_a_material_exclusion():
    def score(_evidences, _consistency):
        signal = "Policy features contributed to the risk score."
        return FraudAssessment(score=0.9, signals=[signal], risk_level="high", contributions=[
            FraudContribution(signal=signal, weight=0.9, source="model", evidence_ids=["ev-form-policy-period"]),
        ])

    decision = run_claim(score_fraud=score).decision
    assert decision.route == "fraud_review"
    assert {"C-04", "ev-form-policy-period"} <= set(decision.citations)
    assert "risk score reached the review threshold" in decision.explanation
    assert run_claim(position=3, score_fraud=score).decision.decision == "not_covered"


def test_weak_rule_evidence_is_named_and_cited_in_review(monkeypatch):
    form_evidence = pipeline.form_evidence

    def weak_policy(*args):
        output = form_evidence(*args)
        next(item for item in output.evidences if item.evidence_id == "ev-form-policy-period").confidence = 0.5
        return output

    monkeypatch.setattr(pipeline, "form_evidence", weak_policy)
    decision = run_claim().decision

    assert (decision.decision, decision.route, decision.eligible_amount_eur) == ("undetermined", "human_review", None)
    assert {"C-01", "ev-form-policy-period"} <= set(decision.citations)
    assert "ev-form-policy-period" in decision.explanation


def test_review_survives_reopening_database_and_writes_neutral_letter(tmp_path):
    output = tmp_path / "results"
    args = ["--review-db", str(tmp_path / "review.sqlite"), "--output", str(output),
            "--dataset-root", str(DATA), "--schema", str(SCHEMA)]
    assert cli.main([str(BATCH), *args]) == 0
    pending, = output.glob("run-*/CLM-SYN-003/review-pending.json")
    thread = json.loads(pending.read_text(encoding="utf-8"))["thread_id"]
    assert not (pending.parent / "letter.md").exists()

    assert cli.main([*args, "--resume", thread, "--review-decision", "not_covered", "--review-note", "Reviewed."]) == 0

    review, = output.glob("run-*/CLM-SYN-003/review.json")
    assert json.loads(review.read_text(encoding="utf-8"))["decision"] == "not_covered"
    decision = json.loads((review.parent / "decision.json").read_text(encoding="utf-8"))
    assert decision["decision"] == "not_covered"
    assert "fraud" not in (review.parent / "letter.md").read_text(encoding="utf-8").casefold()

    pending, = output.glob("run-*/CLM-SYN-002/review-pending.json")
    thread = json.loads(pending.read_text(encoding="utf-8"))["thread_id"]
    assert cli.main([*args, "--resume", thread, "--review-decision", "undetermined", "--review-note", "Awaiting estimate."]) == 0
    completed, = output.glob("run-*/CLM-SYN-002/review.json")
    evidence = json.loads((completed.parent / "evidence-store.json").read_text(encoding="utf-8"))
    assert evidence["fraud"]["risk_level"] == "unknown"
    assert any(item["attributes"].get("clause_id") == "C-03" for item in evidence["evidences"])


def test_arbiter_is_not_run_on_a_claim_intake_rejected(tmp_path):
    # taxonomy: arbiter-on-rejected-claim. R1 takes no coverage decision, so there is nothing to judge.
    shutil.copytree(BATCH, tmp_path / "synthetic-dataset")
    claims_path = tmp_path / "synthetic-dataset/claims.json"
    claims = json.loads(claims_path.read_text(encoding="utf-8"))
    claims_path.write_text(json.dumps([{**claims[0], "domain": "home"}]), encoding="utf-8")
    submission = load_submissions(tmp_path / "synthetic-dataset", tmp_path)[0]

    def never(store, feedback):
        raise AssertionError("The arbiter was called on an invalid claim.")

    schema = Draft202012Validator(json.loads(SCHEMA.read_text(encoding="utf-8")))
    graph = build_graph(extract_demo_estimate, contract_index(), schema, arbitrate_store=BlindArbiter(never))
    state = PipelineState.model_validate(graph.invoke({"submission": submission}))

    assert state.decision.route == "human_review" and state.decision.citations == []
    assert ErrorState.INVALID_INPUT in state.errors


@pytest.mark.parametrize(("fields", "error"), [
    ({"explanation": "The report is fake."}, ErrorState.ACCUSATORY_OUTPUT),
    ({"fraud_signals": ["You are lying about this damage."]}, ErrorState.ACCUSATORY_OUTPUT),
    ({"eligible_amount_eur": -10}, ErrorState.OUTPUT_SCHEMA_INVALID),
    ({"decision": "undetermined"}, ErrorState.OUTPUT_SCHEMA_INVALID),
    ({"citations": []}, ErrorState.CITATION_INVALID),
])
def test_decision_guard_rejects_before_routing(monkeypatch, fields, error):
    decide = pipeline.decide
    monkeypatch.setattr(pipeline, "decide", lambda store: decide(store).model_copy(update=fields))

    state = run_claim()

    assert (state.decision.decision, state.decision.route, state.decision.eligible_amount_eur) == (
        "undetermined", "human_review", None)
    router = next(event for event in state.trace if event.node == "router")
    assert router.detail == "human_review"
    assert error in state.errors
    assert state.letter_text and "Your claim needs additional review" in state.letter_text


def test_malformed_arbiter_schema_has_bounded_retries_and_no_automatic_decision():
    arbiter = BlindArbiter(lambda _store, _feedback: {"decision": "covered", "confidence": "bad"})

    state = run_claim(arbitrate_store=arbiter)

    assert state.decision.route == "human_review"
    assert ErrorState.OUTPUT_SCHEMA_INVALID in state.errors
    assert next(event for event in state.trace if event.node == "arbitrate").attempts == 3


@pytest.mark.parametrize(("answer", "error"), [
    ({"opening": "The claim is a fraud."}, ErrorState.ACCUSATORY_OUTPUT),
    ({"opening": "Le dossier semble frauduleux."}, ErrorState.ACCUSATORY_OUTPUT),
    ({"unrelated": "No typed opening."}, ErrorState.OUTPUT_SCHEMA_INVALID),
])
def test_invalid_letter_model_output_interrupts_automatic_route(answer, error):
    state = run_claim(write_letter=dspy_letter_writer(DummyLM([answer])))

    assert state.decision.route == "human_review"
    assert state.trace[-1].node == "router" and state.trace[-1].detail == "human_review"
    assert error in next(event for event in state.trace if event.node == "letter").errors
    assert state.letter_text and "Your claim needs additional review" in state.letter_text


def test_bad_letter_enters_pending_review_without_releasing_the_automatic_output(tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "draft_letter", lambda _decision: "You are a liar.")
    output = tmp_path / "results"
    flags = ["--dataset-root", str(DATA), "--output", str(output), "--review-db", str(tmp_path / "review.sqlite")]
    assert cli.main([str(BATCH), *flags]) == 0
    pending, = output.glob("run-*/CLM-SYN-001/review-pending.json")
    thread = json.loads(pending.read_text(encoding="utf-8"))["thread_id"]
    assert not (pending.parent / "letter.md").exists()
    decision = json.loads((pending.parent / "decision.json").read_text(encoding="utf-8"))
    assert decision["route"] == "human_review" and decision["eligible_amount_eur"] is None
    assert {"C-01", "C-05", "ev-pdf-estimate-amount"} <= set(decision["citations"])

    assert cli.main([*flags, "--resume", thread, "--review-decision", "covered", "--review-note", "Verified."]) == 0
    reviewed, = output.glob("run-*/CLM-SYN-001/review.json")
    safe_letter = (reviewed.parent / "letter.md").read_text(encoding="utf-8")
    assert "Your claim is covered" in safe_letter and "liar" not in safe_letter
