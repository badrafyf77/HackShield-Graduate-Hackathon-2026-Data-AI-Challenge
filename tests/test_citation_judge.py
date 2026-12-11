import json

import dspy
import pytest
from dspy.utils.dummies import DummyLM
from dspy.utils.exceptions import DSPyError

from evals.judges.calibration import Verdict, build_judge, calibrate, reviewed_cases, training_examples
from vericlaim import tracing


def _pair(pair_id, claim_id=None):
    return {
        "pair_id": pair_id, "claim_id": claim_id or f"claim-{pair_id}",
        "conclusion": {"decision": "not_covered", "route": "automatic", "explanation": "The engine failed.",
                       "eligible_amount_eur": None, "expected_claim_label": "PRIVATE_LABEL"},
        "evidence": [{"citation_id": "C-02", "text": "Engine failure without collision is excluded.",
                      "hidden_source": "PRIVATE_PROVENANCE"}],
        "variant": "PRIVATE_VARIANT",
    }


def test_typed_judge_uses_only_rubric_conclusion_and_cited_text():
    rubric = "### Rules\nRequire the deciding facts.\n\n## Rubric examples\nPRIVATE_ILLUSTRATION"
    demo = _pair("A") | {"expected": "pass", "reasoning": "The violation is explained."}
    judge, version = build_judge(DummyLM([{"reasoning": "The exclusion is supported.", "answer": "pass"}]),
                                 rubric, [demo])
    with tracing.collect() as log:
        assert judge(_pair("B")) == Verdict(reasoning="The exclusion is supported.", answer="pass")
    assert len(version) == 12
    prompt = json.dumps(log["llm_calls"][0]["prompt"])
    assert "Engine failure without collision is excluded." in prompt
    assert "Require the deciding facts." in prompt
    assert "PRIVATE_" not in prompt
    _, changed_version = build_judge(DummyLM([]), "### Rules\nUse another rule.", [demo])
    assert changed_version != version


def test_malformed_answer_is_rejected_with_fake_backend():
    judge, _ = build_judge(DummyLM([{"reasoning": "Review this manually.", "answer": "defer"}]), "Rules", [])
    with pytest.raises(DSPyError):
        judge(_pair("B"))


@pytest.fixture
def benchmark():
    membership = {"train": ["A", "B", "C", "D"], "dev": ["E", "F"], "test": ["G", "H"]}
    pairs = [_pair(pair_id) for ids in membership.values() for pair_id in ids]
    labels = [
        {"pair_id": pair_id, "verdict": "pass" if index % 2 == 0 else "fail", "note": "Reviewer note."}
        for index, pair_id in enumerate(membership["train"] + membership["dev"])
    ]
    return pairs, {"splits": membership}, labels


def test_only_reviewed_train_examples_and_dev_pairs_are_used(benchmark):
    train, dev = reviewed_cases(*benchmark)
    assert {pair["pair_id"] for pair in training_examples(train)} == {"A", "B", "C", "D"}
    assert {pair["pair_id"] for pair in dev} == {"E", "F"}
    assert [pair["expected"] for pair in dev] == ["pass", "fail"]


def test_calibration_refuses_pending_dev_reviews_and_claim_overlap(benchmark):
    pairs, manifest, labels = benchmark
    with pytest.raises(ValueError, match="dev has 1 unreviewed or deferred"):
        reviewed_cases(pairs, manifest, labels + [{"pair_id": "F", "verdict": "defer"}])
    pairs[-1]["claim_id"] = pairs[0]["claim_id"]
    with pytest.raises(ValueError, match="claim appears in more than one judge split"):
        reviewed_cases(pairs, manifest, labels)


def test_calibration_counts_invalid_outputs_in_class_denominators():
    answers = {"A": "pass", "B": "fail", "C": None, "D": "fail", "E": "pass"}
    dev = [_pair(pair_id) | {"expected": expected} for pair_id, expected in
           (("A", "pass"), ("B", "pass"), ("C", "pass"), ("D", "fail"), ("E", "fail"))]

    def fake(pair):
        answer = answers[pair["pair_id"]]
        if answer is None:
            raise TimeoutError()
        return Verdict(reasoning="Fixture response.", answer=answer)

    report = calibrate(fake, dev, version="fixture-v1", model="fake")
    assert report["tpr"]["numerator"] == 1
    assert report["tpr"]["denominator"] == 3
    assert report["tnr"]["value"] == 0.5
    assert report["passes_target"] is False
    assert [row["pair_id"] for row in report["false_passes"]] == ["E"]
    assert [row["pair_id"] for row in report["false_fails"]] == ["B"]
    assert report["invalid_outputs"][0]["error"] == "TimeoutError"
    correct = calibrate(lambda pair: Verdict(reasoning="Fixture response.", answer=pair["expected"]),
                        dev, version="fixture-v2", model="fake")
    assert correct["passes_target"] is True
