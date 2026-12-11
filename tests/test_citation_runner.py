from pathlib import Path

import pytest
from dspy.utils.dummies import DummyLM

from evals.judges.calibration import Verdict, build_judge, observe_all
from evals.judges.run import MODEL, _cases, _prior_results, _write, kimi_lm


def _record(claim_id, *, rejected=False, citations=None):
    return {
        "claim_id": claim_id, "run": "dev-run",
        "label": {"decision": "covered", "reviewer_note": "private"},
        "trace": [{"node": "intake", "errors": ["invalid_input"] if rejected else []}],
        "decision_json": {"decision": "undetermined", "route": "human_review", "explanation": "Review required.",
                          "citations": citations or []},
        "evidence_store": {"evidences": [
            {"evidence_id": "ev-contract-03", "source_type": "contract", "attributes": {"clause_id": "C-03"},
             "claim": "Missing evidence requires human review."},
        ]},
    }


def test_prediction_cases_include_uncited_decisions_and_exclude_only_rejected_intake():
    rows, coverage = _cases([
        _record("A", citations=["C-03", "UNKNOWN"]), _record("B"), _record("C", rejected=True),
    ])
    assert coverage == {"input_claims": 3, "excluded_invalid_intake": 1, "eligible_without_citations": 1}
    assert [row["claim_id"] for row in rows] == ["A", "B"]
    assert rows[0]["evidence"] == [{"citation_id": "C-03", "text": "Missing evidence requires human review."},
                                   {"citation_id": "UNKNOWN", "text": None}]
    assert rows[1]["evidence"] == []
    assert "label" not in rows[0]
    observed = observe_all(lambda _: Verdict(reasoning="Fixture", answer="fail"), rows, jobs=2)
    assert [item["pair_id"] for item in observed] == ["A", "B"]


def test_kimi_config_requires_pinned_modal_endpoint(monkeypatch):
    dotenv = {"JUDGE_MODEL": MODEL, "JUDGE_API_BASE": "https://a.modal.direct/v1",
              "MODAL_PROXY_KEY": "fixture", "MODAL_PROXY_SECRET": "fixture"}
    monkeypatch.setattr("evals.judges.run.dotenv_values", lambda _: dotenv)
    lm = kimi_lm()
    assert lm.model == f"openai/{MODEL}"
    assert lm.kwargs["api_base"] == "https://a.modal.direct/v1"
    assert lm.kwargs["extra_body"]["chat_template_kwargs"]["thinking"] is False
    dotenv["JUDGE_API_BASE"] = "https://api.openai.com/v1"
    with pytest.raises(ValueError, match="pinned Kimi"):
        kimi_lm()


def test_accepted_response_requires_expected_served_model():
    judge, _ = build_judge(DummyLM([{"reasoning": "Fixture verdict.", "answer": "fail"}]), "Rules", [],
                           expected_model=MODEL)
    row, = _cases([_record("A")])[0]
    with pytest.raises(RuntimeError, match="served judge model"):
        judge(row)


def test_live_report_is_never_overwritten(tmp_path: Path):
    artifact = tmp_path / "once.json"
    _write(artifact, {"result": "first"})
    with pytest.raises(FileExistsError):
        _write(artifact, {"result": "replacement"})
    assert "first" in artifact.read_text()


def test_retry_accepts_only_same_frozen_run_and_keeps_valid_verdicts():
    cases, _ = _cases([_record("A"), _record("B")])
    previous = {"run": "dev-run", "split": "dev", "model": MODEL, "prompt_version": "v1", "results": [
        {"claim_id": "A", "answer": "pass"}, {"claim_id": "B", "answer": None, "error": "AdapterParseError"},
    ]}
    prior = _prior_results(previous, cases, run="dev-run", split="dev", version="v1")
    assert prior["A"]["answer"] == "pass" and prior["B"]["answer"] is None
    with pytest.raises(ValueError, match="frozen prompt"):
        _prior_results(previous, cases, run="dev-run", split="dev", version="new")
