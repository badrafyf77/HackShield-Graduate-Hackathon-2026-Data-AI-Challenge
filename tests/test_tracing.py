import dspy
from dspy.utils.dummies import DummyLM

from test_day_two import ROOT, _ground, run_claim
from vericlaim import cli, tracing
from vericlaim.agents.arbiter import BlindArbiter, Judgment
from vericlaim.agents.letter import DraftLetter
from vericlaim.schemas import EvidenceStore


def test_llm_call_records_prompt_version_inputs_outputs_and_model():
    with tracing.collect() as log:
        prediction = tracing.call("DraftLetter", dspy.Predict(DraftLetter), DummyLM([{"opening": "Hello."}]), status="covered")

    call, = log["llm_calls"]
    assert prediction.opening == "Hello."
    assert call["program"] == "DraftLetter" and call["model"] == "dummy" and call["served_model"] == "dummy"
    assert len(call["prompt_version"]) == 12
    assert "covered" in call["prompt"][-1]["content"][0]
    assert call["outputs"] == {"opening": "Hello."}
    assert call["error"] is None


def test_prompt_version_changes_with_the_instructions():
    changed = DraftLetter.with_instructions("Say hello.")
    assert tracing.prompt_version(dspy.Predict(DraftLetter)) != tracing.prompt_version(dspy.Predict(changed))


def test_arbiter_runs_on_review_routes_and_logs_disagreement_without_changing_the_route():
    calls = []

    def covered(serialized, _feedback):
        calls.append(serialized)
        store = EvidenceStore.model_validate_json(serialized)
        return Judgment(decision="covered", confidence=0.9, grounds=[_ground(store, "C-01"), _ground(store, "C-05")])

    state = run_claim(position=2, arbitrate_store=BlindArbiter(covered))

    assert calls
    assert state.decision.route == "fraud_review"
    assert "The arbiter disagreed: it judged covered" in next(e for e in state.trace if e.node == "arbitrate").detail


def test_trace_logs_retrieval_ranks_and_scores():
    event = next(e for e in run_claim().trace if e.node == "contract")
    assert {item["facet"] for item in event.retrieved} >= {"coverage", "exclusion", "deductible"}
    assert all(item["rank"] == 1 and isinstance(item["score"], float) for item in event.retrieved)


def test_model_failure_traceback_is_logged():
    def broken(_evidences, _consistency):
        raise RuntimeError("worker crashed")

    event = next(e for e in run_claim(score_fraud=broken).trace if e.node == "fraud")
    assert event.exceptions[0]["where"] == "fraud scorer"
    assert "RuntimeError: worker crashed" in event.exceptions[0]["traceback"]


def test_no_floating_model_alias_is_configured():
    example = (ROOT / ".env.example").read_text(encoding="utf-8")
    configured = [line.split("=", 1)[1] for line in example.splitlines() if line.startswith("LLM_MODEL=")]
    assert configured and not any(cli.floating_alias(model) for model in [cli.DEFAULT_LLM_MODEL, *configured])
    assert cli.floating_alias("openai/gpt-6-luna-latest")


def test_trace_export_writes_one_row_per_claim_and_scores_labels(tmp_path):
    import json
    import subprocess
    import sys

    from test_day_two import BATCH, DATA, SCHEMA
    assert cli.main([str(BATCH), "--dataset-root", str(DATA), "--schema", str(SCHEMA), "--output", str(tmp_path)]) == 0
    run, = tmp_path.glob("run-*")
    split = tmp_path / "split"
    split.mkdir()
    (split / "claims.json").write_text((BATCH / "claims.json").read_text(encoding="utf-8"), encoding="utf-8")
    labels = [{"claim_id": "CLM-SYN-001", "scenario_id": "S01", "decision": "covered", "route": "automatic", "fraud_risk": "low"},
              {"claim_id": "CLM-SYN-004", "scenario_id": "S04", "decision": "covered", "route": "automatic", "fraud_risk": "low"}]
    (split / "labels.json").write_text(json.dumps(labels), encoding="utf-8")

    output = subprocess.run([sys.executable, str(ROOT / "evals/traces.py"), str(run), str(split)],
                            check=True, capture_output=True, text=True).stdout

    assert "decision + route correct: 1/2" in output and "automatic-route precision: 1/2" in output
    records = [json.loads(line) for line in (run / "traces.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(records) == len((run / "traces.csv").read_text(encoding="utf-8").splitlines()) - 1 == 4
    assert all(record["trace"] and record["evidence_store"] for record in records)
