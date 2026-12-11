import subprocess
import sys

import pytest

from evals import phase9


def test_connection_errors_are_told_apart_from_wrong_answers():
    def record(claim_id, last):
        return {"claim_id": claim_id, "trace": [{"exceptions": [{"where": "arbiter", "traceback": f"Traceback\n{last}"}]}]}

    counts, offline = phase9.model_errors([
        record("A", "LMServerError: OpenAIException - Connection error."),
        record("B", "AdapterParseError: Actual output fields parsed from the LM response: []"),
    ])
    assert offline == ["A"]
    assert sum(counts.values()) == 2


def test_a_holdout_runs_only_once(tmp_path, monkeypatch):
    (tmp_path / "results/traces/test/run-first").mkdir(parents=True)
    monkeypatch.setattr(phase9, "ROOT", tmp_path)
    monkeypatch.setattr(sys, "argv", ["phase9", "test"])
    monkeypatch.setattr(phase9, "preflight", lambda split: pytest.fail("the run must be refused first"))
    with pytest.raises(SystemExit):
        phase9.main()


@pytest.mark.parametrize("command", [
    ["evals.report", "test"], ["evals.ablation", "run", "--split", "test"],
    ["evals.judges.measurement", "test", "--validation", "x", "--predictions", "x", "--out", "x"],
])
def test_frozen_splits_need_the_phase9_flag(command):
    result = subprocess.run([sys.executable, "-m", *command], cwd=phase9.ROOT, capture_output=True, text=True)
    assert result.returncode and "reserved for Phase 9" in result.stderr
