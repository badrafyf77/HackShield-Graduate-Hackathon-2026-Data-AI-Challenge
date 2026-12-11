"""Verify an improving development prompt through the live golden suite."""

import argparse
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import mkdtemp
from unittest.mock import patch

import dspy

from evals.gepa_experiment import SIGNATURES
from evals.golden.leakage import build_fingerprints, find_leaks, source_text
from evals.golden.run import load_cases, main as golden_main, read_json, write_json


def candidate_instructions(candidate: Path, stage: str) -> str:
    state = read_json(candidate)
    signature = state["signature"]
    original = dspy.Predict(SIGNATURES[stage]).dump_state()["signature"]
    if state.get("lm") is not None or any(state.get(key) for key in ("demos", "train", "traces")):
        raise ValueError("Expected an instruction-only predictor without serialized runtime state or examples.")
    if signature["fields"] != original["fields"]:
        raise ValueError("The candidate changed the typed prediction interface.")
    return signature["instructions"]


def run_live_shard(stage: str, candidate: Path, ids: list[str], output: Path) -> int:
    instructions = candidate_instructions(candidate, stage)
    # GEPA changed only the Signature instructions. The usual pipeline constructs
    # the predictor and still runs the usual document, citation, and publication guards.
    with patch.object(SIGNATURES[stage], "__doc__", instructions):
        return golden_main(["--live", "--retries", "3", "--output", str(output),
                            *(value for claim_id in ids for value in ("--case", claim_id))])


def verify(stage: str, experiment: Path, jobs: int) -> dict:
    experiment = experiment.resolve()
    candidate = experiment / f"{stage}-candidate.json"
    candidate_instructions(candidate, stage)
    fingerprints = build_fingerprints()
    leaks = sorted({hit for text in source_text(candidate) for hit in find_leaks(text, fingerprints)})
    if leaks:
        return {"status": "blocked_by_leakage", "matches": leaks}

    captures = experiment / f"{stage}-golden"
    captures.mkdir(parents=True, exist_ok=True)
    root = Path(mkdtemp(prefix="verification-", dir=captures))
    cases = load_cases()
    ids = [case["id"] for case in cases]

    def launch(index):
        output = root / f"batch-{index}"
        command = [sys.executable, "-m", "evals.gepa_golden", stage, str(experiment),
                   "--worker", str(output), *ids[index::jobs]]
        result = subprocess.run(command, check=False)
        reports = list(output.glob("run-*/golden.json"))
        return result.returncode, read_json(reports[0])["cases"] if len(reports) == 1 else []

    with ThreadPoolExecutor(max_workers=jobs) as pool:
        shards = list(pool.map(launch, range(jobs)))
    cases = [case for _, results in shards for case in results]
    if len(cases) != len(ids) or {case["id"] for case in cases} != set(ids):
        return {"status": "incomplete_golden_run", "required_cases": len(ids), "observed_cases": len(cases)}
    failed = [case["id"] for case in cases if case["status"] == "failed"]
    flaky = [case["id"] for case in cases if case["status"] == "flaky"]
    passed = not any(code for code, _ in shards)
    return {"status": "golden_passed" if passed else "blocked_by_golden", "leakage_matches": 0,
            "first_attempt_passes": len(cases) - len(failed) - len(flaky), "total": len(cases),
            "failed": failed, "flaky": flaky, "artifacts": root.relative_to(experiment).as_posix()}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=SIGNATURES)
    parser.add_argument("experiment", type=Path)
    parser.add_argument("--jobs", choices=range(1, 9), type=int, default=4)
    parser.add_argument("--worker", nargs="+", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        output, *ids = args.worker
        return run_live_shard(args.stage, args.experiment / f"{args.stage}-candidate.json", ids, Path(output))
    result = verify(args.stage, args.experiment, args.jobs)
    write_json(args.experiment / f"{args.stage}-verification.json", result)
    print(f"{args.stage}: {result['status']}", flush=True)
    return int(result["status"] != "golden_passed")


if __name__ == "__main__":
    raise SystemExit(main())
