"""One-shot Phase 9 capture of a frozen holdout: run the frozen pipeline once and export the traces.

    python -m evals.phase9 {test,photo-test} [--run-2 REASON] [--check]

Before any model call it verifies the holdout's manifest and that the pipeline is byte-identical to the Phase 8 freeze
tag. It refuses to start when results/<split>/ already records a run, unless --run-2 gives the reason; both runs are
then kept. It writes results/<split>/run-N.json (commit, dates, score, model errors).

Rerun rule, fixed before the first run: run 1 is reported as it is. If any claim hit a connection error (the network or
the endpoint was down, not a wrong answer), the whole split is rerun as run 2 and both are reported. A low score, a
malformed answer or a wrong decision is never a reason to rerun.
"""

import argparse
import hashlib
import json
import subprocess
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from evals.generator.freeze import manifest
from evals.traces import export, summary

ROOT = Path(__file__).resolve().parents[1]
TAG = "phase-8-config-freeze"
FROZEN = ("src", "contracts", "artifacts", "data/synthetic-dataset", "pyproject.toml", "uv.lock")
CONTRACT = "data/synthetic-dataset/contracts/auto-policy-synthetic.md"
CONNECTION = ("Connection error", "LMTimeoutError", "APIConnectionError", "ServiceUnavailable")


def git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, check=True, capture_output=True, text=True).stdout.strip()


def preflight(split: str, frozen_paths: tuple[str, ...] = FROZEN) -> dict:
    expected = (ROOT / f"evals/splits/{split}.sha256").read_bytes()
    actual = manifest(ROOT / "evals/splits" / split)
    if actual != expected:
        raise SystemExit(f"The frozen {split} split differs from its committed manifest.")
    if changed := git("diff", "--name-only", TAG, "--", *frozen_paths):
        raise SystemExit(f"Frozen files changed since {TAG}:\n{changed}")
    weights = json.loads((ROOT / "results/dev/phase8-freeze.json").read_text(encoding="utf-8"))["configuration_file_sha256"]
    name = "models/yolo/best.pt"
    if hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != weights[name]:
        raise SystemExit(f"{name} differs from the frozen weights.")
    return {"split": split, "manifest_sha256": hashlib.sha256(actual).hexdigest(), "files": len(actual.splitlines()),
            "freeze_tag": TAG, "commit": git("rev-parse", "HEAD"), "uncommitted": git("status", "--short").splitlines()}


def model_errors(records: list[dict]) -> tuple[dict, list[str]]:
    """Exceptions per stage, and the claims that met a connection error."""
    counts, offline = Counter(), set()
    for record in records:
        for event in record["trace"]:
            for item in event.get("exceptions", []):
                last = item["traceback"].strip().splitlines()[-1]
                counts[f"{item['where']}: {last[:140]}"] += 1
                if any(mark in last for mark in CONNECTION):
                    offline.add(record["claim_id"])
    return dict(counts.most_common()), sorted(offline)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("split", choices=("test", "photo-test"))
    parser.add_argument("--run-2", metavar="REASON", help="Reason for a second run. Run 1 stays recorded.")
    parser.add_argument("--check", action="store_true", help="Only run the checks. No model call.")
    args = parser.parse_args()
    results, traces = ROOT / "results" / args.split, ROOT / "results/traces" / args.split
    started = list(traces.glob("run-*"))
    number = 2 if args.run_2 else 1
    if args.run_2 and not (results / "run-1.json").is_file():
        parser.error("There is no run 1 to repeat.")
    if not args.run_2 and started:
        parser.error(f"{args.split} already ran ({started[0].name}). It runs once; see --run-2.")
    if (results / f"run-{number}.json").exists():
        parser.error(f"Run {number} of {args.split} is already recorded.")
    record = preflight(args.split)
    print(json.dumps(record, indent=2), flush=True)
    if args.check:
        return
    record.update(number=number, reason=args.run_2, started=datetime.now(timezone.utc).isoformat(timespec="seconds"))
    source = f"evals/splits/{args.split}"
    known = set(started)
    status = subprocess.run([sys.executable, "-m", "vericlaim", source, "--dataset-root", source, "--contract", CONTRACT,
                             "--output", str(traces), "--mode", "api", "--llm-agents"], cwd=ROOT).returncode
    run, = set(traces.glob("run-*")) - known
    rows = export(run, ROOT / source)
    records = [json.loads(line) for line in (run / "traces.jsonl").read_text(encoding="utf-8").splitlines()]
    errors, offline = model_errors(records)
    record.update(
        run=run.name, finished=datetime.now(timezone.utc).isoformat(timespec="seconds"), exit_status=status,
        claims=len(rows), correct=sum(row["correct"] for row in rows),
        automatic=sum(row["route"] == "automatic" for row in rows),
        wrong_automatic=[row["claim_id"] for row in rows if row["route"] == "automatic" and not row["correct"]],
        model_errors=errors, claims_with_connection_error=offline)
    results.mkdir(parents=True, exist_ok=True)
    (results / f"run-{number}.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(summary(rows))
    print(f"claims with a connection error: {len(offline)}\nrun: {run}")


if __name__ == "__main__":
    main()
