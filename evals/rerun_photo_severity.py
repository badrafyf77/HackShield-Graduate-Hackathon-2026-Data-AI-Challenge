"""Run the calibrated photo pipeline over the original frozen claim files."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

from evals.ablation import ROOT, SCHEMA, members, stage_batch
from evals.generator.freeze import manifest
from evals.golden.run import read_json, write_json
from evals.traces import export
from evals.vision_metrics import image_observations

SOURCE = ROOT / "evals/splits/photo-test"
REVIEW_CASES = (
    "CLM-4A5038869F9FF592F32D",
    "CLM-6ABB3D20CAD84F2F9009",
    "CLM-C7B415EBFF60E8D4AEDF",
)


def run_shard(batch, output, model_dir):
    output.mkdir(parents=True)
    with (output / "console.log").open("w") as stream:
        command = [
            sys.executable, "-m", "vericlaim", str(batch),
            "--dataset-root", str(batch), "--contract", str(batch / "contract.md"),
            "--schema", str(SCHEMA), "--output", str(output), "--mode", "api", "--llm-agents",
            "--severity-model", str(model_dir),
        ]
        env = os.environ | {"OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2", "VECLIB_MAXIMUM_THREADS": "2"}
        subprocess.run(command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT, env=env, check=True)
    shard, = output.glob("run-*")
    return sorted(shard.iterdir())


def summarize(output, model_dir, claims, labels, observations):
    by_claim = {row["claim_id"]: row for row in claims}
    photo_labels = {row["claim_id"]: row for row in labels}
    photo_rows, routing = [], {}
    for claim_id, claim in by_claim.items():
        case = output / claim_id
        decision = read_json(case / "decision.json")
        store = read_json(case / "evidence-store.json")
        if claim_id in REVIEW_CASES:
            routing[claim_id] = {
                "route": decision["route"], "decision": decision["decision"], "citations": decision["citations"],
                "findings": store["consistency"].get("findings", []),
                "fraud_signals": decision.get("fraud_signals", []),
            }
        label = photo_labels[claim_id]
        for _, truth, attrs in image_observations(claim, label, store["evidences"]):
            if truth.get("source") == "vehide_test_photo":
                status = attrs.get("calibrated_severity_status", "unassessed")
                photo_rows.append(dict(claim_id=claim_id, source_id=truth["source_id"], truth=truth["severity"],
                                       vision=attrs.get("vision_severity"), prior_yolo=attrs.get("detector_severity"),
                                       calibrated=attrs.get("calibrated_severity"), effective=attrs.get("severity"),
                                       status=status))
    available = [row for row in photo_rows if row["status"] in ("assessed", "no_mask")]
    metrics = {}
    for key in ("vision", "prior_yolo", "calibrated", "effective"):
        metrics[key] = {
            "correct": sum(row[key] == row["truth"] for row in available),
            "total": len(available),
            "correct_all": sum(row[key] == row["truth"] for row in photo_rows),
            "total_all": len(photo_rows),
        }
    automatic = [row for row in observations if row["route"] == "automatic"]
    failures = Counter()
    served_models = set()
    for case in by_claim:
        with (output / case / "trace.jsonl").open() as trace:
            for line in trace:
                event = json.loads(line)
                for issue in event.get("exceptions", []):
                    failures[issue["where"]] += 1
                served_models.update(call["served_model"] for call in event.get("llm_calls", [])
                                     if call.get("served_model"))
    report = {
        "mode": "live", "suite": "original-photo-test", "cases": len(observations),
        "served_models": sorted(served_models),
        "split_manifest_sha256": sha256(SOURCE.with_suffix(".sha256").read_bytes()).hexdigest(),
        "severity_model_sha256": sha256((model_dir / "best.pt").read_bytes()).hexdigest(),
        "calibration_sha256": sha256((model_dir / "calibration.json").read_bytes()).hexdigest(),
        "correct_route_and_decision": sum(row["correct"] for row in observations),
        "routes": dict(Counter(row["route"] for row in observations)),
        "wrong_automatic": [row["claim_id"] for row in automatic if not row["correct"]],
        "routing_regressions": routing, "exceptions_by_stage": dict(failures),
        "photo_status": dict(Counter(row["status"] for row in photo_rows)),
        "distinct_photos": len({row["source_id"] for row in photo_rows}),
        "severity": metrics,
    }
    write_json(output / "summary.json", report)
    write_json(output / "severity.json", photo_rows)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--jobs", type=int, default=6, choices=range(1, 9))
    args = parser.parse_args()
    if manifest(SOURCE) != SOURCE.with_suffix(".sha256").read_bytes():
        raise SystemExit("Original photo-test manifest changed.")
    claims, policies, labels = members(SOURCE)
    target, model_dir = args.output.resolve(), args.model.resolve()
    target.mkdir(parents=True)
    with TemporaryDirectory(prefix="vericlaim-photo-validation-") as temp:
        batches = []
        for i in range(args.jobs):
            batch = Path(temp) / f"batch-{i}"
            stage_batch(SOURCE, batch, claims[i::args.jobs], policies)
            batches.append((batch, target / "workers" / f"worker-{i}", model_dir))
        with ThreadPoolExecutor(max_workers=args.jobs) as pool:
            completed = list(pool.map(lambda inputs: run_shard(*inputs), batches))
        for cases in completed:
            for case in cases:
                shutil.move(case, target / case.name)
    rows = export(target, SOURCE)
    if {row["claim_id"] for row in rows} != {row["claim_id"] for row in claims} or len(rows) != len(claims):
        raise ValueError("Capture does not contain exactly one decision per original claim.")
    saved = summarize(target, model_dir, claims, labels, rows)
    print(saved)


if __name__ == "__main__":
    main()
