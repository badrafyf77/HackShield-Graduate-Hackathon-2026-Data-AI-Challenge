"""Run and score the frozen fresh-photo claims using the live calibrated pipeline."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import file_digest, sha256
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from evals.ablation import CONTRACT, SCHEMA, members, stage_batch
from evals.bootstrap import wilson_lower
from evals.generator.freeze import manifest
from evals.golden.run import read_json, write_json
from evals.rerun_photo_severity import run_shard
from evals.traces import export
from evals.vision_metrics import image_observations, llm_severity
from vericlaim.agents.arbiter import citation_index
from vericlaim.schemas import EvidenceStore

TARGET = 0.95


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def restore_completed(output, claim_ids):
    """Recover publications after a worker interruption. The CLI writes decision.json last."""
    captured = set()
    paths = sorted(output.glob("workers/*/run-*/CLM-*")) + sorted(output.glob("CLM-*"))
    for case in paths:
        if case.name not in claim_ids:
            raise ValueError(f"Unexpected capture {case.name}.")
        try:
            decision = read_json(case / "decision.json")
        except (FileNotFoundError, json.JSONDecodeError):
            if case.parent == output:
                raise
            continue
        if decision["claim_id"] != case.name or case.name in captured:
            raise ValueError(f"Invalid or duplicate capture {case.name}.")
        if case.parent != output:
            shutil.move(case, output / case.name)
        captured.add(case.name)
    return captured


def evaluate(output, split, split_manifest, model, claims, labels):
    rows = export(output, split)
    claim_map = {claim["claim_id"]: claim for claim in claims}
    label_map = {label["claim_id"]: label for label in labels}
    if {row["claim_id"] for row in rows} != set(claim_map) or len(rows) != len(claims):
        raise ValueError("Capture must contain exactly one decision per frozen claim.")

    failures, routes_by_scenario = Counter(), {}
    served_models = set()
    scored = []
    for row in rows:
        claim_id = row["claim_id"]
        case = output / claim_id
        label = label_map[claim_id]
        decision = read_json(case / "decision.json")
        store = EvidenceStore.model_validate_json((case / "evidence-store.json").read_bytes())
        _, truth, attrs = next(image_observations(claim_map[claim_id], label, [e.model_dump() for e in store.evidences]))
        citation_ids = set(decision["citations"])
        citation_ok = (bool(citation_ids) and set(label["required_citations"]) <= citation_ids
                       and citation_ids <= citation_index(store.evidences).keys())
        with (case / "trace.jsonl").open() as stream:
            for line in stream:
                event = json.loads(line)
                failures.update(error["where"] for error in event.get("exceptions", []))
                served_models.update(call["served_model"] for call in event.get("llm_calls", []) if call.get("served_model"))
        routes_by_scenario.setdefault(label["scenario_id"], Counter())[row["route"]] += 1
        scored.append({
            **row, "amount_correct": decision["eligible_amount_eur"] == label["eligible_amount_eur"],
            "expected_amount_eur": label["eligible_amount_eur"], "amount_eur": decision["eligible_amount_eur"],
            "expected_clauses_and_resolvable_citations": citation_ok, "citations": decision["citations"],
            "photo_source": truth["source"], "photo_id": truth["source_id"], "severity_label": truth["severity"],
            "vision_llm": llm_severity(attrs), "prior_yolo": attrs.get("detector_severity"),
            "calibrated": attrs.get("calibrated_severity"), "effective": attrs.get("severity"),
            "always_moderate": "moderate",
        })

    automatic = [row for row in scored if row["route"] == "automatic"]
    eligible = [row for row in scored if row["expected_route"] == "automatic"]
    wrong = [row for row in automatic if not (row["correct"] and row["amount_correct"])]
    lower = wilson_lower(len(automatic)-len(wrong), len(automatic))
    reviewed = [row for row in scored if row["route"] != "automatic"]
    photo_rows = [row for row in scored if row["severity_label"] is not None]
    major = [row for row in photo_rows if row["severity_label"] == "major"]
    scored_models = ("vision_llm", "prior_yolo", "calibrated", "effective", "always_moderate")
    result = {
        "suite": "fresh-photo-holdout", "mode": "live", "claims": len(scored),
        "design": read_json(split / "design.json"), "routes": dict(Counter(row["route"] for row in scored)),
        "routes_by_scenario": routes_by_scenario,
        "correct_route_and_decision": sum(row["correct"] for row in scored),
        "automatic": {
            "expected_eligible": len(eligible), "actually_automatic": len(automatic),
            "eligible_routed_automatically": sum(row["route"] == "automatic" for row in eligible),
            "correct_with_exact_amount": len(automatic)-len(wrong),
            "precision": (len(automatic)-len(wrong)) / len(automatic) if automatic else None,
            "wilson_95_percent_lower": lower, "target": TARGET,
            "target_established_on_holdout": lower is not None and lower >= TARGET,
            "wrong_claims": wrong,
        },
        "reviews": {
            "total": len(reviewed), "without_citations": sum(not row["citations"] for row in reviewed),
            "expected_clauses_and_resolvable_citations": sum(row["expected_clauses_and_resolvable_citations"]
                                                            for row in reviewed),
        },
        "polygon_severity": {
            "labeled": len(photo_rows), "major": len(major),
            "models": {key: {
                "assessed": sum(row[key] is not None for row in photo_rows),
                "correct": sum(row[key] == row["severity_label"] for row in photo_rows),
                "major_correct": sum(row[key] == "major" for row in major),
                "major_predicted": sum(row[key] == "major" for row in photo_rows),
                "recall_by_class": {label: {
                    "total": sum(row["severity_label"] == label for row in photo_rows),
                    "correct": sum(row[key] == row["severity_label"] == label for row in photo_rows),
                } for label in ("minor", "moderate", "major")},
            } for key in scored_models},
        },
        "served_models": sorted(served_models), "exceptions_by_stage": dict(failures),
        "split_manifest_sha256": sha256(split_manifest).hexdigest(),
        "calibrated_weights_sha256": digest(model / "best.pt"),
        "calibration_sha256": digest(model / "calibration.json"),
    }
    write_json(output / "per_claim.json", scored)
    write_json(output / "summary.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--jobs", type=int, default=4, choices=range(1, 9))
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    split, model, output = (p.resolve() for p in (args.split, args.model, args.output))
    split_manifest = split.with_suffix(".sha256").read_bytes()
    if manifest(split) != split_manifest:
        raise ValueError("Fresh holdout manifest changed.")
    if (split / "contract.md").read_bytes() != CONTRACT.read_bytes():
        raise ValueError("The pipeline contract differs from the frozen holdout contract.")
    claims, policies, labels = members(split)
    policy_index = {policy["policy_id"]: policy for policy in policies}
    signature = dict(split_manifest_sha256=sha256(split_manifest).hexdigest(), schema_sha256=digest(SCHEMA),
                     severity_weights_sha256=digest(model / "best.pt"),
                     severity_calibration_sha256=digest(model / "calibration.json"))
    if args.resume:
        if read_json(output / "run-inputs.json") != signature:
            raise ValueError("Cannot resume with a changed split, schema, or severity model.")
    else:
        output.mkdir(parents=True)
        write_json(output / "run-inputs.json", signature)
    captured = restore_completed(output, {row["claim_id"] for row in claims})
    remaining = [row for row in claims if row["claim_id"] not in captured]
    jobs = min(len(remaining), args.jobs)
    print(f"Starting {len(remaining)} claims with {jobs} workers. Recovered {len(captured)} completed captures.", flush=True)
    workers = output / "workers"
    if remaining:
        workers.mkdir(exist_ok=True)
        offset = len(list(workers.iterdir()))
    with TemporaryDirectory(prefix="vericlaim-fresh-photo-") as temp:
        with ThreadPoolExecutor(max_workers=max(jobs, 1)) as pool:
            futures = []
            for i in range(jobs):
                cases = remaining[i::jobs]
                batch = Path(temp) / f"batch-{i}"
                stage_batch(split, batch, cases, [policy_index[row["policy_id"]] for row in cases])
                futures.append(pool.submit(run_shard, batch, workers / f"worker-{i+offset}", model))
            for future in futures:
                for case in future.result():
                    shutil.move(case, output / case.name)

    result = evaluate(output, split, split_manifest, model, claims, labels)
    print(result["automatic"], flush=True)


if __name__ == "__main__":
    main()
