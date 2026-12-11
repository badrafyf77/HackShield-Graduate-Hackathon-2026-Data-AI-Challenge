"""Export one pipeline run for error analysis: traces.csv (one row per claim) and traces.jsonl (everything per claim).

    python evals/traces.py results/traces/dev/run-xxxx evals/splits/dev
"""

import csv
import json
import sys
from pathlib import Path

COLUMNS = ["claim_id", "scenario_id", "perturbation", "expected_decision", "expected_route", "expected_fraud_risk",
           "decision", "route", "fraud_risk", "correct", "cost_usd", "latency_ms", "llm_calls", "first_error"]


def _read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def _first_error(trace: list[dict]) -> str:
    for event in trace:
        if event.get("exceptions"):
            last = event["exceptions"][0]["traceback"].strip().splitlines()[-1]
            return f"{event['node']}: {event['exceptions'][0]['where']}: {last}"
        # needs_human_review is where the claim was routed, not something that went wrong.
        if errors := [error for error in event.get("errors", []) if error != "needs_human_review"]:
            return f"{event['node']}: {', '.join(errors)}"
    return ""


def export(run_dir: Path, split_dir: Path) -> list[dict]:
    claims = {item["claim_id"]: item for item in _read_json(split_dir / "claims.json")}
    label_rows = _read_json(split_dir / "labels.json")
    if label_rows is None:
        label_rows = _read_json(split_dir / "expected-results.json")
    if label_rows is None:
        raise ValueError(f"No labels.json or expected-results.json in {split_dir}")
    labels = {item["claim_id"]: item for item in label_rows}
    rows, records = [], []
    for case in sorted(path for path in run_dir.iterdir() if (path / "decision.json").is_file()):
        decision = _read_json(case / "decision.json")
        store = _read_json(case / "evidence-store.json")
        trace = [json.loads(line) for line in (case / "trace.jsonl").read_text(encoding="utf-8").splitlines()]
        label = labels.get(decision["claim_id"], {})
        expected_decision = label.get("decision", label.get("coverage_decision", ""))
        costs = [event.get("cost_usd") for event in trace]
        row = {
            "claim_id": decision["claim_id"], "scenario_id": label.get("scenario_id", ""),
            "perturbation": label.get("perturbation", ""),
            "expected_decision": expected_decision, "expected_route": label.get("route", ""),
            "expected_fraud_risk": label.get("fraud_risk", ""),
            "decision": decision["decision"], "route": decision["route"], "fraud_risk": store["fraud"]["risk_level"],
            "correct": bool(label) and (expected_decision, label.get("route")) == (decision["decision"], decision["route"]),
            # Unknown price is reported as empty, not as zero.
            "cost_usd": "" if None in costs and any(event.get("llm_calls") for event in trace)
                        else round(sum(cost or 0 for cost in costs), 6),
            # Sum of node durations: parallel nodes overlap, so this is an upper bound on wall time.
            "latency_ms": round(sum(event["duration_ms"] for event in trace), 1),
            "llm_calls": sum(len(event.get("llm_calls", [])) for event in trace),
            "first_error": _first_error(trace),
        }
        rows.append(row)
        records.append({**row, "run": run_dir.name, "case_dir": str(case), "claim": claims.get(decision["claim_id"]),
                        "label": label or None, "decision_json": decision, "evidence_store": store, "trace": trace,
                        "letter": (case / "letter.md").read_text(encoding="utf-8") if (case / "letter.md").is_file() else None})
    with (run_dir / "traces.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    (run_dir / "traces.jsonl").write_text("".join(json.dumps(record) + "\n" for record in records), encoding="utf-8")
    return rows


def summary(rows: list[dict]) -> str:
    labelled = [row for row in rows if row["expected_decision"]]
    automatic = [row for row in labelled if row["route"] == "automatic"]
    costs = [row["cost_usd"] for row in rows if row["cost_usd"] != ""]
    cost_summary = f"cost: ${sum(costs):.4f} total over {len(costs)} priced claims" if costs else "cost: unavailable"
    lines = [
        f"claims: {len(rows)} ({len(labelled)} labelled)",
        f"decision + route correct: {sum(row['correct'] for row in labelled)}/{len(labelled)}",
        f"automatic-route precision: {sum(row['correct'] for row in automatic)}/{len(automatic)}",
        f"fraud risk level correct: {sum(row['fraud_risk'] == row['expected_fraud_risk'] for row in labelled)}/{len(labelled)}",
        cost_summary,
        f"claims with an error: {sum(bool(row['first_error']) for row in rows)}",
    ]
    misses = [row for row in labelled if not row["correct"]]
    lines += [f"  miss {row['scenario_id']} {row['claim_id']}: expected {row['expected_decision']}/{row['expected_route']}, "
              f"got {row['decision']}/{row['route']}" for row in misses]
    return "\n".join(lines)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    run, split = Path(sys.argv[1]), Path(sys.argv[2])
    print(summary(export(run, split)))
    print(f"wrote {run / 'traces.csv'} and {run / 'traces.jsonl'}")
