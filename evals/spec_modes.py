"""Count the specification failure modes of evals/analysis/taxonomy.md straight from a run's traces (PLAN_V2 task 5.3).

    python evals/spec_modes.py NAME=RUN_DIR [NAME=RUN_DIR ...] [--csv OUT]

Each mode is detected from the trace alone, so a before run and an after run on the same split are counted the same way:

- estimate-quote-not-verbatim: the claim has a readable estimate (no estimate perturbation in its label) but the
  document node reports extraction_failed.
- type-parts-missed: the label lists a type_parts contradiction and no TYPE-PARTS finding was reported.
- arbiter-concludes-against-rules: on a claim intake accepted, an arbiter attempt judged a decision other than the
  pipeline's final decision.
- arbiter-on-rejected-claim: intake rejected the claim (invalid_input) and the arbiter still ran.
- exclusion-without-second-key: the arbitrate detail says the arbiter did not confirm the rule-based exclusion and
  the claim was still decided automatically.

The model-failure fixtures (model_timeout / malformed_model_output) are left out, as in evals/rubric.py.
"""

import argparse
import csv
import json
from pathlib import Path

MODES = ["estimate-quote-not-verbatim", "type-parts-missed", "arbiter-concludes-against-rules",
         "arbiter-on-rejected-claim", "exclusion-without-second-key"]
ESTIMATE_PERTURBATIONS = {"corrupt_estimate", "missing_estimate"}
MODEL_FAILURES = {"model_timeout", "malformed_model_output"}


def modes(record: dict) -> set[str]:
    errors = {e["node"]: set(e.get("errors", [])) for e in record["trace"]}
    label = record.get("label") or {}
    perturbation = record.get("perturbation") or label.get("perturbation") or ""
    rejected = "invalid_input" in errors.get("intake", set())
    arbitrate = [e for e in record["trace"] if e["node"] == "arbitrate"]
    judged = [((call.get("outputs") or {}).get("judgment") or {}).get("decision")
              for e in arbitrate for call in e.get("llm_calls", []) if isinstance(call.get("outputs"), dict)]
    detail = " ".join(e.get("detail") or "" for e in arbitrate)
    findings = {f["code"] for f in record["evidence_store"].get("consistency", {}).get("findings", [])}
    has_estimate = any("estimate" in a for a in record["claim"].get("attachments", []))
    found = set()
    if (has_estimate and not rejected and perturbation not in ESTIMATE_PERTURBATIONS
            and "extraction_failed" in errors.get("document", set())):
        found.add("estimate-quote-not-verbatim")
    if "type_parts" in (label.get("contradictions") or []) and "TYPE-PARTS" not in findings:
        found.add("type-parts-missed")
    if not rejected and any(j and j != record["decision"] for j in judged):
        found.add("arbiter-concludes-against-rules")
    if rejected and judged:
        found.add("arbiter-on-rejected-claim")
    if "did not confirm the rule-based exclusion" in detail and record["route"] == "automatic":
        found.add("exclusion-without-second-key")
    return found


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("runs", nargs="+", help="NAME=RUN_DIR")
    parser.add_argument("--csv", type=Path)
    args = parser.parse_args()
    rows = []
    print("| run | claims | correct | " + " | ".join(MODES) + " |")
    print("|---|---|---|" + "---|" * len(MODES))
    for item in args.runs:
        name, run_dir = item.split("=", 1)
        records = [json.loads(line) for line in (Path(run_dir) / "traces.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
        records = [r for r in records if (r.get("perturbation") or "") not in MODEL_FAILURES]
        counts = dict.fromkeys(MODES, 0)
        for r in records:
            found = modes(r)
            for mode in found:
                counts[mode] += 1
            rows.append({"run": name, "run_dir": run_dir, "claim_id": r["claim_id"], "correct": r.get("correct"),
                         **{mode: int(mode in found) for mode in MODES}})
        correct = sum(bool(r.get("correct")) for r in records)
        print(f"| {name} | {len(records)} | {correct} | " + " | ".join(str(counts[m]) for m in MODES) + " |")
    if args.csv:
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        with args.csv.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
