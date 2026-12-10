"""Failure-mode prevalence (PLAN_V2 task 4.9) from the review UI labels.

    python evals/prevalence.py [--annotations evals/labels/annotations.jsonl] [--traces results/analysis/traces_all.csv]

Each review label's `tags` (newest label per run and claim) are the failure modes of `evals/analysis/taxonomy.md` that the claim shows (1), every other
mode is 0. Claims without a label are left out. Slices come from traces_all.csv (written by evals/trace_stats.py):
scenario, image type (drawing / photo), language (fr / en) and pipeline stage (node of the first error).
Writes results/dev/failure_modes.csv (one row per labelled claim, one 0/1 column per mode) and prints the tables.
"""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

SLICES = {"scenario": "scenario_id", "image type": "media", "language": "language", "pipeline stage": "error_node"}


def latest_labels(path: Path) -> dict[tuple[str, str], dict]:
    labels = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            item = json.loads(line)
            # Append-only file: the newest label per (run, claim) wins. dev and photo dev share claim ids.
            labels[(item.get("run", ""), item["claim_id"])] = item
    return labels


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--annotations", type=Path, default=Path("evals/labels/annotations.jsonl"))
    parser.add_argument("--traces", type=Path, default=Path("results/analysis/traces_all.csv"))
    parser.add_argument("--output", type=Path, default=Path("results/dev/failure_modes.csv"))
    args = parser.parse_args()

    labels = latest_labels(args.annotations)
    traces = {}
    for row in csv.DictReader(args.traces.open(encoding="utf-8")):
        run = next((part for part in Path(row["case_dir"]).parts if part.startswith("run-")), "")
        traces[(run, row["claim_id"])] = row
    modes = sorted({tag for label in labels.values() for tag in label.get("tags", [])})
    rows = []
    for (run, claim_id), label in sorted(labels.items()):
        info = traces.get((run, claim_id), {})
        rows.append({"run": run, "claim_id": claim_id, "verdict": label["verdict"],
                     **{name: info.get(column, "") or "-" for name, column in SLICES.items()},
                     **{mode: int(mode in label.get("tags", [])) for mode in modes}})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["run", "claim_id", "verdict", *SLICES, *modes])
        writer.writeheader()
        writer.writerows(rows)

    print(f"{len(rows)} labelled claims, {len(modes)} failure modes -> {args.output}\n")
    print("| failure mode | claims | prevalence |\n|---|---|---|")
    for mode in sorted(modes, key=lambda m: -sum(r[m] for r in rows)):
        count = sum(r[mode] for r in rows)
        print(f"| {mode} | {count} | {100 * count / max(len(rows), 1):.0f} % |")
    for name in SLICES:
        groups: dict[str, list[dict]] = defaultdict(list)
        for row in rows:
            groups[row[name]].append(row)
        print(f"\n| {name} | claims | " + " | ".join(modes) + " |\n|---|---|" + "---|" * len(modes))
        for value, items in sorted(groups.items()):
            cells = " | ".join(f"{100 * sum(r[m] for r in items) / len(items):.0f} %" for m in modes)
            print(f"| {value} | {len(items)} | {cells} |")


if __name__ == "__main__":
    main()
