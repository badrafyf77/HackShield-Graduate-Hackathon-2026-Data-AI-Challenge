"""Write retrieval metrics and first-failure artifacts for a dev or official trace export.

    python -m evals.evidence_checks RUN_DIR/traces.jsonl [--out DIR]
"""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from evals.evaluators import retrieval
from evals.scorecard import CHECKS, FINDINGS, score

# Document and image execute in parallel. Use a fixed order to break ties.
STAGES = ("intake", "classify", "document", "image", "contract", "consistency", "fraud", "arbitrate", "router", "end_to_end")
LAST_STAGES = ("start", *STAGES[:-1])


def stage_results(row: dict, retrieved: dict) -> dict[str, list[bool | None]]:
    checks = row["checks"]
    results = {stage: [checks[name] for name in names] for stage, names in CHECKS.items()}
    results["image"] = [
        image[name] for image in row["images"]
        for name in ("part_correct", "llm_severity_correct", "yolo_severity_correct")
    ]
    results["contract"] = [not retrieved["missing_at_k"]] if retrieved["required"] else []
    expected, predicted = row["expected"]["findings"], row["predicted"]["findings"]
    results["consistency"] = [
        (code in expected) == (code in predicted) for code in FINDINGS.values()
    ] if expected is not None and predicted is not None else []

    arbiter = row["arbiter"]
    if arbiter["disagreed_with_rules"] is not None:
        results["arbitrate"].append(not arbiter["disagreed_with_rules"])
    if arbiter["outcome"] in {"first_pass", "recovered", "exhausted", "unresolved"}:
        results["arbitrate"].append(arbiter["invalid_attempts"] == arbiter["malformed_attempts"] == 0)
    return results


def transition(results: dict[str, list[bool | None]]) -> dict:
    last_passed = "start"
    for stage in STAGES:
        verdicts = results[stage]
        if False in verdicts:
            return {"status": "failed", "last_passed_stage": last_passed, "first_failed_stage": stage}
        if True in verdicts:
            last_passed = stage
    return {
        "status": "passed_scored_checks" if last_passed != "start" else "unscorable",
        "last_passed_stage": last_passed,
        "first_failed_stage": None,
    }


def render_heatmap(counts: Counter, output: Path) -> None:
    left, top, cell_w, cell_h = 130, 74, 99, 36
    image = Image.new("RGB", (left + cell_w * len(STAGES) + 22, top + cell_h * len(LAST_STAGES) + 28), "#ffffff")
    draw = ImageDraw.Draw(image)
    heading, label = ImageFont.load_default(size=18), ImageFont.load_default(size=13)
    draw.text((14, 11), "First failing stage by last stage passed", fill="#1a2940", font=heading)
    draw.text((14, 39), "Counts of claims", fill="#425671", font=label)
    peak = max(counts.values(), default=1)
    for column, stage in enumerate(STAGES):
        draw.text((left + column * cell_w + cell_w / 2, top - 16), stage.replace("_", " "),
                  font=label, fill="#1a2940", anchor="mm")
    for index, previous in enumerate(LAST_STAGES):
        y = top + index * cell_h
        draw.text((left - 10, y + cell_h / 2), previous.replace("_", " "),
                  font=label, fill="#1a2940", anchor="rm")
        for column, stage in enumerate(STAGES):
            x = left + column * cell_w
            count = counts[previous, stage]
            intensity = count / peak
            color = (int(238 - 177 * intensity), int(244 - 127 * intensity), int(251 - 62 * intensity))
            draw.rectangle((x, y, x + cell_w - 2, y + cell_h - 2), fill=color)
            draw.text((x + cell_w / 2, y + cell_h / 2), str(count), font=label, anchor="mm",
                      fill="#ffffff" if intensity >= 0.63 else "#1a2940")
    image.save(output)


def write_checks(trace_file: Path, out: Path, k: int = 1) -> dict:
    if k < 1:
        raise ValueError("k must be positive.")
    rows, retrieved_rows = [], []
    seen = set()
    with trace_file.open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            record = json.loads(line)
            claim_id = record["claim_id"]
            if claim_id in seen:
                raise ValueError("Expected one trace row for each claim.")
            seen.add(claim_id)
            retrieved = retrieval.evaluate(record, k)
            retrieved_rows.append({"claim_id": claim_id, **retrieved})
            rows.append({"claim_id": claim_id, **transition(stage_results(score(record), retrieved))})
    if not rows:
        raise ValueError("No claims in the trace export.")

    status = Counter(row["status"] for row in rows)
    matrix = Counter((row["last_passed_stage"], row["first_failed_stage"]) for row in rows if row["status"] == "failed")
    metrics = {
        "retrieval": retrieval.summarize(retrieved_rows, k),
        "transitions": {
            "claims": len(rows), "failed": status["failed"], "passed_scored_checks": status["passed_scored_checks"],
            "unscorable": status["unscorable"],
            "matrix": {previous: {stage: matrix[previous, stage] for stage in STAGES} for previous in LAST_STAGES},
        },
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / "retrieval.json").write_text(json.dumps({
        **metrics["retrieval"], "per_claim": retrieved_rows,
    }, indent=2) + "\n", encoding="utf-8")
    (out / "transitions.json").write_text(json.dumps(metrics["transitions"], indent=2) + "\n", encoding="utf-8")
    with (out / "first_failure.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    render_heatmap(matrix, out / "heatmap.png")
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("trace_file", type=Path)
    parser.add_argument("--out", type=Path, help="Defaults to the trace export directory.")
    parser.add_argument("--k", type=int, default=1, help="Maximum rank per facet, default 1.")
    args = parser.parse_args()
    out = args.out or args.trace_file.parent
    summary = write_checks(args.trace_file, out, args.k)
    print(f"Scored retrieval and first-stage failures for {summary['transitions']['claims']} claims in {out}.")


if __name__ == "__main__":
    main()
