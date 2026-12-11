"""Produce the Phase 6 report for a completed trace run without calling a model."""

import argparse
import json
from collections import Counter
from pathlib import Path

from jsonschema import Draft202012Validator
from PIL import Image, ImageDraw, ImageFont

from evals import bootstrap, operations, vision_metrics
from evals.evaluators import retrieval
from evals.evidence_checks import write_checks
from evals.scorecard import accuracy, rate, score, summary, write_scorecard
from vericlaim.config import FRAUD_REVIEW_THRESHOLD

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "results" / "traces"
AUTO_PRECISION_TARGET = 0.95


def _read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _trace_metrics(record: dict, validator: Draft202012Validator) -> dict:
    casestore = record.get("evidence_store")
    label = record.get("label") or {}
    fraud = (casestore or {}).get("fraud") or {}
    value = fraud.get("score")
    observed_score = value if fraud.get("risk_level") not in {None, "unknown"} and isinstance(value, (int, float)) else None
    expected_risk = label.get("fraud_risk")
    return {
        "scorecard": score(record),
        "retrieval": retrieval.evaluate(record),
        "store_valid": validator.is_valid(casestore),
        "fraud_score": observed_score,
        "labelled_fraud": expected_risk == "high" if expected_risk not in {None, "unknown"} else None,
        "scenario_id": label.get("scenario_id"),
    }


def _fraud_metrics(cases: list[dict]) -> dict:
    comparisons = Counter()
    s12 = [item for item in cases if item["scenario_id"] == "S12"]
    for item in cases:
        value, expected = item["fraud_score"], item["labelled_fraud"]
        if value is not None and expected is not None:
            comparisons[expected, value >= FRAUD_REVIEW_THRESHOLD] += 1
    tp, fp = comparisons[True, True], comparisons[False, True]
    tn, fn = comparisons[False, False], comparisons[True, False]
    return {
        "threshold": FRAUD_REVIEW_THRESHOLD,
        "precision": rate(tp, tp + fp), "recall": rate(tp, tp + fn), "f1": rate(2 * tp, 2 * tp + fp + fn),
        "comparison_coverage": rate(tp + fp + tn + fn, len(cases)),
        "confusion_matrix": {"tp": tp, "fp": fp, "tn": tn, "fn": fn},
        "s12_flag_rate": accuracy([item["fraud_score"] >= FRAUD_REVIEW_THRESHOLD
                                   if item["fraud_score"] is not None else None for item in s12]),
    }


def _prevalence(rows: list[dict]) -> dict:
    def wrong_image(row: dict, field: str) -> bool | None:
        observed = [item[field] for item in row["images"] if item[field] is not None]
        return False in observed if observed else None

    return {
        "arbiter-concludes-against-rules": accuracy([row["arbiter"]["disagreed_with_rules"] for row in rows]),
        "arbiter-citations-invalid": accuracy([
            row["arbiter"]["invalid_attempts"] + row["arbiter"]["malformed_attempts"] > 0
            if row["arbiter"]["outcome"] in {"first_pass", "recovered", "exhausted", "unresolved"} else None
            for row in rows
        ]),
        "vision-wrong-part": accuracy([wrong_image(row, "part_correct") for row in rows]),
        "vision-wrong-severity": accuracy([wrong_image(row, "llm_severity_correct") for row in rows]),
    }


def _rate_report(cases: list[dict], run: str) -> dict:
    rows = [case["scorecard"] for case in cases]
    output = summary(rows, run)
    retrieval_rows = [case["retrieval"] for case in cases]
    output["retrieval"] = retrieval.summarize(retrieval_rows)
    for name, field in (("hit_rate_at_k", "hit_at_k"), ("recall_at_k", "recall_at_k"), ("mrr", "reciprocal_rank")):
        samples = [row[field] for row in retrieval_rows if row[field] is not None]
        output["retrieval"][name] = rate(sum(samples), len(samples))
    output["failure_prevalence"] = _prevalence(rows)
    output["fraud_at_threshold"] = _fraud_metrics(cases)
    output["traceability"] = {
        "schema_error_rate": accuracy([not case["store_valid"] for case in cases]),
    }
    return output


def _fraud_examples(cases: list[dict]) -> dict:
    examples = {"false_positives": [], "false_negatives": []}
    for case in cases:
        value, expected = case["fraud_score"], case["labelled_fraud"]
        if value is None or expected is None or (value >= FRAUD_REVIEW_THRESHOLD) == expected:
            continue
        group = "false_negatives" if expected else "false_positives"
        examples[group].append({"claim_id": case["scorecard"]["claim_id"], "score": value,
                                "scenario_id": case["scenario_id"]})
    return examples


def _fraud_plot(cases: list[dict], output: Path) -> None:
    values = [case["fraud_score"] for case in cases if case["fraud_score"] is not None]
    counts = Counter(min(int(value * 10), 9) for value in values)
    image = Image.new("RGB", (720, 390), "#ffffff")
    draw = ImageDraw.Draw(image)
    title, label = ImageFont.load_default(size=19), ImageFont.load_default(size=14)
    draw.text((18, 14), "Fraud score distribution", font=title, fill="#15243a")
    draw.text((18, 43), f"{len(values)} scored claims, {len(cases) - len(values)} unavailable",
              font=label, fill="#4a5c72")
    left, bottom, cell, height = 50, 318, 62, 222
    maximum = max(counts.values(), default=1)
    for index in range(10):
        start, count = left + index * cell, counts[index]
        top = bottom - count * height / maximum
        if count:
            draw.rectangle((start + 3, top, start + cell - 4, bottom), fill="#356fab")
            draw.text((start + cell / 2, top - 9), str(count), font=label, fill="#15243a", anchor="mm")
        draw.text((start, bottom + 14), f"{index / 10:.1f}", font=label, fill="#15243a", anchor="mt")
    draw.text((left + 10 * cell, bottom + 14), "1.0", font=label, fill="#15243a", anchor="mt")
    draw.line((left, bottom, left + 10 * cell, bottom), fill="#4a5c72")
    marker = left + 10 * cell * FRAUD_REVIEW_THRESHOLD
    draw.line((marker, bottom, marker, 76), fill="#922b31", width=2)
    draw.text((marker + 6, 74), f"Threshold {FRAUD_REVIEW_THRESHOLD:.2f}", font=label, fill="#922b31")
    image.save(output)


def _ship_check(automatic: dict) -> dict:
    lower = automatic["ci95"][0] if automatic["ci95"] is not None else None
    conservative = bootstrap.wilson_lower(automatic["numerator"], automatic["denominator"])
    effective_lower = min(lower, conservative) if lower is not None and conservative is not None else None
    return {
        "threshold": AUTO_PRECISION_TARGET,
        "bootstrap_lower": lower, "wilson_lower": conservative, "lower_bound_used": effective_lower,
        "passes": effective_lower >= AUTO_PRECISION_TARGET if effective_lower is not None else None,
    }


def write_report(trace_file: Path, out: Path, context: Path | None = None, official_retrieval: Path | None = None) -> dict:
    # Reuse the standalone writers so their JSON, CSV and plots match their existing entry points.
    scorecard = write_scorecard(trace_file, out, save_metrics=False)
    evidence = write_checks(trace_file, out)
    with trace_file.open(encoding="utf-8") as source:
        records = [json.loads(line) for line in source if line.strip()]
    validator = Draft202012Validator(_read_json(ROOT / "contracts" / "evidence-store.schema.json"))
    cases = [_trace_metrics(record, validator) for record in records]
    run = scorecard["run"]
    report = _rate_report(cases, run)
    bootstrap.add_intervals(report, cases, lambda draw: _rate_report(draw, run))
    report["bootstrap"] = {"resamples": bootstrap.RESAMPLES, "seed": bootstrap.SEED, "unit": "claim"}
    report["automatic_route_ship_check"] = _ship_check(report["stages"]["router"]["automatic_route_precision"])
    report["transitions"] = evidence["transitions"]
    report["fraud_at_threshold"].update(_fraud_examples(cases))
    report["operations"] = operations.summarize(records, out)
    report["context_swap"] = {"source": str(context), **_read_json(context)} if context is not None else None
    report["official_retrieval"] = (
        {"source": str(official_retrieval), **_read_json(official_retrieval)} if official_retrieval is not None else None
    )
    _fraud_plot(cases, out / "fraud_scores.png")
    (out / "metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def _latest_export(root: Path) -> Path | None:
    latest = _latest_artifact(root, "traces.jsonl")
    return latest.parent if latest is not None else None


def _latest_artifact(root: Path, name: str) -> Path | None:
    paths = (path for path in root.glob(f"run-*/{name}") if path.is_file())
    return max(paths, key=lambda path: (path.stat().st_mtime_ns, path.parent.name), default=None)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split")
    parser.add_argument("--run", type=Path, help="Use this run directory instead of the newest completed export.")
    parser.add_argument("--runs", type=Path, default=RUNS, help="Parent directory containing splits' trace runs.")
    parser.add_argument("--out", type=Path, help="Output path. Defaults to results/<split>.")
    parser.add_argument("--phase9", action="store_true", help="Score the recorded one-shot run of a frozen split.")
    args = parser.parse_args()
    split = Path(args.split)
    if not split.parts or split.is_absolute() or ".." in split.parts:
        parser.error("Use a split name relative to the traces directory.")
    if split.parts[0] in {"test", "photo-test"} and not args.phase9:
        parser.error("The frozen test splits are reserved for Phase 9.")
    run = args.run or _latest_export(args.runs / split)
    if run is None or not (run / "traces.jsonl").is_file():
        parser.error(f"No completed export for {args.split}. Run make traces SPLIT={args.split} or select a completed --run.")
    context = _latest_artifact(args.runs / "official", "context_swap.json")
    comparisons = _latest_artifact(args.runs / "official", "retrieval.json")
    out = args.out or args.runs.parent / split
    metrics = write_report(run / "traces.jsonl", out, context, comparisons)
    split_dir = ROOT / "evals" / "splits" / split
    if split.parts[0] in {"photo", "photo-test"} and (split_dir / "labels.json").is_file():
        photos = vision_metrics.rows(run, split_dir)
        vision_metrics.write_report(photos, run, split_dir, out)
    print(f"Phase 6 report: {metrics['claims']} claims in {metrics['run']}")
    print(f"Artifacts: {out}")
    if not metrics["operations"]["fully_priced_model_claims"] and metrics["operations"]["model_claims"]:
        print("Model traces contain no complete prices. The report includes token rankings.")


if __name__ == "__main__":
    main()
