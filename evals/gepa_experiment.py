"""Tune three typed stage prompts using only the photo-backed development cohort."""

import argparse
import hashlib
import json
import subprocess
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from random import Random
from tempfile import mkdtemp

import dspy
from dspy.utils.exceptions import DSPyError
from pydantic import ValidationError

from evals.ablation import attachment_path
from evals.context_swap import modal_lm
from evals.evaluators import vision_part, vision_severity
from evals.golden.run import ROOT, read_json, write_json
from evals.judges.run import kimi_lm
from evals.scorecard import canonical_parts
from evals.vision_metrics import image_observations
from vericlaim.agents.arbiter import Arbitrate, Judgment, citation_problems
from vericlaim.agents.document import EstimateExtraction, ExtractRepairEstimate, _estimate_evidence, _read_text
from vericlaim.agents.image_input import _read_image
from vericlaim.agents.vision import DamageDescription, DescribeDamage
from vericlaim.intake import Attachment
from vericlaim.schemas import EvidenceStore

DEV = ROOT / "evals/splits/photo/dev"
BASELINE_TRACE = ROOT / "results/traces/ablations/run-2_z3pnyo/baseline/traces.jsonl"
REPORT = ROOT / "results/dev/gepa-experiment.json"
SEED = 8_701
SIGNATURES = {"estimate": ExtractRepairEstimate, "vision": DescribeDamage, "arbiter": Arbitrate}


class StagePrompt(dspy.Module):
    def __init__(self, signature):
        super().__init__()
        self.predict = dspy.Predict(signature)

    def forward(self, **inputs):
        return self.predict(**inputs)


def split_claims(labels: list[dict]) -> dict[str, list[str]]:
    by_scenario = defaultdict(list)
    for row in sorted(labels, key=lambda item: item["claim_id"]):
        by_scenario[row["scenario_id"]].append(row["claim_id"])
    ids = [row["claim_id"] for row in labels]
    if len(ids) != 60 or len(set(ids)) != 60:
        raise ValueError("The experiment requires the 60 distinct photo development claims.")
    rng = Random(SEED)
    validation, remainder = [], []
    for scenario in sorted(by_scenario):
        cases = by_scenario[scenario]
        rng.shuffle(cases)
        validation.append(cases[0])
        remainder.extend(cases[1:])
    rng.shuffle(remainder)
    extra = 20 - len(validation)
    validation.extend(remainder[:extra])
    train = remainder[extra:]
    return {"train": train[:30], "selection": train[30:], "validation": sorted(validation)}


def load_inputs(trace_file: Path = BASELINE_TRACE) -> tuple[dict, dict, dict]:
    claims = {row["claim_id"]: row for row in read_json(DEV / "claims.json")}
    labels = {row["claim_id"]: row for row in read_json(DEV / "labels.json")}
    if {"test", "photo-test"} & set(trace_file.resolve().parts):
        raise ValueError("GEPA uses the photo development baseline only.")
    with trace_file.open(encoding="utf-8") as file:
        traces = {row["claim_id"]: row for row in map(json.loads, file)}
    if set(claims) != set(labels) or set(claims) != set(traces) or any(
        traces[key]["claim"] != claims[key] or traces[key]["label"] != labels[key] for key in claims
    ):
        raise ValueError("The saved live baseline and photo development cohort do not match.")
    return claims, labels, traces


def estimate_example(claim: dict, label: dict) -> dspy.Example | None:
    expected = label.get("estimate")
    if expected is None:
        return None
    (reference,) = [name for name in claim["attachments"] if name.startswith("files/") and
                    name.endswith(("/estimate.txt", "/estimate.pdf"))]
    attachment = Attachment(kind="pdf", path=attachment_path(DEV, reference), source_ref=reference)
    return dspy.Example(case_id=claim["claim_id"], text=_read_text(attachment), truth=expected).with_inputs("text")


def vision_example(claim: dict, label: dict) -> dspy.Example | None:
    eligible = [(path, truth) for path, truth, _ in image_observations(claim, label, [])
                if truth.get("source") in {"synthetic_svg", "vehide_test_photo"}]
    if not eligible:
        return None
    # Score one image per claim so claims with several attachments do not dominate.
    path, truth = next(((path, truth) for path, truth in eligible if truth["source"] == "vehide_test_photo"), eligible[0])
    pixels = _read_image(attachment_path(DEV, path), encode_raster=True)
    return dspy.Example(case_id=claim["claim_id"], image=dspy.Image(pixels), truth=truth).with_inputs("image")


def arbiter_example(claim: dict, label: dict, trace: dict) -> dspy.Example | None:
    if any("invalid_input" in event.get("errors", []) for event in trace["trace"] if event["node"] == "intake"):
        return None
    payload = EvidenceStore.model_validate(trace["evidence_store"]).model_dump(mode="json")
    payload["claim_id"] = "claim"
    for item in payload["evidences"]:
        item.pop("source_ref", None)
        if item["source_type"] == "image":
            item["attributes"].pop("mask_path", None)
    serialized = EvidenceStore.model_validate(payload).model_dump_json()
    return dspy.Example(case_id=claim["claim_id"], evidence_store=serialized, feedback="",
                        truth=label["decision"]).with_inputs("evidence_store", "feedback")


def estimate_checks(example, prediction) -> dict:
    value = EstimateExtraction.model_validate(prediction.estimate)
    attachment = Attachment(kind="pdf", path=Path("estimate.txt"), source_ref="estimate.txt")
    grounded = _estimate_evidence(value, attachment, example.text)
    items = {item.evidence_id: item.attributes for item in grounded.evidences}
    return {
        "amount": items.get("ev-pdf-estimate-amount", {}).get("amount_eur") == example.truth["amount_eur"],
        "date": items.get("ev-pdf-estimate-date", {}).get("estimate_date") == example.truth["estimate_date"],
        "parts": canonical_parts(items.get("ev-pdf-damaged-parts", {}).get("parts", []))
        == canonical_parts(example.truth["parts"]),
        "grounding": not grounded.errors,
    }


def vision_checks(example, prediction) -> dict:
    damage = DamageDescription.model_validate(prediction.damage)
    attrs = {**damage.model_dump(mode="json"), "analysis": "vision"}
    return {
        "part": vision_part.evaluate(example.truth["part"], attrs) is True,
        "severity": vision_severity.evaluate(example.truth["severity"], attrs)["llm"] is True,
        "photo_flag": damage.is_photograph == (example.truth["source"] == "vehide_test_photo"),
    }


def arbiter_checks(example, prediction) -> tuple[dict, list[str]]:
    judgment = Judgment.model_validate(prediction.judgment)
    problems = citation_problems(judgment, EvidenceStore.model_validate_json(example.evidence_store))
    return {"decision": judgment.decision == example.truth, "grounding": not problems}, problems


FIELDS = {
    "estimate": ("amount", "date", "parts", "grounding"),
    "vision": ("part", "severity", "photo_flag"),
    "arbiter": ("decision", "grounding"),
}


def evaluate(stage: str, example, prediction) -> dict:
    notes = []
    try:
        if stage == "estimate":
            checks = estimate_checks(example, prediction)
            if not checks["grounding"]:
                notes.append("Copy quotes from accepted source lines. Do not choose a subtotal or pre-tax amount.")
            notes.extend(f"Expected {field}: {example.truth[reference]}." for field, reference in
                         (("amount", "amount_eur"), ("date", "estimate_date"), ("parts", "parts")) if not checks[field])
        elif stage == "vision":
            checks = vision_checks(example, prediction)
            if not checks["part"]:
                notes.append(f"The labelled part is {example.truth['part']}.")
            if not checks["severity"]:
                notes.append(f"The labelled severity is {example.truth['severity']}.")
            if not checks["photo_flag"]:
                notes.append(f"The source type is {example.truth['source']}.")
        else:
            checks, notes = arbiter_checks(example, prediction)
            if not checks["decision"]:
                notes.append(f"The expected decision is {example.truth}.")
    except (AttributeError, ValidationError, TypeError, ValueError):
        checks = dict.fromkeys(FIELDS[stage], False)
        notes = ["Return the required typed fields in the expected format."]
    score = sum(checks.values()) / len(checks)
    if stage == "arbiter" or (stage == "estimate" and not checks["grounding"]):
        score = float(all(checks.values())) if stage == "arbiter" else score / 2
    misses = [name for name, passed in checks.items() if not passed]
    return {"case_id": example.case_id, "score": score, "checks": checks, "exact": all(checks.values()),
            "feedback": " ".join([f"Failed: {', '.join(misses)}." if misses else "All checks passed.", *notes])}


def make_metric(stage: str):
    def metric(gold, pred, _trace=None, _pred_name=None, _pred_trace=None):
        row = evaluate(stage, gold, pred)
        return dspy.Prediction(score=row["score"], feedback=row["feedback"])

    return metric


def summarize(rows: list[dict]) -> dict:
    count = len(rows)
    fields = list(rows[0]["checks"])
    return {"score": sum(row["score"] for row in rows) / count, "total": count,
            "exact": sum(row["exact"] for row in rows),
            "checks_passed": {key: sum(row["checks"][key] for row in rows) for key in fields}}


def holdback(stage: str, candidate: StagePrompt, rows: list, lm: dspy.LM, jobs: int) -> list[dict]:
    def predict(row):
        with dspy.context(lm=lm, adapter=dspy.JSONAdapter()):
            try:
                output = candidate(**row.inputs())
            except (DSPyError, TimeoutError, ValidationError):
                output = None
            return evaluate(stage, row, output)

    with ThreadPoolExecutor(max_workers=jobs) as pool:
        return list(pool.map(predict, rows))


def stage_examples(stage: str, claims: dict, labels: dict, traces: dict) -> dict:
    split = split_claims(list(labels.values()))
    maker = {"estimate": estimate_example, "vision": vision_example, "arbiter": arbiter_example}[stage]
    rows = {}
    for part, ids in split.items():
        examples = []
        for key in ids:
            example = (maker(claims[key], labels[key], traces[key]) if stage == "arbiter"
                       else maker(claims[key], labels[key]))
            if example is not None:
                examples.append(example)
        rows[part] = examples
    return rows


def distinct_validation_ids(examples: dict) -> set[str]:
    """Exclude byte-identical stage inputs seen during optimization or repeated in validation."""
    seen = set()
    kept = set()
    for part in ("train", "selection", "validation"):
        for row in examples[part]:
            values = {key: value.url if isinstance(value, dspy.Image) else value
                      for key, value in row.inputs().items()}
            fingerprint = hashlib.sha256(json.dumps(values, sort_keys=True).encode()).digest()
            if part == "validation" and fingerprint not in seen:
                kept.add(row.case_id)
            seen.add(fingerprint)
    return kept


def audit_validation(report: dict, trace_file: Path) -> dict:
    claims, labels, traces = load_inputs(trace_file)
    for stage, result in report["stages"].items():
        if "outer_validation" not in result:
            continue
        inputs = stage_examples(stage, claims, labels, traces)
        distinct_ids = distinct_validation_ids(inputs)
        paired = result["outer_validation"]["paired_cases"]
        rows = [row for row in paired if row["zero_shot"]["case_id"] in distinct_ids]
        result["distinct_input_validation"] = {
            "excluded_repeated_inputs": len(paired) - len(rows),
            "zero_shot": summarize([row["zero_shot"] for row in rows]) if rows else None,
            "optimized": summarize([row["optimized"] for row in rows]) if rows else None,
        }
    return report


def stage_run(stage: str, directory: Path, jobs: int, trace_file: Path = BASELINE_TRACE) -> None:
    rows = stage_examples(stage, *load_inputs(trace_file))
    model = modal_lm()
    reflection = (model if stage == "vision" else kimi_lm()).copy(temperature=1.0)
    baseline = StagePrompt(SIGNATURES[stage])
    metric = make_metric(stage)
    optimizer = dspy.GEPA(metric=metric, auto="light", reflection_lm=reflection, num_threads=jobs,
                          track_stats=True, add_format_failure_as_feedback=True, seed=SEED,
                          log_dir=str(directory / f"{stage}-optimizer"))
    print(f"{stage}: train={len(rows['train'])}, selection={len(rows['selection'])}, outer={len(rows['validation'])}",
          flush=True)
    # Reuse exact requests inside GEPA. Outer validation uses the original uncached model.
    dspy.configure_cache(enable_disk_cache=False, enable_memory_cache=True)
    with dspy.context(lm=model.copy(cache=True), adapter=dspy.JSONAdapter()):
        improved = optimizer.compile(baseline, trainset=rows["train"], valset=rows["selection"])
    instruction_changed = improved.predict.signature.instructions != baseline.predict.signature.instructions
    before = holdback(stage, baseline, rows["validation"], model, jobs)
    after = holdback(stage, improved, rows["validation"], model, jobs) if instruction_changed else before
    scores = summarize(before), summarize(after)
    details = improved.detailed_results
    better = instruction_changed and scores[1]["score"] > scores[0]["score"]
    check_regressions = [key for key, count in scores[0]["checks_passed"].items()
                         if scores[1]["checks_passed"][key] < count]
    if better:
        # Save only the predictor state. There is no serialized endpoint or key in runtime context.
        improved.predict.save(directory / f"{stage}-candidate.json")
    report = {
        "stage": stage, "status": "candidate" if better else "retain_zero_shot",
        "reflection_model": reflection.model, "inference_model": model.model,
        "metric_call_budget": optimizer.max_metric_calls, "metric_calls": details.total_metric_calls,
        "evaluated_candidates": len(details.val_aggregate_scores),
        "instruction_changed": instruction_changed, "regressed_checks": check_regressions,
        "split_case_ids": {name: [row.case_id for row in group] for name, group in rows.items()},
        "selection_scores": details.val_aggregate_scores,
        "outer_validation": {"zero_shot": scores[0], "optimized": scores[1],
                             "paired_cases": [{"zero_shot": a, "optimized": b} for a, b in zip(before, after, strict=True)]},
    }
    write_json(directory / f"{stage}.json", report)
    print(f"{stage}: {report['status']} {scores[0]['score']:.3f} → {scores[1]['score']:.3f}", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, choices=range(1, 9), default=4)
    parser.add_argument("--output", type=Path, default=ROOT / "results/traces/gepa")
    parser.add_argument("--trace", type=Path, default=BASELINE_TRACE, help="Matched live photo development trace export.")
    parser.add_argument("--audit", type=Path, help="Recheck exact input overlap from a saved experiment, without model calls.")
    parser.add_argument("--stage", choices=SIGNATURES, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.audit:
        path = args.audit / "report.json"
        report = audit_validation(read_json(path), args.trace)
        write_json(path, report)
        write_json(REPORT, report)
        return 0
    if args.stage:
        stage_run(args.stage, args.output, args.jobs, args.trace)
        return 0
    args.output.mkdir(parents=True, exist_ok=True)
    directory = Path(mkdtemp(prefix="run-", dir=args.output)).resolve()

    def launch(stage):
        with (directory / f"{stage}.log").open("w", encoding="utf-8") as log:
            return subprocess.run([sys.executable, "-m", "evals.gepa_experiment", "--stage", stage, "--output",
                                   str(directory), "--jobs", str(args.jobs), "--trace", str(args.trace.resolve())],
                                  stdout=log, stderr=subprocess.STDOUT).returncode

    print(f"GEPA experiment {directory}", flush=True)
    with ThreadPoolExecutor(max_workers=len(SIGNATURES)) as pool:
        codes = list(pool.map(launch, SIGNATURES))
    stages = {stage: read_json(directory / f"{stage}.json") if code == 0 else
              {"status": "failed", "log": str(directory / f"{stage}.log")}
              for stage, code in zip(SIGNATURES, codes, strict=True)}
    experiment = directory.relative_to(ROOT) if directory.is_relative_to(ROOT) else directory
    summary = {"experiment": experiment.as_posix(), "seed": SEED, "budget": "light",
               "train_claims": 40, "untouched_validation_claims": 20, "stages": stages}
    summary = audit_validation(summary, args.trace)
    write_json(directory / "report.json", summary)
    write_json(REPORT, summary)
    print(f"GEPA result {REPORT}", flush=True)
    return int(any(codes))


if __name__ == "__main__":
    raise SystemExit(main())
