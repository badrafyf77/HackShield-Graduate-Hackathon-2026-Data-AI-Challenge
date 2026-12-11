"""Compute the corrected citation-support rate from saved independent judge results."""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from random import Random

from evals.bootstrap import RESAMPLES, percentile

SEED = 7_107
BINARY = {"pass", "fail"}


def _sample_by_claim(rows: list[dict]) -> list[list[dict]]:
    claims = defaultdict(list)
    for row in rows:
        claims[row["claim_id"]].append(row)
    return list(claims.values())


def _performance(rows: list[dict]) -> tuple[float | None, float | None]:
    positives = [row for row in rows if row["expected"] == "pass"]
    negatives = [row for row in rows if row["expected"] == "fail"]
    sensitivity = sum(row["answer"] == "pass" for row in positives) / len(positives) if positives else None
    specificity = sum(row["answer"] == "fail" for row in negatives) / len(negatives) if negatives else None
    return sensitivity, specificity


def _correct(raw: float, tpr: float | None, tnr: float | None) -> float | None:
    if tpr is None or tnr is None or tpr + tnr <= 1:
        return None
    return max(0.0, min(1.0, (raw + tnr - 1) / (tpr + tnr - 1)))


def _compatible(validation: dict, predictions: dict) -> bool:
    model, prompt = validation.get("model"), validation.get("prompt_version")
    judge, pipeline = validation.get("judge_family"), validation.get("pipeline_family")
    return (
        validation.get("status") == "complete"
        and validation.get("split") == "test"
        and validation.get("independent") is True
        and isinstance(judge, str) and isinstance(pipeline, str)
        and bool(judge.strip()) and bool(pipeline.strip())
        and judge.strip().casefold() != pipeline.strip().casefold()
        and bool(model) and predictions.get("model") == model
        and bool(prompt) and predictions.get("prompt_version") == prompt
    )


def measure(validation: dict, predictions: dict, *, seed: int = SEED, resamples: int = RESAMPLES) -> dict:
    if not _compatible(validation, predictions):
        raise ValueError("Need independent judge-test validation with the same pinned model and prompt.")
    heldout, evaluated = validation["results"], predictions["results"]
    if resamples < 1 or not heldout or not evaluated:
        raise ValueError("Need a positive sample count, held-out validation, and evaluated claims.")
    if any(row.get("expected") not in BINARY or row.get("answer") not in BINARY for row in heldout):
        raise ValueError("Held-out validation needs binary references and predictions for every pair.")
    if any(row.get("answer") not in BINARY for row in evaluated):
        raise ValueError("Corrected prevalence needs a binary judgment for each eligible claim.")
    if len({row["claim_id"] for row in evaluated}) != len(evaluated):
        raise ValueError("Provide one judgment per eligible claim.")

    observed = sum(row["answer"] == "pass" for row in evaluated) / len(evaluated)
    sensitivity, specificity = _performance(heldout)
    estimate = _correct(observed, sensitivity, specificity)
    intervals = []
    if estimate is not None:
        random = Random(seed)
        groups = _sample_by_claim(heldout)
        for _ in range(resamples):
            claims = random.choices(evaluated, k=len(evaluated))
            sample = [row for group in random.choices(groups, k=len(groups)) for row in group]
            raw = sum(row["answer"] == "pass" for row in claims) / len(claims)
            draw = _correct(raw, *_performance(sample))
            if draw is not None:
                intervals.append(draw)
    intervals.sort()
    repeats = (validation.get("stability") or {}).get("repeats", [])
    return {
        "split": predictions.get("split"), "run": predictions.get("run"), "model": predictions["model"],
        "prompt_version": predictions["prompt_version"], "claims": len(evaluated),
        "raw_pass_rate": observed, "correction": "Rogan–Gladen", "corrected_support_rate": estimate,
        "ci95": [percentile(intervals, .025), percentile(intervals, .975)] if intervals else None,
        "sensitivity": sensitivity, "specificity": specificity, "valid_resamples": len(intervals),
        "resamples": resamples, "seed": seed, "coverage": predictions.get("coverage"),
        "holdout": {"pairs": len(heldout), "stability_pairs": len(repeats),
                    "flips": [item["pair_id"] for item in repeats if item["flipped"]],
                    "incomplete": [item["pair_id"] for item in repeats if None in item["answers"]]},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split")
    parser.add_argument("--validation", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--phase9", action="store_true", help="Measure a frozen split after its one-shot run.")
    args = parser.parse_args()
    if args.split in {"test", "photo-test"} and not args.phase9:
        parser.error("The pipeline holdouts are reserved for Phase 9.")
    try:
        predictions = json.loads(args.predictions.read_text(encoding="utf-8"))
        if predictions.get("split") != args.split:
            parser.error("The saved predictions must belong to the requested split.")
        validation = json.loads(args.validation.read_text(encoding="utf-8"))
        report = measure(validation, predictions)
    except (FileNotFoundError, KeyError, ValueError) as error:
        parser.error(str(error))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
