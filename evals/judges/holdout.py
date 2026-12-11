"""Record one independent holdout evaluation and its repeatability check."""

import json
from collections.abc import Callable
from pathlib import Path
from random import Random

from evals.judges.calibration import Verdict, calibrate, observe_all, reviewed_holdout

SEED = 7_106


def validate_once(
    judge: Callable[[dict], Verdict], pairs: list[dict], manifest: dict, labels: list[dict],
    dev_report: dict, out: Path, *,
    model: str, version: str, judge_family: str, pipeline_family: str, jobs: int = 1,
) -> dict:
    judge_key, pipeline_key = judge_family.strip().casefold(), pipeline_family.strip().casefold()
    if not judge_key or not pipeline_key or judge_key == pipeline_key:
        raise ValueError("The holdout requires a judge family distinct from the pipeline.")
    if (dev_report.get("independent") is not True or dev_report.get("split") != "dev" or dev_report.get("model") != model
            or dev_report.get("prompt_version") != version or not dev_report.get("passes_target")):
        raise ValueError("Freeze the model and prompt that cleared judge-dev before opening judge-test.")
    cases = reviewed_holdout(pairs, manifest, labels)
    if len(cases) < 10:
        raise ValueError("The holdout needs at least 10 distinct reviewed pairs.")
    if {pair["expected"] for pair in cases} != {"pass", "fail"}:
        raise ValueError("Judge test needs reviewed Pass and Fail pairs.")

    out.parent.mkdir(parents=True, exist_ok=True)
    # Reserve this artifact before the first call. An interrupted attempt remains recorded.
    with out.open("x", encoding="utf-8") as output:
        output.write(json.dumps({"status": "started", "model": model, "prompt_version": version}) + "\n")
        output.flush()
        report = calibrate(judge, cases, version=version, model=model, split="test", jobs=jobs)
        original = {row["pair_id"]: row["answer"] for row in report["results"]}
        repeats = []
        selection = Random(SEED).sample(cases, 10)
        repeated = observe_all(judge, [pair for pair in selection for _ in range(4)], jobs)
        for index, pair in enumerate(selection):
            answers = [original[pair["pair_id"]], *[row["answer"] for row in repeated[index * 4:index * 4 + 4]]]
            repeats.append({"pair_id": pair["pair_id"], "answers": answers,
                            "flipped": len({answer for answer in answers if answer is not None}) > 1})
        report.update(status="complete", independent=True, judge_family=judge_family,
                      pipeline_family=pipeline_family, stability={"seed": SEED, "repeats": repeats},
                      guidance=dev_report.get("guidance", ""), benchmark_sha256=dev_report.get("benchmark_sha256"))
        output.seek(0)
        json.dump(report, output, indent=2)
        output.write("\n")
        output.truncate()
    return report
