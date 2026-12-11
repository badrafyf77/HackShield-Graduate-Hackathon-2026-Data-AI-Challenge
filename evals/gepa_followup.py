"""Optimize the two non-ceiling stages and compare them on fresh development inputs."""

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory

import dspy
from dspy.utils.exceptions import DSPyError
from pydantic import ValidationError

from evals.ablation import SCHEMA, attachment_path, members, stage_batch
from evals.context_swap import modal_lm
from evals.gepa_experiment import BASELINE_TRACE, DEV, SIGNATURES, StagePrompt, arbiter_example, evaluate, load_inputs, summarize
from evals.gepa_golden import candidate_instructions
from evals.golden.run import ROOT, read_json, write_json
from evals.judges.run import kimi_lm
from evals.traces import export
from evals.vision_metrics import image_observations
from vericlaim.agents.arbiter import Arbitrate, Judgment, citation_index
from vericlaim.agents.image_input import _read_image
from vericlaim.schemas import EvidenceStore

SEED = 2_846_751
DEFAULT = ROOT / "results/traces/gepa" / f"followup-{SEED}"
PHOTO_BANK = ROOT / "data/vehide/photo_bank/bank.json"
PRIOR_ARBITER = ROOT / "results/traces/gepa/run-pl__mpd_/arbiter-candidate.json"


def prepare(directory: Path, seed: int = SEED) -> Path:
    output = directory / "cohort"
    dev = output / "dev"
    if not dev.exists():
        subprocess.run([sys.executable, str(ROOT / "evals/generator/generate.py"), "dev", "--dev-seed", str(seed),
                        "--output", str(output), "--photo-bank", str(PHOTO_BANK)], check=True)
    if not (dev / "labels.json").is_file():
        raise ValueError("The fresh development cohort is incomplete.")
    return dev


def capture_fresh(directory: Path, seed: int = SEED) -> Path:
    dev = prepare(directory, seed)
    target = directory / "fresh-baseline"
    trace = target / "traces.jsonl"
    if trace.is_file():
        return trace
    claims, policies, _ = members(dev)
    jobs = 4
    with TemporaryDirectory(prefix="gepa-fresh-dev-") as tmp:
        root = Path(tmp)

        def capture(index):
            batch = root / f"batch-{index}"
            output = root / f"out-{index}"
            stage_batch(dev, batch, claims[index::jobs], policies)
            with (directory / f"capture-{index}.log").open("w", encoding="utf-8") as log:
                subprocess.run([sys.executable, "-m", "vericlaim", str(batch), "--dataset-root", str(batch),
                                "--contract", str(batch / "contract.md"), "--schema", str(SCHEMA),
                                "--output", str(output), "--mode", "api", "--llm-agents"],
                               stdout=log, stderr=subprocess.STDOUT, check=True)
            source, = output.glob("run-*")
            return sorted(source.iterdir())

        with ThreadPoolExecutor(max_workers=jobs) as pool:
            paths = [case for shard in pool.map(capture, range(jobs)) for case in shard]
        if len(paths) != len(claims) or {case.name for case in paths} != {row["claim_id"] for row in claims}:
            raise ValueError("The fresh trace capture did not complete every claim.")
        target.mkdir()
        for case in paths:
            shutil.move(case, target / case.name)
    export(target, dev)
    return trace


def row_fingerprint(row) -> str:
    values = {key: value.url if isinstance(value, dspy.Image) else value for key, value in row.inputs().items()}
    return hashlib.sha256(json.dumps(values, sort_keys=True).encode()).hexdigest()


def unique_rows(rows, seen=None):
    seen = set() if seen is None else seen
    picked = []
    for row in rows:
        digest = row_fingerprint(row)
        if digest not in seen:
            picked.append(row)
            seen.add(digest)
    return picked


def label_case(row, label):
    return row.copy(scenario=label["scenario_id"], required_citations=label.get("required_citations", []))


def bank_example(photo):
    pixels = _read_image(PHOTO_BANK.parent / photo["file"], encode_raster=True)
    return dspy.Example(case_id=photo["source_id"], image=dspy.Image(pixels), truth={
        "source": "vehide_test_photo", "part": photo["zone"], "severity": photo["severity"],
    }).with_inputs("image")


def generated_vision(root, claim, label):
    drawing = next(((path, truth) for path, truth, _ in image_observations(claim, label, [])
                    if truth["source"] == "synthetic_svg"), None)
    if drawing is None:
        return None
    path, truth = drawing
    pixels = _read_image(attachment_path(root, path), encode_raster=True)
    return dspy.Example(case_id=claim["claim_id"], truth=truth, image=dspy.Image(pixels)).with_inputs("image")


def choose_photos(photos, count):
    """Take one photo from each available damage zone before reusing a zone."""
    available = list(photos)
    Random(SEED).shuffle(available)
    chosen, zones = [], set()
    for photo in available:
        if photo["zone"] not in zones:
            chosen.append(photo)
            zones.add(photo["zone"])
        if len(chosen) == count:
            return chosen
    return [*chosen, *(photo for photo in available if photo not in chosen)][:count]


def new_vision_data(directory: Path, claims: dict, labels: dict) -> dict:
    photo_ids_seen = {image.get("source_id") for label in labels.values()
                      for image in label["image_observations"] if image["source"] == "vehide_test_photo"}
    bank = read_json(PHOTO_BANK)
    if any(photo["partition"] != "dev" or photo["redacted"] is not True for photo in bank):
        raise ValueError("Vision GEPA only accepts the committed redacted development photo bank.")
    if len({photo["source_id"] for photo in bank}) != len(bank):
        raise ValueError("The development photo bank contains repeated source IDs.")
    test_photos = choose_photos([photo for photo in bank if photo["source_id"] not in photo_ids_seen], 6)
    if len(test_photos) != 6:
        raise ValueError("The demonstration requires six development photos unseen by the prior experiment.")
    reserved = {photo["source_id"] for photo in test_photos}
    available = [photo for photo in bank if photo["source_id"] not in reserved]
    selection_photos = choose_photos(available, 3)
    train_photos = [photo for photo in available if photo not in selection_photos]
    seen = set()
    # Use canonical bank files only, so an encoded variant of a photo cannot straddle splits.
    train = unique_rows([bank_example(photo) for photo in train_photos], seen)
    selection = unique_rows([bank_example(photo) for photo in selection_photos], seen)
    drawings = unique_rows([row for key in sorted(claims)
                            if (row := generated_vision(DEV, claims[key], labels[key])) is not None], seen)
    Random(SEED).shuffle(drawings)
    dev = prepare(directory)
    fresh_claims, _, fresh_labels = members(dev)
    by_id = {row["claim_id"]: row for row in fresh_labels}
    fresh = [row for claim in sorted(fresh_claims, key=lambda x: x["claim_id"])
             if (row := generated_vision(dev, claim, by_id[claim["claim_id"]])) is not None]
    final = unique_rows([*(bank_example(photo) for photo in test_photos), *fresh], seen)
    if sum(row.truth["source"] == "vehide_test_photo" for row in final) != len(test_photos):
        raise ValueError("A reserved photo duplicates an optimisation image.")
    return {"train": [*train, *drawings[8:]], "selection": [*selection, *drawings[:8]], "validation": final}


def arbiter_data(claims, labels, traces) -> dict:
    grouped = {}
    for key in sorted(claims):
        if row := arbiter_example(claims[key], labels[key], traces[key]):
            grouped.setdefault(labels[key]["scenario_id"], []).append(label_case(row, labels[key]))
    rng = Random(SEED)
    train, selection = [], []
    for rows in grouped.values():
        rng.shuffle(rows)
        selection.append(rows[0])
        train.extend(rows[1:])
    return {"train": train, "selection": selection}


def fresh_arbiter_data(directory: Path, previous: dict, seed: int = SEED) -> list:
    trace_path = capture_fresh(directory, seed)
    cases = [json.loads(line) for line in trace_path.read_text(encoding="utf-8").splitlines()]
    fresh = [label_case(row, record["label"]) for record in cases
             if (row := arbiter_example(record["claim"], record["label"], record)) is not None]
    seen = {row_fingerprint(row) for group in previous.values() for row in group}
    return unique_rows(fresh, seen)


def scored(stage, example, prediction):
    result = evaluate(stage, example, prediction)
    if stage == "vision":
        fields = result["checks"]
        result["score"] = (fields["part"] + fields["severity"]) / 2 if fields["photo_flag"] else 0
        return result
    required = set(example.required_citations)
    store = EvidenceStore.model_validate_json(example.evidence_store)
    by_id = citation_index(store.evidences)
    matched = set()
    if prediction is not None and result["checks"]["grounding"]:
        for ground in Judgment.model_validate(prediction.judgment).grounds:
            evidence = by_id.get(ground.citation)
            if evidence and evidence.source_type == "contract":
                matched.add(evidence.attributes.get("clause_id"))
    missing = required - matched
    result["checks"]["required_citations"] = not missing
    result["exact"] = all(result["checks"].values())
    if missing:
        result["score"] *= 0.5
        result["feedback"] += f" Missing labelled policy clauses: {', '.join(sorted(missing))}."
    return result


def evaluate_program(stage, program, rows, model, jobs):
    def evaluate_row(row):
        with dspy.context(lm=model, adapter=dspy.JSONAdapter()):
            try:
                prediction = program(**row.inputs())
            except (DSPyError, TimeoutError, ValidationError):
                prediction = None
            result = scored(stage, row, prediction)
            result["source"] = row.truth["source"] if stage == "vision" else row.scenario
            return result

    with ThreadPoolExecutor(max_workers=jobs) as pool:
        return list(pool.map(evaluate_row, rows))


def optimize(stage: str, directory: Path, jobs: int, budget: int,
             baseline_trace: Path = BASELINE_TRACE, prior: Path = PRIOR_ARBITER) -> None:
    claims, labels, traces = load_inputs(baseline_trace)
    data = new_vision_data(directory, claims, labels) if stage == "vision" else arbiter_data(claims, labels, traces)
    model = modal_lm()
    reflection = (model if stage == "vision" else kimi_lm()).copy(temperature=1.0)
    baseline = StagePrompt(SIGNATURES[stage])
    seed_program = baseline
    if stage == "arbiter" and prior.is_file():
        instruction = candidate_instructions(prior, "arbiter")
        seed_program = StagePrompt(Arbitrate.with_instructions(instruction))

    def metric(gold, pred, _trace=None, _pred_name=None, _pred_trace=None):
        grade = scored(stage, gold, pred)
        return dspy.Prediction(score=grade["score"], feedback=grade["feedback"])

    optimiser = dspy.GEPA(metric=metric, max_metric_calls=budget, reflection_lm=reflection, num_threads=jobs,
                          track_stats=True, add_format_failure_as_feedback=True, use_merge=False, seed=SEED,
                          log_dir=str(directory / f"{stage}-optimizer"))
    print(f"{stage}: {len(data['train'])} train + {len(data['selection'])} selection cases", flush=True)
    dspy.configure_cache(enable_disk_cache=False, enable_memory_cache=True)
    with dspy.context(lm=model.copy(cache=True), adapter=dspy.JSONAdapter()):
        candidate = optimiser.compile(seed_program, trainset=data["train"], valset=data["selection"])
    if stage == "arbiter":
        data["validation"] = fresh_arbiter_data(directory, data)
    held = data["validation"]
    if not held:
        raise ValueError("No distinct fresh development validation inputs.")
    programs = {"zero_shot": baseline}
    if seed_program is not baseline:
        programs["previous_candidate"] = seed_program
    programs["optimized"] = candidate
    unique_responses, outputs = {}, {}
    for name, program in programs.items():
        instructions = program.predict.signature.instructions
        if instructions not in unique_responses:
            unique_responses[instructions] = evaluate_program(stage, program, held, model, jobs)
        outputs[name] = unique_responses[instructions]
    metrics = {name: summarize(rows) for name, rows in outputs.items()}
    details = candidate.detailed_results
    result = {"stage": stage, "inference_model": model.model, "reflection_model": reflection.model,
              "budget": budget, "metric_calls": details.total_metric_calls,
              "evaluated_candidates": len(details.val_aggregate_scores), "selection_scores": details.val_aggregate_scores,
              "cohort_source_counts": {phase: dict(Counter(
                  row.truth["source"] if stage == "vision" else row.scenario for row in rows))
                  for phase, rows in data.items()},
              "split_case_ids": {phase: [row.case_id for row in rows] for phase, rows in data.items()},
              "validation": metrics, "validation_cases": outputs}
    if stage == "vision":
        result["validation_by_source"] = {name: {source: summarize([r for r in rows if r["source"] == source])
                                                for source in sorted({r["source"] for r in rows})}
                                          for name, rows in outputs.items()}
    best = max(metrics, key=lambda name: metrics[name]["score"])
    result["best_validation_arm"] = best
    if best != "zero_shot":
        programs[best].predict.save(directory / f"{stage}-candidate.json")
    write_json(directory / f"{stage}.json", result)
    print(stage, {arm: data["score"] for arm, data in metrics.items()}, flush=True)


def confirm_arbiter(directory: Path, jobs: int, baseline_trace: Path) -> None:
    """Test the saved candidate once on a second development seed."""
    confirm = directory / "arbiter-confirmation"
    confirm.mkdir(exist_ok=True)
    candidate = directory / "arbiter-candidate.json"
    digest = hashlib.sha256(candidate.read_bytes()).hexdigest()
    instructions = candidate_instructions(candidate, "arbiter")
    previous = arbiter_data(*load_inputs(baseline_trace))
    previous["validation"] = fresh_arbiter_data(directory, previous)
    rows = fresh_arbiter_data(confirm, previous, SEED + 1)
    model = modal_lm()
    validation = {
        "zero_shot": evaluate_program("arbiter", StagePrompt(Arbitrate), rows, model, jobs),
        "optimized": evaluate_program("arbiter", StagePrompt(Arbitrate.with_instructions(instructions)), rows, model, jobs),
    }
    metrics = {name: summarize(graded) for name, graded in validation.items()}
    write_json(confirm / "arbiter.json", {
        "fresh_synthetic_claims": 60,
        "dev_seed": SEED + 1,
        "candidate_sha256": digest,
        "scenario_counts": dict(Counter(row.scenario for row in rows)),
        "validation": metrics,
        "validation_cases": validation,
    })
    print(metrics, flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("capture", "vision", "arbiter", "confirm-arbiter"))
    parser.add_argument("--directory", type=Path, default=DEFAULT)
    parser.add_argument("--jobs", type=int, choices=range(1, 9), default=6)
    parser.add_argument("--budget", type=int, default=600)
    parser.add_argument("--baseline-trace", type=Path, default=BASELINE_TRACE)
    parser.add_argument("--prior-arbiter", type=Path, default=PRIOR_ARBITER)
    args = parser.parse_args()
    args.directory.mkdir(parents=True, exist_ok=True)
    if args.action == "capture":
        print(capture_fresh(args.directory))
    elif args.action == "confirm-arbiter":
        confirm_arbiter(args.directory, args.jobs, args.baseline_trace)
    else:
        optimize(args.action, args.directory, args.jobs, args.budget, args.baseline_trace, args.prior_arbiter)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
