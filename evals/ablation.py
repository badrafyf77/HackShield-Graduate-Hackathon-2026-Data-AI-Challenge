"""Capture single-component ablations on one matched development cohort."""

import argparse
import hashlib
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory, mkdtemp
from unittest.mock import patch

from evals.golden.run import CONTRACT, ROOT, model_adapters, read_json, write_json
from evals.traces import export
from vericlaim import cli
from vericlaim.agents.arbiter import Arbitrate
from vericlaim.agents.consistency import consistency_from_findings
from vericlaim.agents.fraud import rules_fraud
from vericlaim.agents.image_input import image_attachment_evidence

SCHEMA = ROOT / "contracts/evidence-store.schema.json"
SPLITS = ROOT / "evals/splits"
VARIANTS = {
    "baseline": "Full two-key pipeline with model-based vision and the LightGBM prior.",
    "no_image_agent": "Skip vision and YOLO. Retain image decoding and the attachment readability gate.",
    "no_consistency_auditor": "Suppress consistency findings. Retain evidence and policy prerequisites.",
    "no_gbm_prior": "Use the same finding weights and rule risk scorer without the statistical prior.",
    "rules_only": "Use the same decision rules and publication guardrails without the arbiter model.",
}
DEV_SPLITS = ("dev", "photo/dev")
FROZEN_SPLITS = ("test", "photo-test")
GEPA_ARM = "gepa_arbiter"
GEPA_DESCRIPTION = "Full pipeline with the saved, instruction-only GEPA arbiter prompt."


def without_findings(evidences):
    return consistency_from_findings(evidences, [])


def variant_services(variant: str) -> dict:
    return {
        "baseline": {},
        "no_image_agent": {"analyze_images": partial(image_attachment_evidence, describe=None)},
        "no_consistency_auditor": {"assess_consistency": without_findings},
        "no_gbm_prior": {"score_fraud": rules_fraud},
        "rules_only": {"arbitrate_store": None},
    }[variant]


def members(directory: Path) -> tuple[list, list, list]:
    claims, policies, labels = (read_json(directory / name) for name in ("claims.json", "policies.json", "labels.json"))
    ids = [row["claim_id"] for row in claims]
    label_ids = [row["claim_id"] for row in labels]
    if not ids or len(set(ids)) != len(ids) or len(set(label_ids)) != len(label_ids) or set(ids) != set(label_ids):
        raise ValueError("The development batch must have unique claims and exactly one label per claim.")
    return claims, policies, labels


def attachment_path(directory: Path, reference: str) -> Path:
    relative = Path(reference)
    path = (directory / relative).resolve()
    if relative.is_absolute() or not path.is_relative_to(directory.resolve()):
        raise ValueError(f"Attachment is outside the development directory: {reference}")
    return path


def cohort_digest(directory: Path, claims: list) -> str:
    digest = hashlib.sha256()
    files = {"claims.json": directory / "claims.json", "policies.json": directory / "policies.json",
             "labels.json": directory / "labels.json", "contract.md": CONTRACT, "schema.json": SCHEMA}
    for claim in claims:
        for reference in claim["attachments"]:
            files[reference] = attachment_path(directory, reference)
    for name, path in sorted(files.items()):
        digest.update(name.encode("utf-8") + b"\0")
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def development_source(split: str, work: Path) -> Path:
    directory = SPLITS / split
    if directory.is_dir():
        return directory
    output = work if split == "dev" else work / "photo"
    command = [sys.executable, str(ROOT / "evals/generator/generate.py"), "dev", "--output", str(output)]
    if split == "photo/dev":
        command.extend(("--photo-bank", str(ROOT / "data/vehide/photo_bank/bank.json")))
    subprocess.run(command, check=True)
    return output / "dev"


def stage_batch(source: Path, batch: Path, claims: list, policies: list) -> None:
    batch.mkdir()
    for claim in claims:
        for reference in claim["attachments"]:
            original = attachment_path(source, reference)
            target = batch / reference
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(original, target)
    write_json(batch / "claims.json", claims)
    write_json(batch / "policies.json", policies)
    shutil.copyfile(CONTRACT, batch / "contract.md")


def capture_variant(variant: str, batch: Path, output: Path, instructions: str | None = None) -> Path:
    build = cli.build_graph

    def build_variant(*args, **kwargs):
        return build(*args, **(kwargs | variant_services("baseline" if variant == GEPA_ARM else variant)))

    prompt = patch.object(Arbitrate, "__doc__", instructions) if variant == GEPA_ARM else nullcontext()
    with patch.object(cli, "build_graph", build_variant), prompt:
        status = cli.main([str(batch), "--dataset-root", str(batch), "--contract", str(batch / "contract.md"),
                           "--schema", str(SCHEMA), "--output", str(output), "--mode", "api", "--llm-agents"])
    if status:
        raise RuntimeError(f"{variant} exited with status {status}.")
    run, = output.glob("run-*")
    return run


def worker(spec: Path) -> None:
    job = read_json(spec)
    batch, output = Path(job["batch"]), Path(job["output"])
    lm_factory = cli.dspy.LM
    variants = job.get("variants", VARIANTS)
    instructions = job.get("arbiter_instructions")

    def cached_lm(*args, **kwargs):
        return lm_factory(*args, **(kwargs | {"cache": True}))

    with model_adapters({}, live=job["live"]):
        if job["live"]:
            # The first arm is the baseline. Subsequent arms share only identical
            # requests in this shard's temporary memory cache.
            cli.dspy.configure_cache(enable_disk_cache=False, enable_memory_cache=True)
            with patch.object(cli.dspy, "LM", cached_lm):
                captures = {name: str(capture_variant(name, batch, output / name, instructions)) for name in variants}
        else:
            captures = {name: str(capture_variant(name, batch, output / name, instructions)) for name in variants}
    write_json(spec.with_suffix(".results.json"), captures)


def launch(spec: Path) -> dict:
    subprocess.run([sys.executable, "-m", "evals.ablation", "_worker", str(spec)], check=True)
    return read_json(spec.with_suffix(".results.json"))


def capture(split: str, output: Path, *, live: bool, jobs: int, arbiter_candidate: Path | None = None,
            pair_only: bool = False) -> Path:
    variants = VARIANTS
    candidate = {}
    if arbiter_candidate is not None:
        from evals.gepa_golden import candidate_instructions
        from evals.phase9 import FROZEN, preflight

        # Both matched arms use this checkout's lock. Phase 10 added the demo extra after the freeze.
        checked = tuple(path for path in FROZEN if path not in {"pyproject.toml", "uv.lock"})
        candidate = {"arbiter_instructions": candidate_instructions(arbiter_candidate, "arbiter"),
                     "arbiter_candidate_sha256": hashlib.sha256(arbiter_candidate.read_bytes()).hexdigest(),
                     "runtime_lock_sha256": hashlib.sha256((ROOT / "uv.lock").read_bytes()).hexdigest()}
        if split in FROZEN_SPLITS:
            candidate["supplementary_preflight"] = preflight(split, checked)
        variants = {"baseline": VARIANTS["baseline"]} if pair_only else dict(VARIANTS)
        variants[GEPA_ARM] = GEPA_DESCRIPTION
    output.mkdir(parents=True, exist_ok=True)
    run = Path(mkdtemp(prefix="run-", dir=output)).resolve()
    with TemporaryDirectory(prefix="vericlaim-ablation-") as temp:
        work = Path(temp)
        source = development_source(split, work)
        claims, policies, labels = members(source)
        claims.sort(key=lambda row: row["claim_id"])
        digest = cohort_digest(source, claims)
        ids = {row["claim_id"] for row in claims}
        # Keep the exact inputs and labels used for exports distinct from the pipeline input roots.
        snapshot = run / "cohort"
        snapshot.mkdir()
        for name, rows in (("claims.json", claims), ("policies.json", policies), ("labels.json", labels)):
            write_json(snapshot / name, rows)
        specs = []
        shards = min(len(claims), jobs)
        for index in range(shards):
            batch = work / f"batch-{index}"
            stage_batch(source, batch, claims[index::shards], policies)
            spec = work / f"job-{index}.json"
            write_json(spec, {"batch": str(batch), "output": str(run / "shards" / f"shard-{index}"), "live": live,
                              "variants": list(variants), "arbiter_instructions": candidate.get("arbiter_instructions")})
            specs.append(spec)
        with ThreadPoolExecutor(max_workers=shards) as pool:
            captures = list(pool.map(launch, specs))
        if cohort_digest(source, claims) != digest:
            raise ValueError("Development inputs changed during capture.")
        for name in variants:
            target = run / name
            target.mkdir()
            for shard in captures:
                for case in Path(shard[name]).iterdir():
                    destination = target / case.name
                    if destination.exists():
                        raise ValueError(f"{name} produced duplicate artifacts for {case.name}.")
                    shutil.move(case, destination)
            exported = export(target, snapshot)
            exported_ids = [row["claim_id"] for row in exported]
            if len(exported_ids) != len(ids) or set(exported_ids) != ids:
                raise ValueError(f"{name} did not produce exactly one record per development claim.")
    candidate.pop("arbiter_instructions", None)
    write_json(run / "capture.json", {"split": split, "mode": "live" if live else "api-fixture",
                                      "cohort_sha256": digest, "claim_ids": sorted(ids), "shards": shards,
                                      "variants": variants, **candidate})
    print(f"Ablation capture {run}", flush=True)
    return run


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run_cmd = commands.add_parser("run")
    run_cmd.add_argument("--split", choices=DEV_SPLITS + FROZEN_SPLITS, default="photo/dev")
    run_cmd.add_argument("--output", type=Path, default=ROOT / "results/traces/ablations")
    run_cmd.add_argument("--jobs", type=int, choices=range(1, 9), default=4)
    run_cmd.add_argument("--live", action="store_true")
    run_cmd.add_argument("--capture-only", action="store_true", help="Save traces for later offline scoring.")
    run_cmd.add_argument("--arbiter-candidate", type=Path, help="Add a supplementary GEPA arbiter arm.")
    run_cmd.add_argument("--pair-only", action="store_true", help="Capture only baseline and the GEPA arm.")
    report_cmd = commands.add_parser("report")
    report_cmd.add_argument("directory", type=Path)
    worker_cmd = commands.add_parser("_worker", help=argparse.SUPPRESS)
    worker_cmd.add_argument("spec", type=Path)
    run_cmd.add_argument("--phase9", action="store_true", help="Allow a frozen split, after its one-shot run.")
    args = parser.parse_args(argv)
    if args.command == "_worker":
        worker(args.spec)
        return 0
    if args.command == "run":
        if args.split in FROZEN_SPLITS and not args.phase9:
            parser.error("The frozen test splits are reserved for Phase 9.")
        if args.pair_only and not args.arbiter_candidate:
            parser.error("--pair-only requires --arbiter-candidate.")
        directory = capture(args.split, args.output, live=args.live, jobs=args.jobs,
                            arbiter_candidate=args.arbiter_candidate, pair_only=args.pair_only)
        if args.capture_only:
            return 0
    else:
        directory = args.directory
    from evals.ablation_report import write_report

    write_report(directory)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
