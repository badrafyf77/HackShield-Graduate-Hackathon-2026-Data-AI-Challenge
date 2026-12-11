"""Replay the three observed panel errors through the calibrated CLI pipeline."""

import argparse
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from dspy.utils import DummyLM

from evals.ablation import SCHEMA, members, stage_batch
from evals.generator.freeze import manifest
from evals.golden.run import ROOT, read_json, write_json
from evals.rerun_photo_severity import REVIEW_CASES, SOURCE
from vericlaim import cli
from vericlaim.agents.arbiter import dspy_arbiter
from vericlaim.agents.document import DSPyEstimateExtractor
from vericlaim.agents.letter import dspy_letter_writer
from vericlaim.agents.vision import dspy_damage_describer

ORIGINAL_ROWS = ROOT / "results/photo-test/per_claim.csv"


def model_outputs(path):
    with path.open() as stream:
        calls = [call for line in stream for call in json.loads(line).get("llm_calls", [])]
    return {program: [call["outputs"] for call in calls if call["program"] == program]
            for program in ("DescribeDamage", "ExtractRepairEstimate", "Arbitrate", "DraftLetter")}


def capture(case, source_dir, model_dir, output, original, original_models):
    calls = model_outputs(original_models / case / "trace.jsonl")
    images = json.loads(original["images"])
    if len(images) != 1 or len(calls["DescribeDamage"]) != 1:
        raise ValueError("Expected one recorded photo response per reproduction claim.")
    historic_damage, = calls["DescribeDamage"]
    image = images[0]
    damage = historic_damage["damage"] | {
        "parts": image["predicted_parts"],
        "severity": image["llm_severity"],
        "damage_present": True,
        "is_photograph": True,
    }
    with (patch.dict("os.environ", {"LLM_MODEL": "openai/replay-fixture", "OPENAI_API_KEY": "fixture",
                                     "LLM_API_BASE": ""}),
          patch.object(cli, "load_dotenv"),
          patch.object(cli.dspy, "LM", lambda *_args, **_kwargs: DummyLM([])),
          patch.object(cli, "dspy_damage_describer", lambda _lm: dspy_damage_describer(DummyLM([{"damage": damage}]))),
          patch.object(cli, "DSPyEstimateExtractor", lambda _lm: DSPyEstimateExtractor(
              DummyLM(calls["ExtractRepairEstimate"]))),
          patch.object(cli, "dspy_arbiter", lambda _lm, **_: dspy_arbiter(DummyLM(calls["Arbitrate"]))),
          patch.object(cli, "dspy_letter_writer", lambda _lm: dspy_letter_writer(DummyLM(calls["DraftLetter"])))):
        status = cli.main([str(source_dir), "--dataset-root", str(source_dir),
                           "--contract", str(source_dir / "contract.md"), "--schema", str(SCHEMA),
                           "--output", str(output), "--mode", "api", "--llm-agents", "--severity-model", str(model_dir)])
    if status:
        raise RuntimeError(f"Replay failed ({case}).")
    run, = output.glob("run-*")
    decision = read_json(run / case / "decision.json")
    evidence = read_json(run / case / "evidence-store.json")
    photo, = [item for item in evidence["evidences"] if item["source_type"] == "image"]
    findings = evidence["consistency"]["findings"]
    status = photo["attributes"].get("calibrated_severity_status")
    if (decision["route"], decision["decision"]) != ("human_review", "undetermined"):
        raise AssertionError(f"{case} left the ordinary review path.")
    if not any(row["code"] == "PARTS-MISMATCH" and row["severity"] == "minor" for row in findings):
        raise AssertionError(f"{case} did not reproduce the panel mismatch.")
    if not {"ev-pdf-damaged-parts", photo["evidence_id"]} <= set(decision["citations"]):
        raise AssertionError(f"{case} did not cite the photo and estimate.")
    if status not in ("assessed", "no_mask"):
        raise AssertionError(f"{case} did not exercise calibrated severity.")
    return {"claim_id": case, "decision": decision, "findings": findings,
            "calibrated_severity": photo["attributes"]["calibrated_severity"], "capture": str(run / case)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("capture", type=Path, help="Saved comparison run on the original photo-test cohort.")
    args = parser.parse_args()
    if manifest(SOURCE) != SOURCE.with_suffix(".sha256").read_bytes():
        raise SystemExit("Original photo-test manifest changed.")
    claims, policies, _ = members(SOURCE)
    by_id = {claim["claim_id"]: claim for claim in claims}
    with ORIGINAL_ROWS.open(newline="") as stream:
        historic = {row["claim_id"]: row for row in csv.DictReader(stream)}
    args.output.mkdir(parents=True, exist_ok=False)
    with TemporaryDirectory(prefix="vericlaim-panel-replay-") as directory:
        results = []
        for case in REVIEW_CASES:
            source_dir = Path(directory) / case
            stage_batch(SOURCE, source_dir, [by_id[case]], policies)
            results.append(capture(case, source_dir, args.model, args.output / case, historic[case], args.capture))
    write_json(args.output / "summary.json", {
        "mode": "replay", "capture": str(args.capture),
        "method": "Original Phase 9 predicted parts and visual severity replayed with saved comparison-run model responses.",
        "cases": results,
    })


if __name__ == "__main__":
    main()
