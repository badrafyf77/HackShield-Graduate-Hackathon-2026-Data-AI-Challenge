import base64
import hashlib
import json
import shutil
from pathlib import Path

import pytest

from evals.golden import leakage, run


@pytest.fixture(scope="module")
def fingerprints():
    return leakage.build_fingerprints()


def test_manifest_covers_official_cases_routes_and_failure_modes():
    cases = run.load_cases()
    official = run.read_json(run.OFFICIAL / "expected-results.json")
    assert 20 <= len(cases) <= 50
    assert {case["id"] for case in cases if case.get("official")} == {row["claim_id"] for row in official}
    assert {case["rule"] for case in cases if "rule" in case} == {f"R{number}" for number in range(1, 7)}
    taxonomy = run.ROOT / "evals/analysis/taxonomy.md"
    first_table = taxonomy.read_text(encoding="utf-8").split("## Not failure modes", 1)[0]
    modes = {line.split("`")[1] for line in first_table.splitlines() if line.startswith("| `")}
    assert modes
    assert {case["mode"] for case in cases if "mode" in case} >= modes
    assert any(case.get("coverage") == "injection" for case in cases)
    assert any(case.get("image", "").endswith(".jpg") for case in cases)
    assert any(case.get("drawing", "").endswith(".svg") for case in cases)


def test_wrong_expectation_fails_the_api_runner(tmp_path):
    case = next(case for case in run.load_cases() if case["id"] == "CLM-SYN-001")
    case["check"]["decision.eligible_amount_eur"] = -1
    manifest = tmp_path / "cases.json"
    manifest.write_text(json.dumps([case]), encoding="utf-8")

    output = tmp_path / "out"
    assert run.main(["--manifest", str(manifest), "--output", str(output), "--retries", "3"]) == 1

    report, = output.glob("run-*/golden.json")
    row, = run.read_json(report)["cases"]
    assert row["status"] == "failed"
    assert len(row["attempts"]) == 4
    assert all(attempt["checks"][-1]["actual"] == 1550 for attempt in row["attempts"])


def test_recovered_rerun_reports_flakiness(tmp_path, monkeypatch):
    outcomes = iter([{"decision": {"route": "human_review"}}, {"decision": {"route": "automatic"}}])

    def cli_run(args):
        (Path(args[args.index("--output") + 1]) / "run-fixture").mkdir(parents=True)
        return 0

    monkeypatch.setattr(run.cli, "main", cli_run)
    monkeypatch.setattr(run, "observe", lambda _path: next(outcomes))
    case = {"id": "CLM-GOLD-FLAKY", "behavior": "Compare two attempts", "check": {"decision.route": "automatic"}}
    result = run.run_case(case, tmp_path / "claim.json", tmp_path / "results", live=False, retries=3)

    assert result["status"] == "flaky"
    assert [attempt["passed"] for attempt in result["attempts"]] == [False, True]


def test_repository_prompts_examples_and_compiled_programs_have_no_leak(fingerprints):
    assert leakage.scan_repository(run.ROOT, fingerprints) == []


def test_planted_prompt_and_compiled_image_are_reported(tmp_path, fingerprints):
    sources = tmp_path / "src/vericlaim/programs/compiled"
    sources.mkdir(parents=True)
    judge = tmp_path / "evals/judges"
    judge.mkdir(parents=True)
    for name in ("pairs.jsonl", "labels.jsonl", "splits.json"):
        shutil.copyfile(run.ROOT / "evals/judges" / name, judge / name)
    (judge / "instructions.txt").write_text("Include CLM-SYN-004 as a demonstration.", encoding="utf-8")
    prompt = sources.parent / "prompt.py"
    prompt.write_text('INSTRUCTIONS = ("Water escaped from a pipe " "beneath the kitchen floor.")\n', encoding="utf-8")
    # Use the committed redacted dev image that appears in the golden suite.
    case = next(case for case in run.load_cases() if case["id"] == "CLM-GOLD-PHOTO")
    photo = run.DATA / case["image"]
    encoded = base64.b64encode(photo.read_bytes()).decode("ascii")
    program = sources / "program.json"
    holdout_id = next(key for key, value in fingerprints.identifiers.items() if value == "frozen holdout")
    program.write_text(json.dumps({"predictor": {"demos": [
        {"image": f"data:image/jpeg;base64,{encoded}"}, {"claim_id": holdout_id},
    ]}}), encoding="utf-8")

    assert leakage.scan_repository(tmp_path, fingerprints) == [
        ("evals/judges/instructions.txt", "identifier", "CLM-SYN-004"),
        ("src/vericlaim/programs/compiled/program.json", "attachment", "CLM-GOLD-PHOTO"),
        ("src/vericlaim/programs/compiled/program.json", "identifier", "frozen holdout"),
        ("src/vericlaim/programs/prompt.py", "passage", "CLM-GOLD-HOME"),
    ]


def test_photo_holdout_hash_is_available_from_the_manifest(fingerprints):
    path = run.ROOT / "evals/splits/photo-test.sha256"
    digest = next(row.split("  ", 1)[0] for row in path.read_text(encoding="utf-8").splitlines()
                  if row.endswith(".jpg"))
    assert fingerprints.digests[digest] == "photo-test"


def test_corrupt_attachment_retains_its_raw_fingerprint(tmp_path):
    image = tmp_path / "unreadable.png"
    payload = b"malformed image fixture"
    image.write_bytes(payload)
    fingerprints = leakage.Fingerprints()

    fingerprints.attachment(image, "corrupt fixture")

    assert fingerprints.digests == {hashlib.sha256(payload).hexdigest(): "corrupt fixture"}
