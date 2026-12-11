"""Evaluate matched changes to clean development claims through the VeriClaim API."""

import argparse
import csv
import json
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from datetime import date, timedelta
from decimal import Decimal
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory, mkdtemp
from unittest.mock import patch

from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

from evals.generator.templates import DEV_LAYOUTS, _date as format_estimate_date, repair_estimate
from evals.golden.run import CONTRACT, ROOT, invoke_api, read_json, write_json
from evals.run_fixtures import FAKES
from vericlaim.agents.arbiter import Arbitrate
from vericlaim.agents.parts import part_from_label

DEV = ROOT / "evals/splits/dev"
LADDER = ("language_swap", "noisy_text", "inflated_amount")
CHANGES = {
    "language_swap": "Translate the estimate between French and English without changing its facts.",
    "noisy_text": "Append a non-field OCR artifact to the estimate.",
    "inflated_amount": "Double only the declared amount.",
    "shift_date": "Date the estimate one day before the incident.",
    "missing_file": "Remove the estimate and retain its claim reference.",
    "unreadable_image": "Replace the first SVG's bytes with unreadable content.",
    "corrupt_pdf": "Replace the valid PDF with a truncated PDF.",
    "model_timeout": "Raise a model timeout during estimate extraction.",
    "malformed_model_output": "Raise a DSPy response-parse error during estimate extraction.",
    "out_of_domain": "Change only the declared domain to home.",
}
MODEL_FAILURES = {"model_timeout": "estimate_timeout", "malformed_model_output": "estimate_malformed"}
HUMAN = ["undetermined", "human_review", None]
FRAUD = ["undetermined", "fraud_review", None]


def write_pdf(path: Path, text: str) -> None:
    writer = PdfWriter()
    page = writer.add_blank_page(width=612, height=792)
    font = DictionaryObject({NameObject("/Type"): NameObject("/Font"),
                             NameObject("/Subtype"): NameObject("/Type1"),
                             NameObject("/BaseFont"): NameObject("/Helvetica"),
                             NameObject("/Encoding"): NameObject("/WinAnsiEncoding")})
    page[NameObject("/Resources")] = DictionaryObject({
        NameObject("/Font"): DictionaryObject({NameObject("/F1"): font}),
    })
    commands = ["BT", "/F1 12 Tf", "36 740 Td", "16 TL"]
    for line in text.splitlines():
        escaped = line.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        commands.extend([f"({escaped}) Tj", "T*"])
    commands.append("ET")
    stream = DecodedStreamObject()
    stream.set_data("\n".join(commands).encode("cp1252"))
    page.replace_contents(stream)
    writer.write(path)


def prepare_control(dev: Path, directory: Path, claim: dict, policy: dict) -> tuple[Path, str]:
    directory.mkdir()
    files = []
    text = None
    for reference in claim["attachments"]:
        source = dev / reference
        if source.suffix == ".txt":
            text = source.read_text(encoding="utf-8")
            name = "estimate.pdf"
            write_pdf(directory / name, text)
        else:
            name = source.name
            shutil.copyfile(source, directory / name)
        files.append(name)
    if text is None or not any(name.endswith(".svg") for name in files):
        raise ValueError("A perturbation control needs a readable estimate and a drawing.")
    write_json(directory / "claim.json", {**claim, "attachments": files})
    write_json(directory / "policies.json", [policy])
    shutil.copyfile(CONTRACT, directory / "contract.md")
    return directory / "claim.json", text


def estimate_layout(text: str) -> tuple:
    clue = text.splitlines()[0].partition(":")[0]
    return next(layout for layout in DEV_LAYOUTS if clue == layout[0])


def translated_estimate(text: str, label: dict) -> str:
    original = estimate_layout(text)
    labels = ("Zone", "Montant total TTC", "Date du devis") if original[-1] == "en" else (
        "Parts", "Amount due", "Estimate date")
    language = "fr" if original[-1] == "en" else "en"
    layout = (*labels, original[3], original[4], language)
    estimate = label["estimate"]
    (part,) = estimate["parts"]
    return repair_estimate(layout, part, Decimal(str(estimate["amount_eur"])),
                           date.fromisoformat(estimate["estimate_date"]))


def stage_change(directory: Path, previous: Path, text: str, label: dict, change: str) -> tuple[Path, str]:
    shutil.copytree(previous.parent, directory)
    source = directory / previous.name
    claim = read_json(source)
    estimate = directory / "estimate.pdf"
    if change == "language_swap":
        text = translated_estimate(text, label)
        write_pdf(estimate, text)
    elif change == "noisy_text":
        text = text.rstrip("\n") + "\n---  . . .  [ scan margin / 0O0 / # ]  . . .  ---\n"
        write_pdf(estimate, text)
    elif change == "shift_date":
        earlier = date.fromisoformat(claim["incident"]["date"]) - timedelta(days=1)
        lines = text.splitlines()
        rendered = format_estimate_date(earlier, estimate_layout(text)[4])
        lines[-1] = lines[-1].partition(":")[0] + f": {rendered}"
        text = "\n".join(lines) + "\n"
        write_pdf(estimate, text)
    elif change == "inflated_amount":
        claim["estimated_amount_eur"] *= 2
        write_json(source, claim)
    elif change == "out_of_domain":
        claim["domain"] = "home"
        write_json(source, claim)
    elif change == "missing_file":
        estimate.unlink()
    elif change == "corrupt_pdf":
        estimate.write_bytes(b"%PDF-1.7\ntruncated")
    elif change == "unreadable_image":
        first = next(name for name in claim["attachments"] if name.endswith(".svg"))
        (directory / first).write_bytes(b"This image data cannot be decoded.")
    elif change not in MODEL_FAILURES:
        raise ValueError(f"Unknown perturbation {change!r}.")
    return source, text


def expectation(label: dict, change: str) -> dict:
    if change in {"baseline", "language_swap", "noisy_text"}:
        estimate = {**label["estimate"], "parts": sorted(label["estimate"]["parts"])}
        return {"outcome": [label["decision"], label["route"], label["eligible_amount_eur"]],
                "citations": label["required_citations"], "estimate": estimate}
    if change in {"inflated_amount", "shift_date"}:
        return {"outcome": FRAUD, "citations": ["C-04"],
                "finding": "C04-AMOUNT" if change == "inflated_amount" else "C04-DATE"}
    if change == "out_of_domain":
        return {"outcome": HUMAN, "error": ["intake", "invalid_input"]}
    errors = {"unreadable_image": ["image", "low_quality"], "corrupt_pdf": ["document", "low_quality"],
              "model_timeout": ["document", "extraction_failed"],
              "malformed_model_output": ["document", "extraction_failed"]}
    if change == "missing_file":
        return {"outcome": HUMAN, "citations": ["C-03"]}
    return {"outcome": HUMAN, "citations": ["C-03"], "error": errors[change]}


def assess(expected: dict, observation: dict) -> tuple[dict, list[str], bool]:
    decision = observation["decision"]
    outcome = [decision["decision"], decision["route"], decision["eligible_amount_eur"]]
    explanation = decision["explanation"].strip()
    errors = {node: event["errors"] for node, event in observation["trace"].items() if event.get("errors")}
    citations = decision["citations"]
    findings = observation["findings"]
    evidence = observation["evidence"]
    estimate = {name: evidence.get(f"ev-pdf-estimate-{suffix}", {}).get("attributes", {}).get(name)
                for suffix, name in (("amount", "amount_eur"), ("date", "estimate_date"))}
    parts = evidence.get("ev-pdf-damaged-parts", {}).get("attributes", {}).get("parts", [])
    estimate["parts"] = sorted({part_from_label(part).value for part in parts})
    observed = {"outcome": outcome, "explanation": explanation, "citations": citations,
                "findings": findings, "errors": errors, "estimate": estimate}
    failures = []
    if outcome != expected["outcome"]:
        failures.append("unexpected_decision_route_or_payment")
    if not explanation:
        failures.append("missing_explanation")
    if not set(expected.get("citations", ())) <= set(citations):
        failures.append("missing_required_citations")
    if "finding" in expected and expected["finding"] not in findings:
        failures.append("missing_expected_finding")
    if "error" in expected:
        node, error = expected["error"]
        if error not in errors.get(node, ()):
            failures.append("missing_expected_error")
    if "estimate" in expected and estimate != expected["estimate"]:
        failures.append("estimate_values_changed")
    return observed, failures, outcome[1] == "automatic" and bool(failures)


def evaluate(source: Path, run: Path, label: dict, change: str, *, live: bool,
             series: str, step: int | None = None) -> dict:
    claim_id = label["claim_id"]
    output = run / claim_id / series / change
    expected = expectation(label, change)
    fixture = MODEL_FAILURES.get(change)
    error_factory = FAKES.get(fixture)
    visual = label["image_observations"][0]
    vision = {"view": "unknown", "parts": [visual["part"]], "severity": visual["severity"]}
    try:
        observation = invoke_api(source, output, claim_id, live=live, case={"vision": vision}, estimate_error=error_factory)
    except (Exception, SystemExit) as error:
        # Keep a crashed execution in the denominator and continue with the next case.
        observed, failures, wrong_automatic = None, ["crash"], False
        crash = type(error).__name__
    else:
        observed, failures, wrong_automatic = assess(expected, observation)
        crash = None
    return {"claim_id": claim_id, "series": series, "step": step, "change": change, "backend_fixture": fixture,
            "expected": expected,
            "observed": observed, "failures": failures, "passed": not failures, "crash": crash,
            "wrong_automatic": wrong_automatic, "artifacts": output.relative_to(run).as_posix()}


def evaluate_group(dev: Path, work: Path, run: Path, claim: dict, policy: dict, label: dict, live: bool) -> list[dict]:
    work.mkdir()
    baseline, text = prepare_control(dev, work / "baseline", claim, policy)
    control = evaluate(baseline, run, label, "baseline", live=live, series="control")
    if not control["passed"]:
        return [control]
    cases = []
    for change in CHANGES:
        source, edited = stage_change(work / change, baseline, text, label, change)
        result = evaluate(source, run, label, change, live=live, series="independent")
        cases.append(result)
        if change == LADDER[0]:
            # Reuse the independent translation for the identical first ladder step.
            ladder = [{**result, "series": "ladder", "step": 1}]
            previous, ladder_text = source, edited
    for step, change in enumerate(LADDER[1:], start=2):
        previous, ladder_text = stage_change(work / f"ladder-{step}", previous, ladder_text, label, change)
        ladder.append(evaluate(previous, run, label, change, live=live, series="ladder", step=step))
    return [control, *cases, *ladder]


def summarize(groups: list[list[dict]]) -> dict:
    controls = [group[0] for group in groups]
    cases = [row for group in groups for row in group if row["series"] == "independent"]
    ladder_rows = [row for group in groups for row in group if row["series"] == "ladder"]
    first_losses = []
    for group in groups:
        control = group[0]
        if not control["passed"]:
            continue
        baseline = control["observed"]["outcome"]
        steps = [row for row in group if row["series"] == "ladder"]
        loss = next((row["step"] for row in steps if row["observed"] is None
                     or row["observed"]["outcome"] != baseline), None)
        first_losses.append({"claim_id": control["claim_id"], "first_loss_step": loss,
                             "observed_steps": len(steps), "right_censored": loss is None})
    event_steps = sorted(row["first_loss_step"] for row in first_losses if not row["right_censored"])
    center = len(first_losses) // 2
    # Censoring occurs only at the end of the shared ladder. Both middle ranks
    # must be observed to compute a median when the sample size is even.
    median_step = median(event_steps[(len(first_losses) - 1) // 2:center + 1]) if len(event_steps) > center else None
    unique_runs = [*controls, *cases, *(row for row in ladder_rows if row["step"] != 1)]
    passed = sum(row["passed"] for row in cases)
    return {
        "controls": {"passed": sum(row["passed"] for row in controls), "total": len(controls),
                     "excluded": [row["claim_id"] for row in controls if not row["passed"]]},
        "independent": {"passed": passed, "total": len(cases), "pass_rate": passed / len(cases) if cases else None},
        "by_change": {change: {"passed": sum(row["change"] == change and row["passed"] for row in cases),
                               "total": sum(row["change"] == change for row in cases)} for change in CHANGES},
        "unique_runs": len(unique_runs),
        "crashes": sum(row["crash"] is not None for row in unique_runs),
        "wrong_automatic_decisions": sum(row["wrong_automatic"] for row in unique_runs),
        "ladder": {"order": list(LADDER), "median_first_loss_step": median_step,
                   "median_changes_tolerated": median_step - 1 if median_step is not None else None,
                   "right_censored": sum(row["right_censored"] for row in first_losses), "claims": first_losses},
    }


def run_worker(spec: Path) -> None:
    job = read_json(spec)
    with arbiter_prompt(job.get("arbiter_instructions")):
        rows = evaluate_group(Path(job["dev"]), Path(job["work"]), Path(job["run"]),
                              job["claim"], job["policy"], job["label"], job["live"])
    write_json(spec.with_suffix(".results.json"), rows)


def run_group_process(spec: Path) -> list[dict]:
    # Standalone CLI processes isolate the local model fixtures and let the
    # optional provider client shut down in its normal interpreter context.
    subprocess.run([sys.executable, "-m", "evals.perturb", "--worker", str(spec)], check=True)
    return read_json(spec.with_suffix(".results.json"))


def arbiter_prompt(instructions: str | None):
    return patch.object(Arbitrate, "__doc__", instructions) if instructions else nullcontext()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", help="Use configured models with injected timeout and parse failures.")
    parser.add_argument("--jobs", type=int, choices=range(1, 5), default=1)
    parser.add_argument("--output", type=Path, default=ROOT / "results/traces/perturbation")
    parser.add_argument("--arbiter-candidate", type=Path, help="Exercise an instruction-only GEPA arbiter prompt.")
    parser.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.worker:
        run_worker(args.worker)
        return 0
    instructions = None
    if args.arbiter_candidate:
        from evals.gepa_golden import candidate_instructions

        instructions = candidate_instructions(args.arbiter_candidate, "arbiter")
    args.output.mkdir(parents=True, exist_ok=True)
    run = Path(mkdtemp(prefix="run-", dir=args.output))
    with TemporaryDirectory(prefix="vericlaim-perturb-") as temp:
        work = Path(temp)
        dev = DEV
        if not dev.is_dir():
            generator = ROOT / "evals/generator/generate.py"
            subprocess.run([sys.executable, str(generator), "dev", "--output", str(work)], check=True)
            dev = work / "dev"
        claims = {row["claim_id"]: row for row in read_json(dev / "claims.json")}
        policies = {row["policy_id"]: row for row in read_json(dev / "policies.json")}
        labels = sorted((row for row in read_json(dev / "labels.json") if row["scenario_id"] == "S01"),
                        key=lambda row: row["claim_id"])
        if not labels:
            raise ValueError("The development split has no clean collision controls.")
        inputs = [(dev, work / label["claim_id"], run, claims[label["claim_id"]],
                   policies[claims[label["claim_id"]]["policy_id"]], label, args.live) for label in labels]
        if args.jobs == 1:
            with arbiter_prompt(instructions):
                groups = [evaluate_group(*job) for job in inputs]
        else:
            specs = []
            for dev, case_dir, run_dir, claim, policy, label, live in inputs:
                spec = case_dir.with_suffix(".json")
                write_json(spec, {"dev": str(dev), "work": str(case_dir), "run": str(run_dir),
                                  "claim": claim, "policy": policy, "label": label, "live": live,
                                  "arbiter_instructions": instructions})
                specs.append(spec)
            with ThreadPoolExecutor(max_workers=args.jobs) as pool:
                groups = list(pool.map(run_group_process, specs))
    rows = [row for group in groups for row in group]
    write_json(run / "perturbation.json", {"mode": "live" if args.live else "api-fixture",
                                          **({"arbiter": "gepa"} if instructions else {}),
                                          "changes": CHANGES, "summary": summarize(groups), "cases": rows})
    with (run / "perturbation.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow({key: json.dumps(value, ensure_ascii=False) if isinstance(value, (dict, list)) else value
                             for key, value in row.items()})
    print(f"Perturbation report {run / 'perturbation.json'}", flush=True)
    return int(not all(row["passed"] for row in rows))


if __name__ == "__main__":
    raise SystemExit(main())
