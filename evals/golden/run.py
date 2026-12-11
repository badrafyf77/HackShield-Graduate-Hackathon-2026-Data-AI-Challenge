"""Run the golden claims through VeriClaim's API-mode entry point."""

import argparse
import json
import shutil
from collections.abc import Callable, Iterator
from contextlib import ExitStack, contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory, mkdtemp
from unittest.mock import patch

from dspy.utils import DummyLM

from vericlaim import cli
from vericlaim.agents.arbiter import BlindArbiter, Ground, Judgment, citation_index
from vericlaim.agents.document import DSPyEstimateExtractor, extract_demo_estimate
from vericlaim.intake import ClaimSubmission
from vericlaim.models.yolo import Detection, ModelUnavailable
from vericlaim.routing import decide
from vericlaim.schemas import EvidenceStore

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
OFFICIAL = DATA / "synthetic-dataset"
CONTRACT = OFFICIAL / "contracts/auto-policy-synthetic.md"
MANIFEST = Path(__file__).with_name("cases.json")
DEFAULT_IMAGE = "sample-claim/damage-left-side.svg"
DEFAULT_ESTIMATE = "sample-claim/repair-estimate.txt"
MISSING = object()


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def load_cases(path: Path = MANIFEST) -> list[dict]:
    cases = read_json(path)
    ids = [case["id"] for case in cases]
    if len(ids) != len(set(ids)):
        raise ValueError("Golden case IDs must be unique.")
    for case in cases:
        if ClaimSubmission({"claim_id": case["id"]}, path, path.parent).claim_id != case["id"]:
            raise ValueError("Golden case IDs must be valid claim identifiers.")
        if not case["check"] or not case["behavior"]:
            raise ValueError(f"{case['id']} must specify a behavior and assertions.")
    return cases


def case_input(case: dict, claims: dict, policies: dict) -> tuple[dict, dict, list[Path], str | None]:
    if case.get("official"):
        claim = claims[case["id"]].copy()
        sources = [(OFFICIAL / path).resolve() for path in claim["attachments"]]
        return claim, policies[claim["policy_id"]], sources, None
    claim = {
        **claims["CLM-SYN-001"], "claim_id": case["id"],
        "policy_id": case["id"].replace("CLM-", "POL-", 1),
        **case.get("claim", {}),
    }
    claim["incident"] = {**claim["incident"], "description": case["description"], **case.get("incident", {})}
    policy = {**policies["POL-SYN-AUTO-001"], "policy_id": case["id"].replace("CLM-", "POL-", 1),
              **case.get("policy", {})}
    image = (MANIFEST.parent / "assets" / case["drawing"] if "drawing" in case
             else DATA / case.get("image", DEFAULT_IMAGE))
    sources = [] if case.get("omit_image") else [image]
    if "estimate" not in case:
        sources.append(DATA / DEFAULT_ESTIMATE)
    return claim, policy, sources, case.get("estimate")


def official_inputs() -> tuple[dict, dict]:
    return ({row["claim_id"]: row for row in read_json(OFFICIAL / "claims.json")},
            {row["policy_id"]: row for row in read_json(OFFICIAL / "policies.json")})


def stage_case(case: dict, dataset: Path, claims: dict, policies: dict) -> Path:
    claim, policy, sources, estimate = case_input(case, claims, policies)
    dataset.mkdir(parents=True)
    filenames = []
    for index, source in enumerate(sources, start=1):
        name = f"attachment-{index}{source.suffix}"
        if case.get("fixture") == "unreadable_image" and index == 1:
            (dataset / name).write_bytes(b"Unreadable image fixture")
        else:
            shutil.copyfile(source, dataset / name)
        filenames.append(name)
    if estimate is not None:
        name = f"attachment-{len(filenames) + 1}.txt"
        (dataset / name).write_text(estimate, encoding="utf-8")
        filenames.append(name)
    claim["attachments"] = filenames
    write_json(dataset / "policies.json", [policy])
    write_json(dataset / "claim.json", claim)
    shutil.copyfile(CONTRACT, dataset / "contract.md")
    return dataset / "claim.json"


def fixture_arbiter(fixture: str | None) -> BlindArbiter:
    def predict(serialized: str, feedback: str) -> Judgment:
        store = EvidenceStore.model_validate_json(serialized)
        decision = decide(store)
        if fixture == "arbiter_undetermined":
            return Judgment(decision="undetermined", confidence=0.95, grounds=[])
        if fixture == "arbiter_schema_invalid":
            return Judgment.model_construct(decision="covered", confidence="invalid", grounds=[])
        if fixture == "arbiter_invalid" or (fixture == "arbiter_retry" and not feedback):
            invalid = Ground(citation="C-99", quote="Unverified evidence", assertion="Unverified evidence")
            return Judgment(decision="covered", confidence=0.95, grounds=[invalid])
        index = citation_index(store.evidences)
        outcome = "covered" if fixture == "arbiter_covered" else decision.decision
        citations = ["C-01", "C-05"] if fixture == "arbiter_covered" else decision.citations
        if fixture == "arbiter_not_covered":
            outcome, citations = "not_covered", ["C-01", "ev-form-incident-date"]
        grounds = [Ground(citation=key, quote=index[key].claim, assertion=index[key].claim)
                   for key in citations if key in index]
        confidence = 0.5 if fixture == "arbiter_low_confidence" else 0.95
        return Judgment(decision=outcome, confidence=confidence, grounds=grounds)

    return BlindArbiter(predict)


@contextmanager
def model_adapters(case: dict, *, live: bool, estimate_error: Callable[[], Exception] | None = None) -> Iterator[None]:
    fixture = case.get("fixture")
    original_extractor = cli.DSPyEstimateExtractor

    def estimate_factory(lm):
        if estimate_error is not None:
            def fail(_text):
                raise estimate_error()

            return fail
        if live and fixture != "estimate_spacing":
            return original_extractor(lm)

        def extract(text):
            estimate = extract_demo_estimate(text).model_dump()
            if fixture == "estimate_spacing":
                for key in ("value", "quote"):
                    estimate["amount"][key] = estimate["amount"][key].replace("\u00a0", " ")
            return original_extractor(DummyLM([{"estimate": estimate}]))(text)

        return extract

    original_arbiter = cli.dspy_arbiter

    def arbiter_factory(lm, **kwargs):
        if live and not (fixture or "").startswith("arbiter_"):
            return original_arbiter(lm, **kwargs)
        return fixture_arbiter(fixture)

    with ExitStack() as stack:
        stack.enter_context(patch.object(cli, "DSPyEstimateExtractor", estimate_factory))
        stack.enter_context(patch.object(cli, "dspy_arbiter", arbiter_factory))
        if fixture == "detector_unavailable":
            stack.enter_context(patch("vericlaim.models.yolo.detect_damage", side_effect=ModelUnavailable()))
        if not live:
            damage = {
                "view": "left", "damage_present": True, "parts": ["front_left_door"],
                "severity": "moderate", "confidence": 0.95, "is_photograph": False,
                **case.get("vision", {}),
            }
            describe_damage = cli.dspy_damage_describer
            letter_writer = cli.dspy_letter_writer
            stack.enter_context(patch.dict("os.environ", {"LLM_MODEL": "openai/golden-fixture",
                                                          "OPENAI_API_KEY": "fixture"}))
            stack.enter_context(patch.object(cli, "load_dotenv", lambda: None))
            stack.enter_context(patch.object(cli.dspy, "LM", lambda *args, **kwargs: DummyLM([])))
            stack.enter_context(patch.object(cli, "dspy_damage_describer",
                                             lambda _lm: describe_damage(DummyLM({"": {"damage": damage}}))))
            stack.enter_context(patch.object(cli, "dspy_letter_writer", lambda _lm: letter_writer(
                DummyLM({"": {"opening": "Thank you for submitting your claim."}}))))
            if fixture != "detector_unavailable":
                stack.enter_context(patch("vericlaim.models.yolo.detect_damage", return_value=[
                    Detection(damage_class="dent", confidence=0.95, area_ratio=0.03, bbox=(0, 0, 10, 10)),
                ]))
        yield


def observe(case_dir: Path) -> dict:
    store = read_json(case_dir / "evidence-store.json")
    trace = [json.loads(line) for line in (case_dir / "trace.jsonl").read_text(encoding="utf-8").splitlines()]
    decision = read_json(case_dir / "decision.json")
    return {
        "decision": decision,
        "outcome": [decision["decision"], decision["route"]],
        "rules": decide(EvidenceStore.model_validate(store)).model_dump(mode="json"),
        "trace": {event["node"]: event for event in trace},
        "evidence": {row["evidence_id"]: row for row in store["evidences"]},
        "findings": [row["code"] for row in store["consistency"].get("findings", [])],
    }


def check_value(observed: dict, path: str, expected) -> dict:
    actual = observed
    for key in path.split("."):
        actual = actual.get(key, MISSING) if isinstance(actual, dict) else MISSING
    # An unattempted arbiter omits the optional attempts field from the CLI trace.
    if path == "trace.arbitrate.attempts" and "arbitrate" in observed["trace"] and actual is MISSING:
        actual = None
    passed = actual == expected
    if isinstance(expected, dict) and actual is not MISSING:
        if "one_of" in expected:
            passed = actual in expected["one_of"]
        elif isinstance(actual, (list, str)) and "contains" in expected:
            passed = expected["contains"] in actual
        elif isinstance(actual, list) and "contains_all" in expected:
            passed = all(item in actual for item in expected["contains_all"])
        elif isinstance(actual, list) and "excludes" in expected:
            passed = expected["excludes"] not in actual
    return {"path": path, "expected": expected, "actual": None if actual is MISSING else actual,
            "observed": actual is not MISSING, "passed": passed}


def invoke_api(source: Path, output: Path, claim_id: str, *, live: bool, case: dict,
               estimate_error: Callable[[], Exception] | None = None) -> dict:
    with model_adapters(case, live=live, estimate_error=estimate_error):
        status = cli.main([str(source), "--dataset-root", str(source.parent), "--contract",
                           str(source.with_name("contract.md")), "--schema",
                           str(ROOT / "contracts/evidence-store.schema.json"), "--output", str(output),
                           "--mode", "api", "--llm-agents"])
    if status:
        raise RuntimeError(f"VeriClaim exited with status {status}.")
    result_dir, = output.glob("run-*")
    return observe(result_dir / claim_id)


def run_case(case: dict, source: Path, output: Path, *, live: bool, retries: int) -> dict:
    attempts = []
    for number in range(1 + retries):
        attempt = output / case["id"] / f"attempt-{number + 1}"
        try:
            observed = invoke_api(source, attempt, case["id"], live=live, case=case)
            checks = [check_value(observed, path, expected) for path, expected in case["check"].items()]
            result = {"passed": all(check["passed"] for check in checks), "checks": checks}
        except (OSError, RuntimeError, SystemExit, ValueError) as error:
            result = {"passed": False, "error": f"{type(error).__name__}: {error}"}
        attempts.append(result)
        if result["passed"]:
            break
    status = "failed"
    if attempts[-1]["passed"]:
        status = "passed" if len(attempts) == 1 else "flaky"
    print(f"{status.upper():6} {case['id']}  {case['behavior']}", flush=True)
    return {"id": case["id"], "behavior": case["behavior"], "fixture": case.get("fixture"),
            "status": status, "attempts": attempts}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--output", type=Path, default=ROOT / "results/traces/golden")
    parser.add_argument("--live", action="store_true", help="Use configured models except explicit regression fixtures.")
    parser.add_argument("--retries", type=int, choices=range(4), default=0, help="Diagnostic reruns after a failure.")
    parser.add_argument("--case", action="append", help="Run only these case IDs. Repeat to select several.")
    args = parser.parse_args(argv)
    cases = load_cases(args.manifest)
    if args.case:
        available = {case["id"] for case in cases}
        if unknown := set(args.case) - available:
            parser.error("Unknown golden cases: " + ", ".join(sorted(unknown)))
        cases = [case for case in cases if case["id"] in args.case]
    if not cases:
        parser.error("The golden manifest contains no selected cases.")
    claims, policies = official_inputs()
    args.output.mkdir(parents=True, exist_ok=True)
    # Allocate a unique artifact directory so reruns never reuse old decisions.
    run = Path(mkdtemp(prefix="run-", dir=args.output))
    with TemporaryDirectory(prefix="vericlaim-golden-") as inputs:
        results = [run_case(case, stage_case(case, Path(inputs) / case["id"], claims, policies),
                            run, live=args.live, retries=args.retries) for case in cases]
    report = run / "golden.json"
    write_json(report, {"mode": "live" if args.live else "api-fixture", "cases": results})
    print(f"Golden report {report}")
    return int(any(row["status"] != "passed" for row in results))


if __name__ == "__main__":
    raise SystemExit(main())
