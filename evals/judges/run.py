"""Calibrate, validate and run the independent citation judge on saved claims."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from urllib.parse import urlparse

import dspy
from dotenv import dotenv_values

from evals.judges.calibration import build_judge, calibrate, observe_all, reviewed_cases, training_examples
from evals.judges.holdout import validate_once
from evals.judges.prepare import CONCLUSION_FIELDS, _bundle, _evidence_index

DATA = Path(__file__).resolve().parent
MODEL = "moonshotai/Kimi-K3.1-Pro"
JUDGE_FAMILY = "Kimi"
PIPELINE_FAMILY = "DeepSeek"


def kimi_lm() -> dspy.LM:
    config = dotenv_values(".env")
    base = config.get("JUDGE_API_BASE") or ""
    endpoint = urlparse(base)
    key, secret = config.get("MODAL_PROXY_KEY"), config.get("MODAL_PROXY_SECRET")
    if (config.get("JUDGE_MODEL") != MODEL or endpoint.scheme != "https"
            or not (endpoint.hostname or "").endswith(".modal.direct") or endpoint.path.rstrip("/") != "/v1"
            or not key or not secret):
        raise ValueError("Set the pinned Kimi judge model, HTTPS Modal /v1 endpoint and proxy credentials in .env.")
    return dspy.LM(f"openai/{MODEL}", model_type="chat", api_base=base, api_key=f"{key}.{secret}",
                   cache=False, timeout=90, max_tokens=4096, num_retries=2,
                   extra_body={"chat_template_kwargs": {"thinking": False}})


def _read_rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _benchmark_digest() -> str:
    digests = [hashlib.sha256((DATA / name).read_bytes()).digest()
               for name in ("pairs.jsonl", "labels.jsonl", "splits.json", "citation_support.md")]
    return hashlib.sha256(b"".join(digests)).hexdigest()


def _cases(records: list[dict]) -> tuple[list[dict], dict]:
    cases = []
    excluded, uncited = 0, 0
    if len({record["claim_id"] for record in records}) != len(records) or len({record["run"] for record in records}) != 1:
        raise ValueError("Expected one trace export with unique claim IDs.")
    for record in records:
        # Rubric T1 excludes intake failures because the pipeline takes no coverage decision.
        if any(event["node"] == "intake" and "invalid_input" in event.get("errors", []) for event in record["trace"]):
            excluded += 1
            continue
        decision = record["decision_json"]
        citations = decision.get("citations") or []
        uncited += not citations
        cases.append({
            "pair_id": record["claim_id"], "claim_id": record["claim_id"],
            "conclusion": {key: decision.get(key) for key in CONCLUSION_FIELDS},
            "evidence": _bundle(citations, _evidence_index(record)),
        })
    return cases, {"input_claims": len(records), "excluded_invalid_intake": excluded, "eligible_without_citations": uncited}


def _write(path: Path, report: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2)
        stream.write("\n")


def _prior_results(previous: dict, cases: list[dict], *, run: str, split: str, version: str) -> dict[str, dict]:
    rows = {row["claim_id"]: row for row in previous["results"]}
    if (previous.get("model") != MODEL or previous.get("prompt_version") != version
            or previous.get("run") != run or previous.get("split") != split
            or len(rows) != len(previous["results"]) or set(rows) != {pair["claim_id"] for pair in cases}
            or any(row.get("answer") not in (None, "pass", "fail") for row in rows.values())):
        raise ValueError("Retries require the same run, claim set, model and frozen prompt.")
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_subparsers(dest="action", required=True)
    for name in ("dev", "holdout", "predict"):
        sub = action.add_parser(name)
        sub.add_argument("--out", type=Path, required=True)
        sub.add_argument("--jobs", type=int, default=4, choices=range(1, 9))
        if name == "dev":
            sub.add_argument("--guide", type=Path)
        elif name == "holdout":
            sub.add_argument("--calibration", type=Path, required=True)
        else:
            sub.add_argument("--validation", type=Path, required=True)
            sub.add_argument("--trace", type=Path, required=True)
            sub.add_argument("--split", choices=("dev", "photo/dev", "perturb", "official", "test", "photo-test"), required=True)
            sub.add_argument("--retry-from", type=Path, help="Retry only missing verdicts from this prediction artifact.")
    args = parser.parse_args()
    if args.out.exists():
        parser.error(f"Output already exists: {args.out}")
    pairs = _read_rows(DATA / "pairs.jsonl")
    labels = _read_rows(DATA / "labels.jsonl")
    manifest = json.loads((DATA / "splits.json").read_text(encoding="utf-8"))
    rubric = (DATA / "citation_support.md").read_text(encoding="utf-8")
    train, dev = reviewed_cases(pairs, manifest, labels)
    benchmark = _benchmark_digest()
    if args.action == "dev":
        guidance = args.guide.read_text(encoding="utf-8") if args.guide else ""
        reference = None
    else:
        source = args.calibration if args.action == "holdout" else args.validation
        reference = json.loads(source.read_text(encoding="utf-8"))
        if reference.get("benchmark_sha256") != benchmark:
            parser.error("Benchmark changed after calibration.")
        guidance = reference["guidance"]
    examples = training_examples(train)
    judge, version = build_judge(kimi_lm(), rubric, examples, guidance=guidance, expected_model=MODEL)
    print(f"{args.action}: {MODEL} prompt {version}, up to {args.jobs} concurrent calls", flush=True)

    if args.action == "dev":
        report = calibrate(judge, dev, version=version, model=MODEL, jobs=args.jobs)
        report.update(independent=True, judge_family=JUDGE_FAMILY, pipeline_family=PIPELINE_FAMILY,
                      guidance=guidance, benchmark_sha256=benchmark,
                      training_example_ids=[pair["pair_id"] for pair in examples])
        _write(args.out, report)
    elif args.action == "holdout":
        report = validate_once(judge, pairs, manifest, labels, reference, args.out, model=MODEL, version=version,
                               judge_family=JUDGE_FAMILY, pipeline_family=PIPELINE_FAMILY, jobs=args.jobs)
    else:
        if (reference.get("status") != "complete" or reference.get("split") != "test"
                or reference.get("independent") is not True or reference.get("model") != MODEL
                or reference.get("prompt_version") != version):
            parser.error("Use the completed validation of the frozen Kimi model and prompt.")
        records = _read_rows(args.trace)
        cases, coverage = _cases(records)
        run = records[0]["run"]
        prior = _prior_results(json.loads(args.retry_from.read_text(encoding="utf-8")), cases,
                               run=run, split=args.split, version=version) if args.retry_from else {}
        pending = [pair for pair in cases if prior.get(pair["claim_id"], {}).get("answer") is None]
        observed = {}
        for row in observe_all(judge, pending, args.jobs):
            claim_id = row["claim_id"]
            if claim_id in prior:
                previous = prior[claim_id]
                row["previous_errors"] = [*previous.get("previous_errors", []), previous.get("error")]
            observed[claim_id] = row
        results = prior | observed
        report = {"split": args.split, "run": run, "model": MODEL, "prompt_version": version,
                  "coverage": coverage, "results": [results[pair["claim_id"]] for pair in cases]}
        if args.retry_from:
            report["retry_from"] = str(args.retry_from)
        _write(args.out, report)

    if args.action == "predict":
        print("Predictions:", dict(Counter(row["answer"] for row in report["results"])))
    else:
        print(f"{args.action}: TPR {report['tpr']['value']:.2%}, TNR {report['tnr']['value']:.2%}, "
              f"{len(report['invalid_outputs'])} invalid outputs")
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
