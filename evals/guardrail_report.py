"""Replay publication guardrails on labelled passing development and official traces."""

import argparse
import json
from pathlib import Path

from jsonschema import Draft202012Validator
from pydantic import ValidationError

from evals.golden.run import ROOT, read_json, write_json
from vericlaim.guardrails import (citation_block, decision_wording_blocked, letter_wording_blocked,
                                  valid_decision_output, valid_letter_output)
from vericlaim.schemas import Decision, EvidenceStore

GUARDS = ("citations", "decision_wording", "letter_wording", "output_schema")


def label_match(record: dict) -> bool:
    label = record.get("label") or {}
    decision = record["decision_json"]
    return bool(label) and (
        label.get("decision", label.get("coverage_decision")) == decision.get("decision")
        and label.get("route") == decision.get("route")
        and ("eligible_amount_eur" not in label or label["eligible_amount_eur"] == decision.get("eligible_amount_eur"))
    )


def replay_guardrails(record: dict, validator: Draft202012Validator) -> dict[str, bool | None]:
    claim_id = record["claim_id"]
    raw_store, raw_decision, letter = record["evidence_store"], record["decision_json"], record.get("letter")
    schema_ok = valid_decision_output(raw_decision, claim_id)
    store_ok = validator.is_valid(raw_store)
    if store_ok:
        ids = [item["evidence_id"] for item in raw_store["evidences"]]
        store_ok = len(ids) == len(set(ids))
    decision = Decision.model_validate(raw_decision) if schema_ok else None
    try:
        store = EvidenceStore.model_validate(raw_store) if store_ok else None
    except ValidationError:
        store = None
    return {
        "citations": citation_block(decision, store.evidences) is not None if decision and store else None,
        "decision_wording": decision_wording_blocked(decision) if decision else None,
        "letter_wording": letter_wording_blocked(letter, claim_id) if valid_letter_output(letter) else None,
        "output_schema": not (schema_ok and store is not None and valid_letter_output(letter)),
    }


def summarize(rows: list[dict]) -> dict:
    metrics = {}
    for guard in GUARDS:
        eligible = [row for row in rows if row["blocks"][guard] is not None]
        blocked = [row for row in eligible if row["blocks"][guard]]
        metrics[guard] = {"false_positives": len(blocked), "denominator": len(eligible),
                          "distinct_claims": len({row["claim_id"] for row in eligible}),
                          "rate": len(blocked) / len(eligible) if eligible else None}
    return metrics


def defaults() -> list[Path]:
    traces = ROOT / "results/traces"
    paths = []
    for split in ("official", "dev", "photo/dev"):
        candidates = list((traces / split).glob("run-*/traces.jsonl"))
        if candidates:
            paths.append(max(candidates, key=lambda path: path.stat().st_mtime_ns))
    return paths


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", nargs="*", type=Path)
    parser.add_argument("--output", type=Path, default=ROOT / "results/traces/guardrail-fpr.json")
    args = parser.parse_args(argv)
    sources = args.trace or defaults()
    if not sources:
        parser.error("No trace exports were found. Supply labelled development or official traces.jsonl files.")
    if any({"test", "photo-test"} & set(path.resolve().parts) for path in sources):
        parser.error("Frozen traces are reserved for Phase 9.")
    validator = Draft202012Validator(read_json(ROOT / "contracts/evidence-store.schema.json"))
    rows, seen = [], set()
    for source in sources:
        with source.open(encoding="utf-8") as handle:
            for record in map(json.loads, handle):
                identity = (record["run"], record["claim_id"])
                if identity in seen or not label_match(record):
                    continue
                seen.add(identity)
                rows.append({"run": identity[0], "claim_id": identity[1], "blocks": replay_guardrails(record, validator)})
    rates = summarize(rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.output, {"sources": [str(path) for path in sources], "guardrails": rates, "cases": rows})
    print(f"Guardrail FPR report {args.output}")
    return int(any(rate["rate"] is None or rate["rate"] >= 0.01 for rate in rates.values()))


if __name__ == "__main__":
    raise SystemExit(main())
