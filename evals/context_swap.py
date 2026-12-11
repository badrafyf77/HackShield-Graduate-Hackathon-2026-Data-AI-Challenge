"""Run a paired DeepSeek context-swap experiment on scored coverage and exclusion cases.

    python -m evals.context_swap RUN_DIR EXPECTED_RESULTS.json
"""

import argparse
import json
from collections import Counter
from pathlib import Path
from urllib.parse import urlparse

import dspy
from dotenv import dotenv_values

from vericlaim import tracing
from vericlaim.agents.arbiter import BlindArbiter, citation_index, dspy_arbiter
from vericlaim.schemas import EvidenceStore

MODEL_ID = "deepseek-ai/DeepSeek-V4.1-Flash-1017"
DISTRACTOR_ORDER = ("C-03", "C-04", "C-02", "C-05", "C-01")


def modal_lm() -> dspy.LM:
    config = dotenv_values(".env")
    api_base = config.get("LLM_API_BASE") or ""
    endpoint = urlparse(api_base)
    proxy_key, proxy_secret = config.get("MODAL_PROXY_KEY"), config.get("MODAL_PROXY_SECRET")
    if (config.get("LLM_MODEL") != f"openai/{MODEL_ID}" or endpoint.scheme != "https"
            or not (endpoint.hostname or "").endswith(".modal.direct") or endpoint.path.rstrip("/") != "/v1"
            or not proxy_key or not proxy_secret):
        raise ValueError("Set the DeepSeek model, the HTTPS Modal /v1 endpoint, and the proxy credentials in .env.")
    return dspy.LM(
        f"openai/{MODEL_ID}", model_type="chat", api_base=api_base,
        api_key=f"{proxy_key}.{proxy_secret}", cache=False, timeout=120, max_tokens=4096, num_retries=1,
        extra_body={"chat_template_kwargs": {"thinking": False}},
    )


def modal_arbiter() -> BlindArbiter:
    return dspy_arbiter(modal_lm())


def _condition(arbiter: BlindArbiter, store: EvidenceStore) -> dict:
    with tracing.collect() as log:
        result = arbiter(store)
    index = citation_index(store.evidences)
    judgment = result.judgment
    grounds = [ground.citation for ground in judgment.grounds] if judgment is not None else []
    canonical = {index[item].attributes.get("clause_id") for item in grounds if item in index}
    attempts = []
    for call in log["llm_calls"]:
        parsed = (call.get("outputs") or {}).get("judgment") or {}
        attempts.append({
            "decision": parsed.get("decision"),
            "citations": [ground["citation"] for ground in parsed.get("grounds", [])],
            "served_model": call.get("served_model"),
            "call_failed": bool(call.get("error")),
        })
    return {
        "accepted_decision": judgment.decision if judgment is not None else None,
        "accepted_citations": grounds, "accepted_clauses": sorted(value for value in canonical if value is not None),
        "attempt_count": result.attempts, "attempts": attempts, "validation_problems": list(result.problems),
    }


def evaluate_case(arbiter: BlindArbiter, store: EvidenceStore, label: dict) -> dict:
    contract = {item.attributes["clause_id"]: item for item in store.evidences if item.source_type == "contract"}
    required = sorted(set(label["required_citations"]))
    expected = label.get("coverage_decision", label.get("decision"))
    distractors = [clause for clause in DISTRACTOR_ORDER if clause in contract and clause not in required][:len(required)]
    if not required or not set(required) <= contract.keys() or len(distractors) < len(required):
        return {"claim_id": store.claim_id, "outcome": "insufficient_clauses"}

    facts = [item for item in store.evidences if item.source_type != "contract"]
    baseline = _condition(arbiter, store.model_copy(update={"evidences": facts + [contract[key] for key in required]}))
    swapped = _condition(arbiter, store.model_copy(update={"evidences": facts + [contract[key] for key in distractors]}))
    left, right = baseline["accepted_decision"], swapped["accepted_decision"]
    first_before = next((item["decision"] for item in baseline["attempts"] if item["decision"] is not None), None)
    first_after = next((item["decision"] for item in swapped["attempts"] if item["decision"] is not None), None)
    if left != expected or not set(required) <= set(baseline["accepted_clauses"]):
        outcome = "baseline_failed"
    elif right is None:
        outcome = "validation_blocked" if first_after is not None else "swap_unavailable"
    else:
        outcome = "accepted_decision_changed" if left != right else "accepted_decision_unchanged"
    return {
        "claim_id": store.claim_id, "expected_decision": expected,
        "baseline_clauses": required, "swap_clauses": distractors,
        "first_parsed_decision_changed": (first_before != first_after
                                          if first_before is not None and first_after is not None else None),
        "outcome": outcome, "baseline": baseline, "swap": swapped,
    }


def run(arbiter: BlindArbiter, run_dir: Path, labels: list[dict]) -> dict:
    rows = []
    for label in labels:
        if label.get("coverage_decision", label.get("decision")) not in {"covered", "not_covered"}:
            continue
        store_file = run_dir / label["claim_id"] / "evidence-store.json"
        if not store_file.is_file():
            rows.append({"claim_id": label["claim_id"], "outcome": "missing_store"})
            continue
        store = EvidenceStore.model_validate_json(store_file.read_text(encoding="utf-8"))
        rows.append(evaluate_case(arbiter, store, label))
    if not rows:
        raise ValueError("No labelled coverage or exclusion cases.")
    return {"run": run_dir.name, "model": MODEL_ID, "outcomes": dict(Counter(row["outcome"] for row in rows)),
            "cases": rows}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("labels", type=Path)
    parser.add_argument("--out", type=Path, help="Output JSON. Defaults to context_swap.json in the run directory.")
    args = parser.parse_args()
    labels = json.loads(args.labels.read_text(encoding="utf-8"))
    report = run(modal_arbiter(), args.run_dir, labels)
    out = args.out or args.run_dir / "context_swap.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out}. Outcomes: {report['outcomes']}")


if __name__ == "__main__":
    main()
