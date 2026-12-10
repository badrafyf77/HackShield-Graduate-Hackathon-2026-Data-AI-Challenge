"""Apply the code-checkable rules of evals/analysis/rubric.md to pipeline outputs.

    python evals/rubric.py RUN_DIR LABELS [--contract PATH] [--csv OUT]

LABELS is a split's labels.json (keys decision / route / fraud_risk / required_citations / perturbation) or the
organisers' expected-results.json (key coverage_decision instead of decision). Each rule gives True (Pass),
False (Fail) or None (N/A). A claim passes when no applicable rule fails.
"""

import argparse
import csv
import json
import string
import sys
from pathlib import Path

DEFAULT_CONTRACT = Path("data/synthetic-dataset/contracts/auto-policy-synthetic.md")
ACCUSING = {"fraud", "fraudulent", "fraude", "frauduleux", "frauduleuse", "lie", "liar", "lied", "mensonge", "fake", "faux"}
CONCLUSION_WORDS = {"covered", "couvert", "couverte", "eligible", "payable", "payment", "paiement"}
STORE_KEYS = {"claim_id", "domain", "evidences", "fraud", "consistency"}
MODEL_FAILURE_PERTURBATIONS = {"model_timeout", "malformed_model_output"}


def _words(text: str) -> set[str]:
    cleaned = "".join(ch.lower() if ch.isalnum() else " " for ch in text)
    return set(cleaned.split())


def _amounts(text: str) -> set[float]:
    found = set()
    for token in text.replace(" ", " ").replace(" ", " ").split():
        token = token.strip(string.punctuation.replace(",", "").replace(".", "")).rstrip(".,")
        if any(ch.isdigit() for ch in token) and all(ch.isdigit() or ch in ",." for ch in token):
            try:
                found.add(float(token.replace(",", "")))
            except ValueError:
                pass
    return found


def contract_clauses(path: Path) -> set[str]:
    clauses = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("## Clause "):
            clauses.add(line.removeprefix("## Clause ").split()[0])
    return clauses


def _attribute(store: dict, evidence_id: str, key: str):
    for evidence in store.get("evidences", []):
        if evidence.get("evidence_id") == evidence_id:
            return (evidence.get("attributes") or {}).get(key)
    return None


def judge(case: Path, label: dict | None, clauses: set[str]) -> dict[str, bool | None]:
    decision_path, store_path, letter_path = case / "decision.json", case / "evidence-store.json", case / "letter.md"
    usable = decision_path.is_file() and store_path.is_file()
    rules: dict[str, bool | None] = {"P1": usable and STORE_KEYS <= set(json.loads(store_path.read_text(encoding="utf-8")))}
    if not usable:
        return rules
    d = json.loads(decision_path.read_text(encoding="utf-8"))
    store = json.loads(store_path.read_text(encoding="utf-8"))
    letter = letter_path.read_text(encoding="utf-8") if letter_path.is_file() else None
    citations = d.get("citations") or []
    evidence_ids = {e.get("evidence_id") for e in store.get("evidences", [])}
    covered, automatic = d.get("decision") == "covered", d.get("route") == "automatic"

    if label:
        expected_decision = label.get("decision", label.get("coverage_decision"))
        rules["D1"] = d.get("decision") == expected_decision
        rules["D2"] = d.get("route") == label.get("route")
        rules["D3"] = store.get("fraud", {}).get("risk_level") == label.get("fraud_risk")
        required = label.get("required_citations")
        rules["D4"] = None if required is None else set(required) <= set(citations)
        perturbation = label.get("perturbation") or ""
        rules["P2"] = None if perturbation not in MODEL_FAILURE_PERTURBATIONS else not (covered and automatic)

    estimate = _attribute(store, "ev-pdf-estimate-amount", "amount_eur")
    deductible = _attribute(store, "ev-form-policy-deductible", "deductible_eur")
    amount = d.get("eligible_amount_eur")
    rules["A1"] = None if not covered else (
        estimate is not None and deductible is not None and amount is not None
        and abs(float(amount) - (float(estimate) - float(deductible))) <= 0.01)
    rules["A2"] = None if covered else amount is None
    rules["A3"] = d.get("needs_human_review") is (not automatic)
    confidence = d.get("confidence")
    rules["A4"] = isinstance(confidence, (int, float)) and 0 <= confidence <= 1
    rules["A5"] = bool((d.get("explanation") or "").strip())
    rules["A6"] = (d.get("decision") == "undetermined") if d.get("route") == "human_review" and "C-03" in citations else None
    rules["A7"] = (bool(d.get("fraud_signals")) and bool(store.get("consistency", {}).get("issues"))) \
        if d.get("route") == "fraud_review" else None
    rules["A8"] = (d.get("decision") == "undetermined") if d.get("route") == "fraud_review" else None

    trace_path = case / "trace.jsonl"
    intake_failed = trace_path.is_file() and any(
        json.loads(line).get("node") == "intake" and "invalid_input" in json.loads(line).get("errors", [])
        for line in trace_path.read_text(encoding="utf-8").splitlines() if line.strip())
    # D4: an intake failure (§3 R1) takes no decision, so it has nothing to cite.
    rules["T1"] = None if intake_failed else bool(citations)
    rules["T2"] = all(c in evidence_ids for c in citations if c.startswith("ev-"))
    rules["T3"] = all(c in clauses for c in citations if c.startswith("C-"))
    contributions = store.get("fraud", {}).get("contributions") or []
    rules["T4"] = all(i in evidence_ids for c in contributions for i in c.get("evidence_ids", []))

    signal_text = " ".join([*(d.get("fraud_signals") or []), *(store.get("fraud", {}).get("signals") or []),
                            *(c.get("signal", "") for c in contributions)])
    rules["F1"] = not (_words(signal_text) & ACCUSING)
    rules["L1"] = letter is not None
    if letter is not None:
        letter_words = _words(letter)
        rules["F2"] = not (letter_words & ACCUSING)
        rules["L2"] = (amount is not None and any(abs(a - float(amount)) <= 0.01 for a in _amounts(letter))) if covered else None
        rules["L3"] = not (letter_words & CONCLUSION_WORDS or _amounts(letter) - _amounts(d.get("claim_id", ""))) \
            if d.get("decision") == "undetermined" else None
        rules["L4"] = not ({"eur", "payment", "paiement", "payable"} & letter_words) if d.get("decision") == "not_covered" else None
    return rules


def load_labels(path: Path) -> dict[str, dict]:
    items = json.loads(path.read_text(encoding="utf-8"))
    return {item["claim_id"]: item for item in items}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("labels", type=Path)
    parser.add_argument("--contract", type=Path, default=DEFAULT_CONTRACT)
    parser.add_argument("--csv", type=Path)
    args = parser.parse_args()
    labels, clauses = load_labels(args.labels), contract_clauses(args.contract)
    rows = []
    for case in sorted(p for p in args.run_dir.iterdir() if p.is_dir() and (p / "decision.json").is_file()):
        rules = judge(case, labels.get(case.name), clauses)
        failed = sorted(rule for rule, ok in rules.items() if ok is False)
        rows.append({"claim_id": case.name, "pass": not failed, "failed": " ".join(failed), **rules})
        print(f"{case.name}  {'PASS' if not failed else 'FAIL ' + ', '.join(failed)}")
    passed = sum(row["pass"] for row in rows)
    print(f"{passed}/{len(rows)} claims pass every applicable rule")
    if args.csv:
        names = sorted({key for row in rows for key in row} - {"claim_id", "pass", "failed"})
        with args.csv.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=["claim_id", "pass", "failed", *names])
            writer.writeheader()
            writer.writerows(rows)
    sys.exit(0 if passed == len(rows) else 1)


if __name__ == "__main__":
    main()
