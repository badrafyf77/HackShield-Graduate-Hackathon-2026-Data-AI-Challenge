"""Score one dev trace export without running the pipeline or calling models.

    python -m evals.scorecard RUN_DIR/traces.jsonl [--out DIR]
"""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from unicodedata import normalize

from pydantic import ValidationError

from evals.evaluators import arbiter_citations, arbiter_disagreement, vision_part, vision_severity
from evals.generator.templates import FR_PARTS
from evals.vision_metrics import SEVERITIES, image_observations, llm_severity
from vericlaim.agents.parts import Part, part_from_label
from vericlaim.routing import decide
from vericlaim.schemas import EvidenceStore

FINDINGS = {
    "estimate_before_incident": "C04-DATE",
    "amount_mismatch": "C04-AMOUNT",
    "severity_mismatch": "C04-SEVERITY",
    "type_parts": "TYPE-PARTS",
}
ESTIMATE_FIELDS = {
    "estimate_amount_eur": ("amount_eur", "ev-pdf-estimate-amount"),
    "estimate_date": ("estimate_date", "ev-pdf-estimate-date"),
    "estimate_parts": ("parts", "ev-pdf-damaged-parts"),
}
STAGES = ("intake", "classify", "document", "image", "consistency", "fraud", "arbitrate", "router")
ROUTES = ("automatic", "human_review", "fraud_review")
IMAGE_SOURCES = {"synthetic_svg": "drawing", "vehide_test_photo": "photo"}
CHECKS = {
    "intake": ("intake_domain",),
    "classify": ("incident_type",),
    "document": tuple(ESTIMATE_FIELDS),
    "fraud": ("fraud_risk",),
    "arbitrate": ("arbiter_matches_rules", "arbiter_matches_label"),
    "router": ("route",),
    "end_to_end": ("decision", "decision_and_route"),
}


def rate(numerator: int, denominator: int) -> dict:
    return {"numerator": numerator, "denominator": denominator,
            "value": numerator / denominator if denominator else None}


def match(expected, predicted) -> bool | None:
    return None if expected is None else expected == predicted


def _part_words(text: str) -> str:
    plain = normalize("NFKD", text.casefold()).encode("ascii", errors="ignore").decode("ascii")
    return " ".join(plain.replace("-", " ").replace("_", " ").split())


DOCUMENT_PART_ALIASES = {_part_words(label): _part_words(part) for part, label in FR_PARTS.items()}


def canonical_parts(parts: list[str]) -> set[str]:
    keys = set()
    for item in parts:
        part = part_from_label(item)
        normalized = _part_words(item)
        keys.add(DOCUMENT_PART_ALIASES.get(normalized, normalized) if part is Part.OTHER else part.value)
    return keys


def score_images(claim: dict, label: dict, evidences: list[dict]) -> list[dict]:
    if "image_observations" not in label:
        return []
    scores = []
    for path, truth, attributes in image_observations(claim, label, evidences):
        source = IMAGE_SOURCES.get(truth.get("source"))
        if source is None or truth.get("severity") not in SEVERITIES:
            continue
        severity = vision_severity.evaluate(truth["severity"], attributes)
        scores.append({
            "attachment": path,
            "source": source,
            "analysis": attributes.get("analysis"),
            "expected_part": truth.get("part"),
            "predicted_parts": attributes.get("parts"),
            "part_correct": vision_part.evaluate(truth.get("part"), attributes) if "part" in truth else None,
            "expected_severity": truth["severity"],
            "llm_severity": llm_severity(attributes),
            "llm_severity_correct": severity["llm"],
            "yolo_severity": attributes.get("detector_severity"),
            "yolo_severity_correct": severity["yolo"],
        })
    return scores


def score(record: dict) -> dict:
    claim, label = record.get("claim") or {}, record.get("label") or {}
    events = {event["node"]: event for event in record["trace"]}
    raw_store = record.get("evidence_store") or {}
    evidences = raw_store.get("evidences", [])
    facts = {item["evidence_id"]: item.get("attributes", {}) for item in evidences}
    expected, predicted = {}, {}
    checks = {}

    actual_intake = events.get("intake")
    expected["intake_domain"] = claim.get("domain") == "auto" if claim.get("domain") else None
    predicted["intake_domain"] = None
    if actual_intake is not None:
        if "invalid_input" not in actual_intake.get("errors", []):
            predicted["intake_domain"] = raw_store.get("domain") == "auto" if raw_store.get("domain") else None
        elif (actual_intake.get("detail") or "").startswith("Invalid domain:"):
            predicted["intake_domain"] = False
    checks["intake_domain"] = match(expected["intake_domain"], predicted["intake_domain"]) \
        if predicted["intake_domain"] is not None else None

    raw_incident = (claim.get("incident") or {}).get("type")
    expected["incident_type"] = (label.get("incident_type") or raw_incident or "").strip().casefold().replace(" ", "_") or None
    predicted["incident_type"] = facts.get("ev-form-incident-type", {}).get("incident_type")
    checks["incident_type"] = match(expected["incident_type"], predicted["incident_type"]) if "classify" in events else None

    estimate = label.get("estimate") or {}
    for name, (field, evidence_id) in ESTIMATE_FIELDS.items():
        actual = facts.get(evidence_id, {})
        expected[name], predicted[name] = estimate.get(field), actual.get(field)
        if "document" not in events:
            checks[name] = None
        elif field == "parts" and expected[name] is not None:
            checks[name] = canonical_parts(expected[name]) == canonical_parts(predicted[name] or [])
        else:
            checks[name] = match(expected[name], predicted[name])

    consistency = raw_store.get("consistency") or {}
    contradictions = label.get("contradictions")
    expected["findings"] = sorted({FINDINGS[tag] for tag in contradictions if tag in FINDINGS}) \
        if contradictions is not None else None
    predicted["findings"] = sorted({item["code"] for item in consistency.get("findings", [])}) \
        if "consistency" in events else None

    decision = record.get("decision_json") or record
    for name, reference, actual in (
        ("fraud_risk", label.get("fraud_risk"), (raw_store.get("fraud") or {}).get("risk_level")),
        ("route", label.get("route"), events.get("router", {}).get("detail") or decision.get("route")),
        ("decision", label.get("decision", label.get("coverage_decision")), decision.get("decision")),
    ):
        expected[name], predicted[name] = reference, actual
        checks[name] = match(reference, actual)
    if "fraud" not in events:
        checks["fraud_risk"] = None
    if "router" not in events:
        checks["route"] = None
    checks["decision_and_route"] = (
        match((expected["decision"], expected["route"]), (decision.get("decision"), decision.get("route")))
        if expected["decision"] is not None and expected["route"] is not None else None
    )

    try:
        store = EvidenceStore.model_validate(raw_store)
    except ValidationError:
        store = None
    rejected = actual_intake is not None and "invalid_input" in actual_intake.get("errors", [])
    citations = arbiter_citations.evaluate(events.get("arbitrate", {}), store, skipped=rejected)
    rules = decide(store).decision if store is not None and citations["parsed_decisions"] else None
    disagreement = arbiter_disagreement.evaluate(citations["parsed_decisions"], rules)
    accepted = citations["validated_decision"] if citations["outcome"] in {"first_pass", "recovered"} else None
    checks["arbiter_matches_rules"] = match(rules, accepted) if accepted is not None else None
    checks["arbiter_matches_label"] = match(expected["decision"], accepted) if accepted is not None else None

    images = [item.get("attributes", {}) for item in evidences if item.get("source_type") == "image"]
    vision_outputs = [attributes for attributes in images if attributes.get("analysis") == "vision"]
    return {
        "claim_id": record["claim_id"],
        "scenario_id": label.get("scenario_id"),
        "labelled": bool(label),
        "recorded_stages": [node for node in STAGES if node in events],
        "final_route": decision.get("route"),
        "expected": expected,
        "predicted": predicted,
        "checks": checks,
        "images": score_images(claim, label, evidences) if claim else [],
        "vision_outputs": {
            "count": len(vision_outputs),
            "parts_in_vocabulary": sum(vision_part.valid_parts(item) for item in vision_outputs),
            "severity_in_vocabulary": sum(llm_severity(item) in SEVERITIES for item in vision_outputs),
        },
        "arbiter": {**citations, **disagreement},
    }


def accuracy(values: list[bool | None]) -> dict:
    return rate(values.count(True), len(values) - values.count(None))


def summary(rows: list[dict], run: str) -> dict:
    checks = {
        stage: {name: accuracy([row["checks"][name] for row in rows]) for name in names}
        for stage, names in CHECKS.items()
    }
    findings = [row for row in rows if row["expected"]["findings"] is not None and row["predicted"]["findings"] is not None]
    finding_matches = {
        code: {
            "precision": rate(sum(code in row["expected"]["findings"] and code in row["predicted"]["findings"]
                                  for row in findings), sum(code in row["predicted"]["findings"] for row in findings)),
            "recall": rate(sum(code in row["expected"]["findings"] and code in row["predicted"]["findings"]
                               for row in findings), sum(code in row["expected"]["findings"] for row in findings)),
        }
        for code in FINDINGS.values()
    }
    labelled_codes = set(FINDINGS.values())
    checks["consistency"] = {
        "claims_with_labels_and_stage": len(findings),
        "labelled_findings": finding_matches,
        "findings_without_reference": dict(Counter(
            code for row in rows for code in (row["predicted"]["findings"] or []) if code not in labelled_codes
        )),
    }
    images = [image for row in rows for image in row["images"]]
    checks["image"] = {}
    for source in IMAGE_SOURCES.values():
        group = [image for image in images if image["source"] == source]
        metrics = ("part_correct", "llm_severity_correct") + (("yolo_severity_correct",) if source == "photo" else ())
        checks["image"][source] = {
            name: {"accuracy": accuracy([item[name] for item in group]),
                   "coverage": rate(sum(item[name] is not None for item in group), len(group))}
            for name in metrics
        }

    arbiter_rows = [row["arbiter"] for row in rows]
    outcomes = Counter(item["outcome"] for item in arbiter_rows)
    arbiter_scored = sum(outcomes[key] for key in ("first_pass", "recovered", "exhausted", "unresolved"))
    attempts = sum(item["parsed_attempts"] for item in arbiter_rows)
    checks["arbitrate"].update({
        "claims_with_disagreement": accuracy([item["disagreed_with_rules"] for item in arbiter_rows]),
        "attempts_with_disagreement": rate(sum(item["wrong_attempts"] for item in arbiter_rows), attempts),
        "invalid_citation_attempts": rate(sum(item["invalid_attempts"] for item in arbiter_rows), attempts),
        "malformed_or_failed_attempts": sum(item["malformed_attempts"] for item in arbiter_rows),
        "recovered_after_retry": rate(outcomes["recovered"], arbiter_scored),
        "exhausted_retries": rate(outcomes["exhausted"], arbiter_scored),
        "outcome_counts": dict(outcomes),
    })

    routed = [row for row in rows if row["expected"]["route"] is not None and row["predicted"]["route"] is not None
              and "router" in row["recorded_stages"]]
    by_route = {}
    for route in ROUTES:
        correct = sum(row["expected"]["route"] == row["predicted"]["route"] == route for row in routed)
        by_route[route] = {
            "precision": rate(correct, sum(row["predicted"]["route"] == route for row in routed)),
            "recall": rate(correct, sum(row["expected"]["route"] == route for row in routed)),
        }
    automatic = [row for row in rows if row["final_route"] == "automatic"]
    decisions = [row["final_route"] for row in rows if row["final_route"] is not None]
    checks["router"].update({
        "by_route": by_route,
        "automatic_route_precision": accuracy([row["checks"]["decision_and_route"] for row in automatic]),
        "human_review_rate": rate(decisions.count("human_review"), len(decisions)),
    })

    return {
        "run": run,
        "claims": len(rows),
        "labelled_claims": sum(row["labelled"] for row in rows),
        "stage_coverage": {
            node: rate(sum(node in row["recorded_stages"] for row in rows), len(rows)) for node in STAGES
        },
        "vision_output_checks": {
            key: sum(row["vision_outputs"][key] for row in rows)
            for key in ("count", "parts_in_vocabulary", "severity_in_vocabulary")
        },
        "stages": checks,
    }


def write_scorecard(trace_file: Path, out: Path, *, save_metrics: bool = True) -> dict:
    rows = []
    claim_ids = set()
    run = None
    with trace_file.open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            record = json.loads(line)
            if not rows:
                run = record.get("run")
            if record.get("run") != run or record["claim_id"] in claim_ids:
                raise ValueError("Expected one run with unique claim IDs.")
            claim_ids.add(record["claim_id"])
            rows.append(score(record))
    if not rows:
        raise ValueError("No claims in the trace export.")

    metrics = summary(rows, run or trace_file.parent.name)
    out.mkdir(parents=True, exist_ok=True)
    if save_metrics:
        (out / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    with (out / "per_claim.csv").open("w", newline="", encoding="utf-8") as stream:
        fields = ("claim_id", "scenario_id", "labelled", "final_route", *[key for names in CHECKS.values() for key in names],
                  "recorded_stages", "expected", "predicted", "arbiter", "images", "vision_outputs")
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({
                key: json.dumps(value, ensure_ascii=False) if isinstance(value, (dict, list)) else value
                for key, value in (row | row["checks"]).items() if key != "checks"
            })
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("trace_file", type=Path)
    parser.add_argument("--out", type=Path, help="Defaults to the trace export directory.")
    args = parser.parse_args()
    out = args.out or args.trace_file.parent
    metrics = write_scorecard(args.trace_file, out)
    print(f"Scored {metrics['claims']} claims in {metrics['run']}.")
    print(f"Wrote {out / 'metrics.json'} and {out / 'per_claim.csv'}.")


if __name__ == "__main__":
    main()
