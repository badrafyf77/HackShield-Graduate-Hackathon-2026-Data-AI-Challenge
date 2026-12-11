"""Reconcile ablation traces and score paired claim-level changes."""

import csv
import json
from collections import Counter
from pathlib import Path
from random import Random

from evals import bootstrap, scorecard
from evals.ablation import GEPA_ARM, VARIANTS
from evals.golden.run import read_json, write_json
from vericlaim.agents.consistency import missing_evidence
from vericlaim.models.fraud_prior import HISTORY_FIELDS, HISTORY_ID
from vericlaim.routing import exclusion
from vericlaim.schemas import EvidenceStore

CHECK_METRICS = {
    "decision_accuracy": "decision",
    "route_accuracy": "route",
    "decision_and_route_accuracy": "decision_and_route",
    "fraud_risk_accuracy": "fraud_risk",
}
METRICS = (*CHECK_METRICS, "automatic_rate", "automatic_precision", "human_review_rate", "fraud_review_rate")


def comparison_values(row: dict) -> tuple:
    route = row["final_route"]
    return (
        *(row["checks"][check] for check in CHECK_METRICS.values()),
        route == "automatic",
        row["checks"]["decision_and_route"] if route == "automatic" else None,
        route == "human_review",
        route == "fraud_review",
    )


def totals(rows: list[tuple]) -> list[dict]:
    return [scorecard.accuracy(list(values)) for values in zip(*rows, strict=True)]


def interval(samples: list[float]) -> dict:
    distribution = sorted(samples)
    return {"ci95": [bootstrap.percentile(distribution, 0.025), bootstrap.percentile(distribution, 0.975)]
            if distribution else None, "valid_resamples": len(distribution)}


def paired_metrics(
    baseline: list[tuple], variant: list[tuple], *, resamples: int = bootstrap.RESAMPLES, seed: int = bootstrap.SEED,
) -> dict:
    """Resample aligned claim IDs and recompute both arms' denominators in each draw."""
    pairs = list(zip(baseline, variant, strict=True))
    if not pairs or resamples < 1:
        raise ValueError("Paired comparisons require claims and at least one bootstrap resample.")
    observed = zip(totals(baseline), totals(variant), strict=True)
    samples = {metric: {"baseline": [], "variant": [], "delta": []} for metric in METRICS}
    random = Random(seed)
    for _ in range(resamples):
        left, right = zip(*random.choices(pairs, k=len(pairs)), strict=True)
        for name, before, after in zip(METRICS, totals(left), totals(right), strict=True):
            if before["value"] is not None:
                samples[name]["baseline"].append(before["value"])
            if after["value"] is not None:
                samples[name]["variant"].append(after["value"])
            if before["value"] is not None and after["value"] is not None:
                samples[name]["delta"].append(after["value"] - before["value"])
    result = {}
    for name, (before, after) in zip(METRICS, observed, strict=True):
        change = after["value"] - before["value"] if before["value"] is not None and after["value"] is not None else None
        result[name] = {
            "baseline": {**before, **interval(samples[name]["baseline"])},
            "variant": {**after, **interval(samples[name]["variant"])},
            "delta": change, **interval(samples[name]["delta"]),
        }
    return result


def read_trace(directory: Path, variant: str) -> dict:
    records = {}
    with (directory / variant / "traces.jsonl").open(encoding="utf-8") as file:
        for row in map(json.loads, file):
            claim_id = row["claim_id"]
            if claim_id in records:
                raise ValueError(f"{variant} repeats claim {claim_id}.")
            records[claim_id] = row
    return records


def claim_fields(record: dict) -> dict:
    decision = record["decision_json"]
    fraud = record["evidence_store"]["fraud"]
    return {
        "decision": decision["decision"], "route": decision["route"],
        "payment_eur": decision["eligible_amount_eur"], "risk": fraud["risk_level"], "risk_score": fraud["score"],
        "finding_count": len(record["evidence_store"]["consistency"].get("findings", [])),
    }


def claim_comparison(claim_id: str, variant: str, baseline: dict, candidate: dict) -> dict:
    before, after = claim_fields(baseline), claim_fields(candidate)
    label = baseline["label"]
    return {
        "claim_id": claim_id, "scenario": label.get("scenario_id"), "variant": variant,
        "expected_decision": label.get("decision", label.get("coverage_decision")), "expected_route": label["route"],
        **{f"baseline_{key}": value for key, value in before.items()},
        **{f"variant_{key}": value for key, value in after.items()},
        **{f"{key}_changed": before[key] != after[key] for key in ("decision", "route", "payment_eur", "risk")},
    }


def has_calls(record: dict, node: str) -> bool:
    return any(event["node"] == node and (event.get("llm_calls") or event.get("attempts"))
               for event in record["trace"])


def model_contribution(record: dict) -> bool:
    return any(item["source"] == "model" for item in record["evidence_store"]["fraud"].get("contributions", []))


def prior_eligible(record: dict) -> bool:
    store = EvidenceStore.model_validate(record["evidence_store"])
    history = next((item for item in store.evidences if item.evidence_id == HISTORY_ID), None)
    return bool(history and any(history.attributes.get(name) is not None for name in HISTORY_FIELDS)
                and not exclusion(store.evidences) and not missing_evidence(store.evidences))


def model_versions(records: dict) -> list[dict]:
    configured = {tuple(call.get(field) or "" for field in ("program", "model", "served_model", "prompt_version"))
                  for row in records.values() for event in row["trace"] for call in event.get("llm_calls", [])}
    return [dict(zip(("program", "model", "served_model", "prompt_version"), values, strict=True))
            for values in sorted(configured)]


def check_disabled(variant: str, record: dict) -> bool:
    store = record["evidence_store"]
    if variant == "no_image_agent":
        return not has_calls(record, "image") and not any(
            item["source_type"] == "image" and item["attributes"].get("analysis") == "vision"
            for item in store["evidences"])
    if variant == "no_consistency_auditor":
        return not store["consistency"].get("findings") and not store["consistency"]["issues"]
    if variant == "no_gbm_prior":
        return not model_contribution(record)
    return not has_calls(record, "arbitrate")


def specialist_evidence(record: dict, source_type: str) -> list[dict]:
    return sorted((item for item in record["evidence_store"]["evidences"] if item["source_type"] == source_type),
                  key=lambda item: item["evidence_id"])


def route_summary(rows: list[dict]) -> dict:
    changes = [row for row in rows if row["route_changed"]]
    return {
        "decision_changes": sum(row["decision_changed"] for row in rows),
        "route_changes": len(changes),
        "payment_changes": sum(row["payment_eur_changed"] for row in rows),
        "risk_level_changes": sum(row["risk_changed"] for row in rows),
        "route_transitions": [{"from": before, "to": after, "count": count}
                              for (before, after), count in sorted(Counter(
                                  (row["baseline_route"], row["variant_route"]) for row in changes).items())],
    }


def write_report(directory: Path) -> dict:
    manifest = read_json(directory / "capture.json")
    ids = manifest["claim_ids"]
    if not ids or len(set(ids)) != len(ids):
        raise ValueError("The capture must list distinct matched claim IDs.")
    variants = manifest["variants"]
    if ("baseline" not in variants or len(variants) < 2 or set(variants) - (set(VARIANTS) | {GEPA_ARM})):
        raise ValueError("The capture must list a baseline and known comparison arms.")
    traces = {name: read_trace(directory, name) for name in variants}
    baseline = traces["baseline"]
    for name, records in traces.items():
        if set(records) != set(ids):
            raise ValueError(f"{name} does not match the captured development cohort.")
        if any(not records[key].get("label") or records[key]["label"] != baseline[key]["label"]
               or records[key]["claim"] != baseline[key]["claim"] for key in ids):
            raise ValueError(f"{name} does not use identical inputs and labels.")
    scores = {name: [scorecard.score(records[key]) for key in ids] for name, records in traces.items()}
    baseline_values = list(map(comparison_values, scores["baseline"]))
    pairs, comparisons = [], {}
    for name in variants:
        if name == "baseline":
            continue
        records = traces[name]
        isolation = {}
        if name == GEPA_ARM:
            before, after = model_versions(baseline), model_versions(records)
            base_arbiter = {row["prompt_version"] for row in before if row["program"] == "Arbitrate"}
            gepa_arbiter = {row["prompt_version"] for row in after if row["program"] == "Arbitrate"}
            if manifest["mode"] == "live" and (not base_arbiter or not gepa_arbiter or base_arbiter & gepa_arbiter):
                raise ValueError("The live GEPA arm must use a distinct arbiter prompt.")
            isolation = {
                "baseline_arbiter_prompt_versions": sorted(base_arbiter),
                "gepa_arbiter_prompt_versions": sorted(gepa_arbiter),
                "non_arbiter_model_versions_match": [row for row in before if row["program"] != "Arbitrate"]
                == [row for row in after if row["program"] != "Arbitrate"],
                "evidence_store_changes": [key for key in ids if baseline[key]["evidence_store"] != records[key]["evidence_store"]],
            }
        else:
            failed = [key for key in ids if not check_disabled(name, records[key])]
            if failed:
                raise ValueError(f"{name} still recorded the disabled component for {', '.join(failed)}.")
            isolation["disabled_component_absent"] = len(ids)
        differences = [claim_comparison(key, name, baseline[key], records[key]) for key in ids]
        pairs.extend(differences)
        comparisons[name] = {
            "metrics": paired_metrics(baseline_values, list(map(comparison_values, scores[name]))),
            **route_summary(differences),
            "isolation_check": {
                **isolation,
                "document_evidence_changes": [key for key in ids if specialist_evidence(baseline[key], "pdf")
                                              != specialist_evidence(records[key], "pdf")],
                "image_evidence_changes": [key for key in ids if specialist_evidence(baseline[key], "image")
                                           != specialist_evidence(records[key], "image")],
            },
        }
    report = {
        "capture": manifest, "bootstrap": {"resamples": bootstrap.RESAMPLES, "seed": bootstrap.SEED,
                                           "interval": "paired claim percentile, 95%"},
        "models": {name: model_versions(records) for name, records in traces.items()},
        "activation": {name: {
            "claims_with_model_vision": sum(has_calls(row, "image") for row in records.values()),
            "claims_with_consistency_findings": sum(bool(row["evidence_store"]["consistency"].get("findings"))
                                                    for row in records.values()),
            "claims_eligible_for_gbm": sum(prior_eligible(row) for row in records.values()),
            "claims_with_gbm_contribution": sum(model_contribution(row) for row in records.values()),
            "claims_with_gbm_error": sum(any(event["node"] == "fraud" and
                                            any(error["where"] == "lightgbm prior" for error in event["exceptions"])
                                            for event in row["trace"] if "exceptions" in event)
                                         for row in records.values()),
            "claims_with_arbiter": sum(has_calls(row, "arbitrate") for row in records.values()),
        } for name, records in traces.items()},
        "phase6": {name: scorecard.summary(rows, name) for name, rows in scores.items()},
        "comparisons": comparisons,
    }
    write_json(directory / "ablation.json", report)
    with (directory / "ablation-pairs.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(pairs[0]))
        writer.writeheader()
        writer.writerows(pairs)
    write_table(directory / "ablation.md", report)
    print(f"Ablation report {directory / 'ablation.md'}", flush=True)
    return report


def write_table(path: Path, report: dict) -> None:
    metric = "decision_and_route_accuracy"
    baseline = next(iter(report["comparisons"].values()))["metrics"][metric]["baseline"]
    cohort = "development" if report["capture"]["split"] in {"dev", "photo/dev"} else "frozen test"
    lines = [
        f"# Matched {cohort} ablations", "",
        f"{report['capture']['split']} · {len(report['capture']['claim_ids'])} claims · {report['capture']['mode']}", "",
        "| Variant | Decision + route correct | Change vs baseline (95% CI) | Decision changes | Route changes |",
        "|---|---:|---:|---:|---:|",
        f"| Full pipeline | {baseline['numerator']}/{baseline['denominator']} | — | — | — |",
    ]
    for name, row in report["comparisons"].items():
        values = row["metrics"][metric]
        correct = values["variant"]
        ci = values["ci95"]
        delta = (f"{values['delta'] * 100:+.1f} pp [{ci[0] * 100:+.1f}, {ci[1] * 100:+.1f}]" if ci else "—")
        lines.append(f"| {name.replace('_', ' ')} | {correct['numerator']}/{correct['denominator']} | "
                     f"{delta} | {row['decision_changes']} | {row['route_changes']} |")
    lines.extend(["", f"The paired bootstrap resamples claim IDs. The intervals describe this {cohort} cohort.",
                  "See ablation.json for stage metrics and ablation-pairs.csv for matched claim outcomes.", ""])
    path.write_text("\n".join(lines), encoding="utf-8")
