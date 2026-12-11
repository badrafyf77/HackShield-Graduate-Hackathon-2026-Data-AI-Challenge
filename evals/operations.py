"""Aggregate measured latency, tokens, and available model costs."""

import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean

from evals.bootstrap import percentile

USD_TO_EUR = 0.92  # Fixed reporting conversion used in the Phase 4 analysis, separate from USD trace prices.


def _stats(values: list[float]) -> dict:
    return {"n": len(values), "mean": mean(values) if values else None,
            "p95": percentile(sorted(values), 0.95) if values else None}


def _tokens(usage: dict) -> int | None:
    if isinstance(usage.get("total_tokens"), int):
        return usage["total_tokens"]
    if isinstance(usage.get("prompt_tokens"), int) and isinstance(usage.get("completion_tokens"), int):
        return usage["prompt_tokens"] + usage["completion_tokens"]
    return None


def _event_operations(event: dict) -> dict:
    calls = event.get("llm_calls", [])
    usage = [_tokens(item) for call in calls for item in call.get("usage", []) if isinstance(item, dict)]
    if not usage:
        usage = [_tokens(item) for item in (event.get("usage") or {}).values() if isinstance(item, dict)]
    token_values = [value for value in usage if value is not None]
    cost = event.get("cost_usd")
    return {
        "stage": event["node"],
        "latency_ms": event["duration_ms"],
        "tokens": sum(token_values) if token_values or not calls else None,
        "cost_usd": cost if calls else (0 if cost is None else cost),
        "llm_calls": len(calls),
        "regenerations": max((event.get("attempts") or 1) - 1, 0)
        + sum(max((call.get("lm_requests") or 1) - 1, 0) for call in calls),
        "models": sorted({call.get("served_model") or call["model"] for call in calls
                          if call.get("served_model") or call.get("model")}),
    }


def _sum_known(values: list[int | float | None]) -> float | None:
    if None in values:
        return None
    return sum(values)


def _group(rows: list[dict]) -> dict:
    costs = [row["cost_usd"] for row in rows if row["cost_usd"] is not None]
    tokens = [row["tokens"] for row in rows if row["tokens"] is not None]
    return {
        "observations": len(rows), "latency_ms": _stats([row["latency_ms"] for row in rows]),
        "tokens": _stats(tokens), "recorded_tokens": sum(tokens) if tokens else None,
        "cost_usd": _stats(costs), "cost_eur": _stats([cost * USD_TO_EUR for cost in costs]),
        "recorded_cost_usd": sum(costs) if costs else None, "unknown_cost": len(rows) - len(costs),
        "regenerations": _stats([row["regenerations"] for row in rows]),
    }


def summarize(records: list[dict], out: Path) -> dict:
    claims, by_stage = [], defaultdict(list)
    for record in records:
        events = [_event_operations(event) for event in record["trace"]]
        for event in events:
            by_stage[event["stage"]].append(event)
        calls = [event for event in events if event["llm_calls"]]
        claims.append({
            "claim_id": record["claim_id"], "scenario_id": record.get("scenario_id"),
            "latency_ms": sum(event["latency_ms"] for event in events),
            "tokens": _sum_known([event["tokens"] for event in calls]),
            "cost_usd": _sum_known([event["cost_usd"] for event in events]),
            "llm_calls": sum(event["llm_calls"] for event in events),
            "regenerations": sum(event["regenerations"] for event in events),
            "model_stages": calls,
        })

    fields = ("claim_id", "scenario_id", "latency_ms", "tokens", "cost_usd", "cost_eur", "llm_calls", "regenerations")
    with (out / "operations.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for claim in claims:
            row = {field: claim[field] for field in fields if field != "cost_eur"}
            row["cost_eur"] = claim["cost_usd"] * USD_TO_EUR if claim["cost_usd"] is not None else None
            writer.writerow(row)

    def ranked(field: str, candidates: list[dict]) -> list[dict]:
        return sorted(candidates, key=lambda row: (-row[field], row["claim_id"]))[:10]

    priced = [claim for claim in claims if claim["llm_calls"] and claim["cost_usd"] is not None]
    tokenized = [claim for claim in claims if claim["llm_calls"] and claim["tokens"] is not None]
    return {
        "claim_latency_basis": "sum of recorded node durations; parallel nodes can overlap",
        "usd_to_eur_reporting_factor": USD_TO_EUR,
        "claims": _group(claims), "stages": {node: _group(rows) for node, rows in sorted(by_stage.items())},
        "fully_priced_model_claims": len(priced),
        "model_claims": sum(bool(claim["llm_calls"]) for claim in claims),
        "top_priced_claims": ranked("cost_usd", priced),
        "top_token_claims": ranked("tokens", tokenized),
        "served_models": sorted({model for claim in claims for event in claim["model_stages"] for model in event["models"]}),
    }
