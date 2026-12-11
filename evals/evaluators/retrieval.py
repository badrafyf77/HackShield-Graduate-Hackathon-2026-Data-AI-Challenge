"""Score the clauses returned by the five contract searches in a trace."""

from statistics import mean


def evaluate(record: dict, k: int = 1) -> dict:
    required = set((record.get("label") or {}).get("required_citations") or [])
    events = [event for event in record["trace"] if event["node"] == "contract"]
    ranks = {}
    for event in events:
        for item in event.get("retrieved", []):
            clause, rank = item["clause_id"], item["rank"]
            ranks[clause] = min(rank, ranks.get(clause, rank))
    hits = {clause for clause in required if ranks.get(clause, k + 1) <= k}
    relevant_ranks = [ranks[clause] for clause in required & ranks.keys()]
    return {
        "required": sorted(required), "best_rank_by_clause": dict(sorted(ranks.items())),
        "missing_at_k": sorted(required - hits), "contract_stage_present": bool(events),
        "hit_at_k": bool(hits) if required else None,
        "recall_at_k": len(hits) / len(required) if required else None,
        "reciprocal_rank": (1 / min(relevant_ranks) if relevant_ranks else 0) if required else None,
    }


def summarize(rows: list[dict], k: int = 1) -> dict:
    eligible = [row for row in rows if row["required"]]
    return {
        "k_per_facet": k, "claims": len(rows), "eligible_claims": len(eligible),
        "eligible_without_contract_stage": sum(not row["contract_stage_present"] for row in eligible),
        "hit_rate_at_k": mean(row["hit_at_k"] for row in eligible) if eligible else None,
        "recall_at_k": mean(row["recall_at_k"] for row in eligible) if eligible else None,
        "mrr": mean(row["reciprocal_rank"] for row in eligible) if eligible else None,
    }
