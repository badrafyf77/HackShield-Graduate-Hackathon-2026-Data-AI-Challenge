"""Prepare a blind citation-review queue from a saved dev trace export."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from random import Random

OUT = Path(__file__).resolve().parent
SEED = 7_103
CONCLUSION_FIELDS = ("decision", "route", "explanation", "eligible_amount_eur")
REVIEW_SPLITS = ("train", "dev", "test")
RATIOS = (0.15, 0.40, 0.45)
DISTRACTORS = {
    "covered": ("C-02", "C-03", "C-04"),
    "not_covered": ("C-03", "C-04", "C-05"),
    "undetermined": ("C-02", "C-05"),
}
REMOVALS = (
    "ev-pdf-estimate-amount", "ev-form-policy-deductible", "ev-form-incident-type",
    "ev-form-policy-coverage", "C-01", "C-05",
)


def _outcome(pair: dict) -> tuple[str, str]:
    conclusion = pair["conclusion"]
    return conclusion["decision"], conclusion["route"]


def _evidence_index(record: dict) -> dict[str, str]:
    index = {}
    for item in record["evidence_store"]["evidences"]:
        index[item["evidence_id"]] = item["claim"]
        if item["source_type"] == "contract":
            clause_id = item["attributes"].get("clause_id")
            if clause_id:
                index[clause_id] = item["claim"]
    return index


def _bundle(citations: list[str], index: dict[str, str]) -> list[dict]:
    return [{"citation_id": key, "text": index.get(key)} for key in dict.fromkeys(citations)]


def _pair_id(run: str, claim_id: str, variant: str) -> str:
    payload = f"{run}/{claim_id}/{variant}".encode()
    return f"P-{hashlib.sha256(payload).hexdigest()[:14]}"


def _pilot(train: list[dict], random: Random) -> list[dict]:
    train = random.sample(train, len(train))
    chosen = []
    for variant in ("original", "unrelated_clause"):
        candidates = [pair for pair in train if pair["variant"] == variant]
        first_by_decision = {}
        for pair in candidates:
            first_by_decision.setdefault(_outcome(pair), pair)
        chosen.extend(first_by_decision.values())
        remaining = [pair for pair in candidates if pair not in first_by_decision.values()]
        chosen.extend(remaining[:max(0, (6 if variant == "original" else 4) - len(first_by_decision))])
    partial = [pair for pair in train if pair["variant"] == "missing_decisive_item"]
    chosen.extend(partial[:12 - len(chosen)])
    chosen.extend([pair for pair in train if pair not in chosen][:12 - len(chosen)])
    random.shuffle(chosen)
    return chosen


def prepare(records: list[dict], *, seed: int = SEED, target: int = 120) -> tuple[list[dict], dict]:
    runs = {record["run"] for record in records}
    if len(runs) != 1 or len({record["claim_id"] for record in records}) != len(records):
        raise ValueError("Expected one trace export with unique claim IDs.")
    run = runs.pop()
    random = Random(seed)
    eligible = [record for record in sorted(records, key=lambda item: item["claim_id"])
                if record["decision_json"].get("citations")]
    indexes = {record["claim_id"]: _evidence_index(record) for record in eligible}
    partial = [record for record in eligible
               if record["decision_json"]["decision"] == "covered"
               and len(set(record["decision_json"]["citations"])) > 2]
    extra = target - 2 * len(eligible)
    if extra < 0 or extra > len(partial):
        raise ValueError("Target cannot be reached using cited decisions and the available covered contrasts.")
    partial_ids = {record["claim_id"] for record in random.sample(partial, extra)}
    groups = []
    for record in eligible:
        claim_id = record["claim_id"]
        decision = record["decision_json"]
        conclusion = {field: decision.get(field) for field in CONCLUSION_FIELDS}
        index = indexes[claim_id]
        original = _bundle(decision["citations"], index)
        distractors = [key for key in DISTRACTORS[decision["decision"]] if key in index]
        if not distractors:
            raise ValueError(f"No unrelated clause available for {claim_id}.")
        # Use the claim's own available unrelated clauses. Evidence never crosses a claim boundary.
        distractor_ids = random.sample(distractors, random.randint(1, min(2, len(distractors))))
        variants = {"original": original, "unrelated_clause": _bundle(distractor_ids, index)}
        if claim_id in partial_ids:
            present = [item for item in REMOVALS if item in decision["citations"]]
            key = random.choice(present or decision["citations"])
            variants["missing_decisive_item"] = [item for item in original if item["citation_id"] != key]
        groups.append([
            {"pair_id": _pair_id(run, claim_id, variant), "claim_id": claim_id,
             "variant": variant, "conclusion": conclusion, "evidence": bundle}
            for variant, bundle in variants.items()
        ])

    splits = split_claims(groups, random)
    pilot = _pilot(splits["train"], random)
    pilot_ids = {pair["pair_id"] for pair in pilot}
    queue = [pair for name in REVIEW_SPLITS for pair in splits[name] if pair["pair_id"] not in pilot_ids]
    random.shuffle(queue)
    manifest = {
        "run": run, "seed": seed, "sampling_unit": "claim", "pairs": target,
        "excluded_no_citations": len(records) - len(eligible),
        "pilot_pair_ids": [pair["pair_id"] for pair in pilot],
        "splits": {name: [pair["pair_id"] for pair in splits[name]] for name in REVIEW_SPLITS},
    }
    return pilot + queue, manifest


def split_claims(groups: list[list[dict]], random: Random) -> dict[str, list[dict]]:
    count = sum(map(len, groups))
    first, second = (round(count * ratio) for ratio in RATIOS[:2])
    targets = (first, second, count - first - second)
    pairs = [group for group in groups if len(group) == 2]
    triples = [group for group in groups if len(group) == 3]
    random.shuffle(pairs)
    random.shuffle(triples)
    total = len(triples)
    allocations = []
    for a in range(total + 1):
        for b in range(total - a + 1):
            candidate = (a, b, total - a - b)
            remaining = [target - 3 * amount for target, amount in zip(targets, candidate, strict=True)]
            if all(value >= 0 and value % 2 == 0 for value in remaining):
                allocations.append(candidate)
    if not allocations:
        raise ValueError("Cannot achieve the split sizes without separating claim variants.")
    selected = min(allocations, key=lambda allocation: sum(
        (amount - total * ratio) ** 2 for amount, ratio in zip(allocation, RATIOS, strict=True)))
    assigned = {}
    pair_slots = {}
    for name, target, triple_count in zip(REVIEW_SPLITS, targets, selected, strict=True):
        pair_slots[name] = (target - 3 * triple_count) // 2
        assigned[name] = triples[:triple_count]
        del triples[:triple_count]
    counts = {name: Counter(_outcome(group[0]) for group in assigned[name]) for name in REVIEW_SPLITS}
    frequency = Counter(_outcome(group[0]) for group in pairs)
    ratios = dict(zip(REVIEW_SPLITS, RATIOS, strict=True))
    for group in sorted(pairs, key=lambda group: frequency[_outcome(group[0])]):
        outcome = _outcome(group[0])
        name = min((split for split in REVIEW_SPLITS if pair_slots[split]),
                   key=lambda split: counts[split][outcome] / ratios[split])
        assigned[name].append(group)
        counts[name][outcome] += 1
        pair_slots[name] -= 1
    return {name: [pair for group in assigned[name] for pair in group] for name in REVIEW_SPLITS}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("traces", type=Path)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    raw = args.traces.read_bytes()
    records = [json.loads(line) for line in raw.splitlines() if line.strip()]
    queue, manifest = prepare(records)
    manifest["trace_sha256"] = hashlib.sha256(raw).hexdigest()
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "pairs.jsonl").write_text(
        "".join(json.dumps(pair, ensure_ascii=False) + "\n" for pair in queue), encoding="utf-8",
    )
    (args.out / "splits.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Prepared {len(queue)} unlabelled pairs from {manifest['run']}.")


if __name__ == "__main__":
    main()
