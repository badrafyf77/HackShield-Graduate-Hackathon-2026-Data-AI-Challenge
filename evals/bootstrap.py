"""Deterministic percentile intervals from claim-level bootstrap samples."""

from math import floor, sqrt
from random import Random

RESAMPLES = 1_000
SEED = 6_105


def percentile(sorted_values: list[float], fraction: float) -> float:
    position = (len(sorted_values) - 1) * fraction
    lower = floor(position)
    upper = min(lower + 1, len(sorted_values) - 1)
    return sorted_values[lower] + (sorted_values[upper] - sorted_values[lower]) * (position - lower)


def _rates(metrics: dict, path: tuple[str, ...] = ()):
    for name, entry in metrics.items():
        if not isinstance(entry, dict):
            continue
        next_path = (*path, name)
        if {"numerator", "denominator", "value"} <= entry.keys():
            yield next_path, entry
        else:
            yield from _rates(entry, next_path)


def add_intervals(observed: dict, cases: list, measure, *, resamples: int = RESAMPLES, seed: int = SEED) -> None:
    targets = dict(_rates(observed))
    sampled = {path: [] for path, entry in targets.items() if entry["value"] is not None}
    if sampled:
        random = Random(seed)
        for _ in range(resamples):
            draw = random.choices(cases, k=len(cases))
            for path, entry in _rates(measure(draw)):
                if path in sampled and entry["value"] is not None:
                    sampled[path].append(entry["value"])
    for path, entry in targets.items():
        values = sorted(sampled.get(path, []))
        entry["ci95"] = [percentile(values, 0.025), percentile(values, 0.975)] if values else None
        entry["valid_resamples"] = len(values)


def wilson_lower(successes: int, total: int) -> float | None:
    if not total:
        return None
    z = 1.959963984540054
    point = successes / total
    adjusted = point + z * z / (2 * total)
    radius = z * sqrt((point * (1 - point) + z * z / (4 * total)) / total)
    return max(0, (adjusted - radius) / (1 + z * z / total))
