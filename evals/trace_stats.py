"""Data analysis over exported traces (PLAN_V2 task 4.7): plots and counts only, never explanations.

    python evals/trace_stats.py results/traces/dev/run-xxxx:evals/splits/dev results/traces/perturb/run-yyyy:evals/splits/perturb ...

Each argument is RUN_DIR:SPLIT_DIR (RUN_DIR holds traces.jsonl from evals/traces.py; SPLIT_DIR holds the claim files,
read only to tell French from English estimates). Writes to results/analysis/:
    traces_all.csv    one row per claim, every run, with the derived columns below
    outliers.csv      claims outside Tukey's fences (Q1 - 1.5 IQR, Q3 + 1.5 IQR) on any measure
    crosstabs.md      failure counts crossed with split, scenario, drawing vs photo, FR vs EN and first-error node
    hist_*.png        one histogram per measure

Derived columns: tokens (prompt + completion over every LLM call), regenerations (extra LM requests inside a call plus
extra arbiter attempts), media (photo if any attachment is a raster image, else drawing), language (fr if the estimate
uses French labels, else en), error_node (node of the first error, empty if none).

Each pattern found here is a candidate only: read 20 of its traces and keep it if a testable criterion holds for 70-80 %.
"""

import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

OUT = Path("results/analysis")
MEASURES = {"latency_ms": "Latency (ms, sum of node durations)", "tokens": "Tokens per claim",
            "cost_eur": "Cost per claim (EUR)", "regenerations": "Regenerations per claim", "llm_calls": "LLM calls per claim"}
FRENCH_MARKERS = ("TTC", "devis", "Pièces", "Montant", "Zones endommagées", "Total HT")
RASTER = (".jpg", ".jpeg", ".png", ".webp")
USD_TO_EUR = 0.92  # fixed rate for the histogram only; cost_usd stays the source of truth
BLUE, INK, GRID = "#257de0", "#3b3b3b", "#e6e6e6"


def _language(split_dir: Path, claim: dict) -> str:
    for attachment in claim.get("attachments", []):
        if "estimate" in attachment:
            path = split_dir / attachment
            text = path.read_text(encoding="utf-8", errors="ignore") if path.suffix == ".txt" and path.is_file() else ""
            return "fr" if any(marker in text for marker in FRENCH_MARKERS) else "en"
    return "unknown"


def _row(record: dict, split: str, split_dir: Path) -> dict:
    trace, claim = record["trace"], record.get("claim") or {}
    calls = [call for event in trace for call in event.get("llm_calls", [])]
    tokens = sum(usage.get("prompt_tokens", 0) + usage.get("completion_tokens", 0)
                 for event in trace for usage in (event.get("usage") or {}).values() if isinstance(usage, dict))
    regenerations = sum(max((call.get("lm_requests") or 1) - 1, 0) for call in calls)
    regenerations += sum(max((event.get("attempts") or 1) - 1, 0) for event in trace)
    cost = record.get("cost_usd")
    return {
        "split": split, "claim_id": record["claim_id"], "scenario_id": record.get("scenario_id", ""),
        "perturbation": record.get("perturbation", ""), "correct": record["correct"],
        "expected": f"{record.get('expected_decision')}/{record.get('expected_route')}",
        "got": f"{record['decision']}/{record['route']}",
        "latency_ms": record["latency_ms"], "tokens": tokens, "llm_calls": record["llm_calls"],
        "cost_eur": "" if cost in ("", None) else round(float(cost) * USD_TO_EUR, 6), "regenerations": regenerations,
        "media": "photo" if any(a.lower().endswith(RASTER) for a in claim.get("attachments", [])) else "drawing",
        "language": _language(split_dir, claim),
        "error_node": record["first_error"].split(":", 1)[0] if record["first_error"] else "",
        "first_error": record["first_error"], "case_dir": record.get("case_dir", ""),
    }


def _fences(values: list[float]) -> tuple[float, float]:
    ordered = sorted(values)

    def quantile(q: float) -> float:
        position = q * (len(ordered) - 1)
        low = int(position)
        return ordered[low] + (ordered[min(low + 1, len(ordered) - 1)] - ordered[low]) * (position - low)

    q1, q3 = quantile(0.25), quantile(0.75)
    return q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)


def _histogram(name: str, label: str, values: list[float], fences: tuple[float, float]) -> None:
    fig, ax = plt.subplots(figsize=(7, 3.6), dpi=150)
    integer = all(float(v).is_integer() for v in values) and max(values) - min(values) <= 30
    bins = [v - 0.5 for v in range(int(min(values)), int(max(values)) + 2)] if integer else 30
    ax.hist(values, bins=bins, color=BLUE, edgecolor="white", linewidth=2)
    upper = fences[1]
    if upper < max(values):
        ax.axvline(upper, color=INK, linewidth=1, linestyle=(0, (3, 3)))
        ax.annotate("IQR upper fence", (upper, ax.get_ylim()[1] * 0.92), xytext=(4, 0), textcoords="offset points",
                    color=INK, fontsize=8)
    ax.set_title(f"{label}  (n = {len(values)})", loc="left", fontsize=10, color=INK)
    ax.set_ylabel("Claims", color=INK, fontsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#bdbdbd")
    ax.tick_params(colors=INK, labelsize=8, length=0)
    fig.tight_layout()
    fig.savefig(OUT / f"hist_{name}.png")
    plt.close(fig)


def _crosstab(rows: list[dict], key: str) -> list[str]:
    groups: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        groups[row[key] or "-"].append(row)
    lines = [f"### failures by {key}", "", f"| {key} | claims | wrong | wrong % | with error |", "|---|---|---|---|---|"]
    for name, items in sorted(groups.items(), key=lambda item: (-sum(not r["correct"] for r in item[1]), item[0])):
        wrong = sum(not r["correct"] for r in items)
        errors = sum(bool(r["first_error"]) for r in items)
        lines.append(f"| {name} | {len(items)} | {wrong} | {100 * wrong / len(items):.0f} | {errors} |")
    return [*lines, ""]


def main(pairs: list[str]) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for pair in pairs:
        run_dir, split_dir = (Path(part) for part in pair.rsplit(":", 1))
        split = run_dir.parent.name
        for line in (run_dir / "traces.jsonl").read_text(encoding="utf-8").splitlines():
            rows.append(_row(json.loads(line), split, split_dir))
    if not rows:
        sys.exit("no traces found")

    outliers = []
    for name, label in MEASURES.items():
        values = [float(r[name]) for r in rows if r[name] not in ("", None)]
        if len(values) < 4:
            print(f"skip {name}: {len(values)} values (unpriced self-hosted model gives no cost)")
            continue
        low, high = _fences(values)
        _histogram(name, label, values, (low, high))
        outliers += [{"measure": name, "value": r[name], "fence_low": round(low, 2), "fence_high": round(high, 2),
                      **{k: r[k] for k in ("split", "claim_id", "scenario_id", "correct", "first_error", "case_dir")}}
                     for r in rows if r[name] not in ("", None) and not low <= float(r[name]) <= high]

    with (OUT / "traces_all.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with (OUT / "outliers.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["measure", "value", "fence_low", "fence_high", "split", "claim_id",
                                                    "scenario_id", "correct", "first_error", "case_dir"])
        writer.writeheader()
        writer.writerows(outliers)

    wrong = sum(not r["correct"] for r in rows)
    errors = Counter(r["first_error"][:100] for r in rows if r["first_error"])
    lines = ["# Trace analysis (counts only: read the traces before naming a cause)", "",
             f"{len(rows)} claims, {wrong} wrong decision/route, {sum(bool(r['first_error']) for r in rows)} with an error, "
             f"{len(outliers)} outlier flags.", ""]
    for key in ("split", "scenario_id", "media", "language", "perturbation", "error_node"):
        lines += _crosstab(rows, key)
    lines += ["### most common first errors", "", "| count | first error |", "|---|---|",
              *[f"| {count} | {text.replace('|', '/')} |" for text, count in errors.most_common(15)], ""]
    lines += ["### wrong decisions: expected -> got", "", "| count | expected | got |", "|---|---|---|",
              *[f"| {count} | {e} | {g} |" for (e, g), count in
                Counter((r["expected"], r["got"]) for r in rows if not r["correct"]).most_common()], ""]
    (OUT / "crosstabs.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"{len(rows)} claims, {wrong} wrong, {len(outliers)} outlier flags -> {OUT}")


if __name__ == "__main__":
    main(sys.argv[1:])
