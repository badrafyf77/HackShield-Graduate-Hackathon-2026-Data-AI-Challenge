"""Draw the report figures and tables from the saved results. No model call, no pipeline run.

    python -m evals.figures

Writes results/figures/: the figures in English (for the app), in French under fr/ (for the README and the report),
and tables.md.
"""

import csv
import json
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
OUT = RESULTS / "figures"
SPLITS = {"test": "Drawings", "photo-test": "Real photos"}
ROUTES = {"automatic": "automatic", "human_review": "human review", "fraud_review": "fraud review"}
MODES = {
    "arbiter-concludes-against-rules": "Arbiter contradicts the rules",
    "estimate-quote-not-verbatim": "Estimate rejected by mistake",
    "exclusion-without-second-key": "Refused without a second check",
    "arbiter-on-rejected-claim": "Arbiter ran on an invalid claim",
    "type-parts-missed": "Wrong type of damage missed",
    "vision-wrong-part": "Wrong part seen in the picture",
    "arbiter-citations-invalid": "Arbiter citation rejected",
    "vision-wrong-severity": "Wrong severity seen",
}
VARIANTS = {
    "baseline": "Full system", "no_gbm_prior": "Without the fraud model", "rules_only": "Without the LLM arbiter",
    "no_image_agent": "Without picture analysis", "no_consistency_auditor": "Without contradiction checks",
}
FRENCH = {
    "Arbiter contradicts the rules": "L'arbitre contredit les règles",
    "Estimate rejected by mistake": "Devis rejeté par erreur",
    "Refused without a second check": "Refus sans seconde vérification",
    "Arbiter ran on an invalid claim": "Arbitre lancé sur un dossier invalide",
    "Wrong type of damage missed": "Dégâts incohérents non signalés",
    "Wrong part seen in the picture": "Mauvaise pièce vue sur l'image",
    "Arbiter citation rejected": "Citation de l'arbitre rejetée",
    "Wrong severity seen": "Mauvaise gravité vue",
    "Full system": "Système complet", "Without the fraud model": "Sans le modèle de fraude",
    "Without the LLM arbiter": "Sans l'arbitre LLM", "Without picture analysis": "Sans l'analyse d'images",
    "Without contradiction checks": "Sans le contrôle des contradictions",
    "Before": "Avant", "After": "Après",
    "Development claims affected, out of 212": "Dossiers de développement touchés, sur 212",
    "Share of 220 development claims, before the fixes (%). Black line: 95 % interval":
        "% de 220 dossiers de développement, avant correction. Trait noir : intervalle à 95 %",
    "Wrong automatic decisions, out of 135 test claims": "Décisions automatiques fausses, sur 135 dossiers de test",
    "automatic": "automatique", "human review": "revue humaine", "fraud review": "revue fraude",
    "Drawings": "Dessins", "Real photos": "Vraies photos",
    "Where it went": "Orientation choisie", "Where it should go": "Orientation attendue",
    "correct decisions": "décisions correctes", "supported by the citations": "décisions justifiées par les citations",
    "% of claims, with 95 % interval": "% des dossiers, avec l'intervalle à 95 %",
}
LANGUAGE = "en"
BLUE, GRAY, INK, MUTED = "#2a78d6", "#b9b7b0", "#0b0b0b", "#52514e"
plt.rcParams.update({"font.family": "sans-serif", "font.size": 11, "axes.edgecolor": GRAY, "axes.labelcolor": MUTED,
                     "text.color": INK, "xtick.color": MUTED, "ytick.color": INK, "axes.spines.top": False,
                     "axes.spines.right": False, "savefig.dpi": 180, "savefig.bbox": "tight"})


def t(text: str) -> str:
    return FRENCH[text] if LANGUAGE == "fr" else text


def read_json(path: str):
    return json.loads((RESULTS / path).read_text(encoding="utf-8"))


def read_csv(path: str) -> list[dict]:
    with (RESULTS / path).open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def wilson(hits: int, total: int) -> tuple[float, float]:
    z, rate = 1.96, hits / total
    centre, spread = rate + z * z / (2 * total), z * (rate * (1 - rate) / total + z * z / (4 * total**2)) ** 0.5
    return (centre - spread) / (1 + z * z / total), (centre + spread) / (1 + z * z / total)


def spec_fixes() -> dict[str, tuple[int, int]]:
    rows = [row for row in read_csv("dev/spec_modes.csv") if not row["run"].startswith("official")]
    modes = [key for key in rows[0] if key in MODES]
    return {mode: tuple(sum(int(row[mode]) for row in rows if row["run"].endswith(side))
                        for side in ("before", "after")) for mode in modes}


def routes(split: str) -> Counter:
    return Counter((json.loads(row["expected"])["route"], row["final_route"])
                   for row in read_csv(f"{split}/per_claim.csv"))


def wrong_automatic() -> dict[str, int]:
    counts = Counter()
    for row in read_csv("test/ablation-pairs.csv"):
        for name, side in ((row["variant"], "variant"), ("baseline", "baseline")):
            right = (row[f"{side}_decision"], row[f"{side}_route"]) == (row["expected_decision"], row["expected_route"])
            if name != "baseline" or row["variant"] == "rules_only":  # the baseline repeats on every variant's rows
                counts[name] += row[f"{side}_route"] == "automatic" and not right
    return counts


def draw_spec_fixes() -> None:
    data = sorted(spec_fixes().items(), key=lambda item: item[1][0])
    fig, ax = plt.subplots(figsize=(8, 3.6))
    for y, (mode, (before, after)) in enumerate(data):
        ax.barh(y + 0.19, before, 0.34, color=GRAY, label=t("Before") if not y else None)
        ax.barh(y - 0.19, after, 0.34, color=BLUE, label=t("After") if not y else None)
        ax.text(before + 1.2, y + 0.19, before, va="center", fontsize=10)
        ax.text(after + 1.2, y - 0.19, after, va="center", fontsize=10)
    ax.set_yticks(range(len(data)), [t(MODES[mode]) for mode, _ in data])
    ax.set_xlabel(t("Development claims affected, out of 212"))
    ax.tick_params(length=0)
    ax.legend(frameon=False, loc="lower right")
    save(fig, "spec_fixes")


def draw_taxonomy() -> None:
    rows = [(t(MODES[key]), hits) for key, hits in taxonomy()][::-1]
    fig, ax = plt.subplots(figsize=(8, 3.8))
    for y, (_, hits) in enumerate(rows):
        low, high = wilson(hits, 220)
        ax.barh(y, 100 * hits / 220, 0.6, color=BLUE)
        ax.plot([100 * low, 100 * high], [y, y], color=INK, lw=1.2)
        ax.text(100 * high + 1.2, y, f"{hits / 220:.0%}", va="center", fontsize=10)
    ax.set_yticks(range(len(rows)), [name for name, _ in rows])
    ax.set_xlabel(t("Share of 220 development claims, before the fixes (%). Black line: 95 % interval"))
    ax.tick_params(length=0)
    save(fig, "taxonomy")


def taxonomy() -> list[tuple[str, int]]:
    """The counts of results/dev/failure_modes.md, its first table."""
    found = []
    for line in (RESULTS / "dev/failure_modes.md").read_text(encoding="utf-8").splitlines():
        cells = [cell.strip() for cell in line.strip("|").split("|")]
        if len(cells) == 3 and cells[0] in MODES:
            found.append((cells[0], int(cells[1])))
    return found


def draw_ablation(counts: dict[str, int]) -> None:
    data = [(t(VARIANTS[key]), counts.get(key, 0)) for key in VARIANTS][::-1]
    fig, ax = plt.subplots(figsize=(8, 2.8))
    ax.barh([name for name, _ in data], [value for _, value in data], 0.6, color=BLUE)
    for y, (_, value) in enumerate(data):
        ax.text(value + 0.3, y, value, va="center", fontsize=10)
    ax.set_xlabel(t("Wrong automatic decisions, out of 135 test claims"))
    ax.tick_params(length=0)
    ax.set_xlim(0, 28)
    save(fig, "ablation")


def draw_routes() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.6), constrained_layout=True)
    names = list(ROUTES)
    for ax, (split, title) in zip(axes, SPLITS.items()):
        counts = routes(split)
        grid = [[counts[label, went] for went in names] for label in names]
        ax.imshow(grid, cmap="Blues", vmin=0, vmax=70)
        for y, row in enumerate(grid):
            for x, value in enumerate(row):
                ax.text(x, y, value, ha="center", va="center", fontsize=13, color="white" if value > 40 else INK)
        ax.set_xticks(range(3), [t(ROUTES[name]).replace(" ", "\n") for name in names])
        ax.set_yticks(range(3), [t(ROUTES[name]).replace(" ", "\n") for name in names])
        ax.set_title(t(title), fontsize=12, loc="left")
        ax.set_xlabel(t("Where it went"))
        ax.tick_params(length=0)
        ax.spines[:].set_visible(False)
    axes[0].set_ylabel(t("Where it should go"))
    save(fig, "routes")


def draw_accuracy() -> None:
    fig, ax = plt.subplots(figsize=(8, 2.4))
    rows = []
    for split, title in SPLITS.items():
        metrics = read_json(f"{split}/metrics.json")["stages"]["end_to_end"]["decision_and_route"]
        rows.append((f"{t(title)}: {t('correct decisions')}", metrics["value"], metrics["ci95"]))
        judge = read_json(f"{split}/judge.json")
        rows.append((f"{t(title)}: {t('supported by the citations')}", judge["corrected_support_rate"], judge["ci95"]))
    rows = sorted(rows, key=lambda row: row[1])
    for y, (_, value, (low, high)) in enumerate(rows):
        ax.plot([100 * low, 100 * high], [y, y], color=BLUE, lw=2)
        ax.plot(100 * value, y, "o", ms=8, color=BLUE)
        ax.text(100 * value, y + 0.22, f"{value:.0%}", ha="center", fontsize=10)
    ax.set_yticks(range(len(rows)), [name for name, _, _ in rows])
    ax.set_xlim(40, 102)
    ax.set_ylim(-0.5, len(rows) - 0.2)
    ax.set_xlabel(t("% of claims, with 95 % interval"))
    ax.grid(axis="x", color="#eceae4")
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    save(fig, "accuracy")


def save(fig, name: str) -> None:
    fig.savefig((OUT / "fr" if LANGUAGE == "fr" else OUT) / f"{name}.png", facecolor="white")
    plt.close(fig)


def table(headers: list[str], rows: list[list]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    return "\n".join(lines + ["| " + " | ".join(str(cell) for cell in row) + " |" for row in rows])


def percent(value: float | None) -> str:
    return "—" if value is None else f"{100 * value:.1f} %"


def interval(metric: dict) -> str:
    low, high = metric["ci95"]
    if metric["value"] in (0, 1):  # every bootstrap resample is identical there, so its interval has no width
        low, high = wilson(metric["numerator"], metric["denominator"])
        low, high = max(low, 0), min(high, 1)
    return f"{metric['numerator']}/{metric['denominator']} = {percent(metric['value'])} [{100 * low:.1f}, {100 * high:.1f}]"


def write_tables(counts: dict[str, int]) -> None:
    metrics = {split: read_json(f"{split}/metrics.json") for split in SPLITS}
    parts = ["# Report tables", "Generated by `python -m evals.figures`. Do not edit by hand."]

    def add(title: str, headers: list[str], rows: list[list], note: str = "") -> None:
        parts.append("\n\n".join(piece for piece in (f"## {title}", note, table(headers, rows)) if piece))

    add("Failure modes before the fixes (220 development claims)", ["Failure", "Claims", "Share", "95 % interval"],
        [[MODES[mode], hits, f"{hits / 220:.0%}", "{:.0%} to {:.0%}".format(*wilson(hits, 220))]
         for mode, hits in taxonomy()])
    add("Fixes, before and after (212 development claims)", ["Failure", "Before", "After"],
        [[MODES[mode], *pair] for mode, pair in spec_fixes().items()])

    stages: dict[str, dict[str, str]] = {}
    for split in SPLITS:
        for stage, values in metrics[split]["stages"].items():
            for name, value in values.items():
                if isinstance(value, dict) and "ci95" in value and value["denominator"]:
                    stages.setdefault(f"{stage}: {name}", {})[split] = interval(value)
    add("Each step, on the two test sets", ["Measure", *SPLITS.values()],
        [[name, *(row.get(split, "—") for split in SPLITS)] for name, row in stages.items()],
        "Brackets: 95 % interval (bootstrap over claims, or Wilson when the result is 0 % or 100 %).")
    by_route = {split: metrics[split]["stages"]["router"]["by_route"] for split in SPLITS}
    add("Routing", ["Route", "Measure", *SPLITS.values()],
        [[ROUTES[route], kind, *(interval(by_route[split][route][kind]) for split in SPLITS)]
         for route in ROUTES for kind in ("precision", "recall")])
    judges = {split: read_json(f"{split}/judge.json") for split in SPLITS}
    add("Do the citations support the decision?",
        ["Test set", "Judge's raw pass rate", "Corrected rate", "95 % interval"],
        [[title, percent(judges[split]["raw_pass_rate"]), percent(judges[split]["corrected_support_rate"]),
          " to ".join(percent(value) for value in judges[split]["ci95"])] for split, title in SPLITS.items()],
        "The judge was checked on labelled pairs it had not seen: it accepts "
        f"{judges['test']['sensitivity']:.1%} of 14 good citations and rejects {judges['test']['specificity']:.1%} of 40 bad ones.")
    add("Removing one part at a time (135 test claims)", ["Version", "Wrong automatic decisions"],
        [[VARIANTS[key], counts.get(key, 0)] for key in VARIANTS])

    wrong = []
    for split, title in SPLITS.items():
        for row in read_csv(f"{split}/per_claim.csv"):
            if row["decision_and_route"] != "True":
                expected, predicted = json.loads(row["expected"]), json.loads(row["predicted"])
                wrong.append([title, row["claim_id"], row["scenario_id"],
                              f"{expected['decision']}, {ROUTES[expected['route']]}",
                              f"{predicted['decision']}, {ROUTES[predicted['route']]}"])
    add("Every wrong result", ["Test set", "Claim", "Scenario", "Expected", "Got"], wrong)

    honest = []
    for split, title in SPLITS.items():
        rows = [row for row in read_csv(f"{split}/per_claim.csv") if row["scenario_id"] == "S12"]
        honest.append([title, len(rows), sum(row["final_route"] == "fraud_review" for row in rows)])
    add("Honest claims with a small difference (S12): wrongly suspected?",
        ["Test set", "Claims", "Sent to fraud review"], honest)

    timing = []
    for split, title in SPLITS.items():
        rows = read_csv(f"{split}/operations.csv")
        times = sorted(float(row["latency_ms"]) / 1000 for row in rows)
        tokens = sorted(float(row["tokens"] or 0) for row in rows)
        timing.append([title, f"{sum(times) / len(times):.1f} s", f"{percentile(times, 0.95):.1f} s",
                       f"{sum(tokens) / len(tokens):,.0f}", "unavailable"])
    add("Time and cost per claim", ["Test set", "Mean time", "p95 time", "Mean tokens", "Cost"], timing,
        "The model runs on our own endpoint, which reports no price.")

    yolo = read_json("yolo/test_metrics.json")
    add("YOLO, photos never trained on", ["Damage", "Mask mAP50"],
        [[name.replace("_", " "), f"{value:.3f}"] for name, value in yolo["per_class_mask_mAP50"].items()]
        + [["**all**", f"**{yolo['mask']['mAP50']:.3f}**"]])
    add("Fraud models compared (cross-validation)", ["Features", "Model", "PR-AUC", "ROC-AUC"],
        [[row["features"], row["model"], f"{float(row['cv_pr_auc']):.3f}", f"{float(row['cv_roc_auc']):.3f}"]
         for row in read_csv("fraud/model_selection_cv.csv")],
        "PR-AUC of a random score: 0.060. `bridge` uses only fields our claims have.")
    (OUT / "tables.md").write_text("\n\n".join(parts) + "\n", encoding="utf-8")


def percentile(values: list[float], share: float) -> float:
    position = share * (len(values) - 1)
    low = int(position)
    high = min(low + 1, len(values) - 1)
    return values[low] + (values[high] - values[low]) * (position - low)


def main() -> None:
    global LANGUAGE
    (OUT / "fr").mkdir(parents=True, exist_ok=True)
    counts = wrong_automatic()
    for LANGUAGE in ("fr", "en"):
        draw_spec_fixes()
        draw_taxonomy()
        draw_ablation(counts)
        draw_routes()
        draw_accuracy()
    write_tables(counts)
    print(f"Wrote {OUT}")


if __name__ == "__main__":
    main()
