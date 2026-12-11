"""Photo-level vision metrics (PLAN_V2 3b.7): per real photo, zone and severity against the bank labels.

    python evals/vision_metrics.py RUN_DIR SPLIT_DIR [--out DIR]

Only images whose label has `source: vehide_test_photo` are scored (drawings are not photos). Each one is joined to
its `ev-image-N-damage` evidence through the attachment path. Two models are scored separately:

- vision LLM: zone (the labelled zone is among its `parts`; "exact" when it is the only part) and severity
  (`vision_severity`, or `severity` when no detector ran);
- YOLO: severity from the largest mask (`detector_severity`). YOLO predicts damage classes, not panels, so it has
  no zone score.

Writes `vision_photos.csv` (one row per scored image) and `vision_metrics.md` (accuracies + confusion matrices).
"""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

SEVERITIES = ("minor", "moderate", "major", "none")


def _json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def image_observations(claim: dict, label: dict, evidences: list[dict]):
    """Join generated image labels to evidence by attachment path, including missing evidence."""
    images = [path for path in claim["attachments"] if not Path(path).name.startswith("estimate")]
    by_ref = {item.get("source_ref"): item.get("attributes", {})
              for item in evidences if item.get("source_type") == "image"}
    for path, truth in zip(images, label["image_observations"], strict=True):
        yield path, truth, by_ref.get(path, {})


def llm_severity(attributes: dict) -> str | None:
    if attributes.get("analysis") == "vision":
        return attributes.get("vision_severity") or (
            attributes.get("severity") if "detector_severity" not in attributes else None)
    return None


def rows(run_dir: Path, split_dir: Path) -> list[dict]:
    claims = {claim["claim_id"]: claim for claim in _json(split_dir / "claims.json")}
    result = []
    for label in _json(split_dir / "labels.json"):
        claim = claims[label["claim_id"]]
        store_path = run_dir / label["claim_id"] / "evidence-store.json"
        evidences = _json(store_path)["evidences"] if store_path.is_file() else []
        for path, truth, attributes in image_observations(claim, label, evidences):
            if truth.get("source") != "vehide_test_photo":
                continue
            vision = attributes.get("analysis") == "vision"
            parts = attributes.get("parts") or []
            severity = llm_severity(attributes)
            result.append({
                "claim_id": label["claim_id"], "image": Path(path).name, "source_id": truth["source_id"],
                "zone": truth["part"], "severity": truth["severity"], "assessed": vision,
                "llm_parts": " ".join(parts), "llm_zone_hit": vision and truth["part"] in parts,
                "llm_zone_exact": vision and parts == [truth["part"]],
                "llm_severity": severity or "", "yolo_severity": attributes.get("detector_severity", ""),
            })
    return result


def _accuracy(values: list[bool]) -> str:
    return f"{sum(values)}/{len(values)} = {sum(values) / len(values):.0%}" if values else "n/a"


def _confusion(data: list[dict], column: str) -> str:
    scored = [row for row in data if row[column]]
    counts = Counter((row["severity"], row[column]) for row in scored)
    lines = ["| label \\ predicted | " + " | ".join(SEVERITIES) + " |", "|---|" + "---|" * len(SEVERITIES)]
    for truth in SEVERITIES[:3]:
        lines.append(f"| {truth} | " + " | ".join(str(counts[truth, guess]) for guess in SEVERITIES) + " |")
    return "\n".join(lines)


def report(data: list[dict], run_dir: Path, split_dir: Path) -> str:
    assessed = [row for row in data if row["assessed"]]
    llm = [row for row in data if row["llm_severity"]]
    yolo = [row for row in data if row["yolo_severity"]]
    zones = Counter(row["zone"] for row in assessed)
    misses = Counter((row["zone"], row["llm_parts"] or "(none)") for row in assessed if not row["llm_zone_hit"])
    return "\n".join([
        f"# Photo-level vision metrics: `{split_dir.as_posix()}`",
        "",
        f"Run `{run_dir.name}`. {len(data)} real-photo images ({len({row['source_id'] for row in data})} distinct photos); "
        f"{len(assessed)} assessed by the vision LLM, {len(yolo)} by YOLO.",
        "",
        "| Metric | Vision LLM | YOLO |",
        "|---|---|---|",
        f"| Zone: labelled zone among predicted parts | {_accuracy([row['llm_zone_hit'] for row in assessed])} | n/a (no panels) |",
        f"| Zone: labelled zone is the only part | {_accuracy([row['llm_zone_exact'] for row in assessed])} | n/a |",
        f"| Severity: exact | {_accuracy([row['llm_severity'] == row['severity'] for row in llm])} | "
        f"{_accuracy([row['yolo_severity'] == row['severity'] for row in yolo])} |",
        "",
        "## Severity confusion, vision LLM",
        "",
        _confusion(data, "llm_severity"),
        "",
        "## Severity confusion, YOLO",
        "",
        _confusion(data, "yolo_severity"),
        "",
        "## Zone misses (labelled zone -> predicted parts)",
        "",
        *([f"- {zone} -> {parts}: {count}" for (zone, parts), count in misses.most_common()] or ["- none"]),
        "",
        "Images per labelled zone: " + ", ".join(f"{zone} {count}" for zone, count in sorted(zones.items())),
        "",
    ])


def write_report(data: list[dict], run_dir: Path, split_dir: Path, out: Path) -> str:
    out.mkdir(parents=True, exist_ok=True)
    with (out / "vision_photos.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(data[0]) if data else ["claim_id"])
        writer.writeheader()
        writer.writerows(data)
    text = report(data, run_dir, split_dir)
    (out / "vision_metrics.md").write_text(text, encoding="utf-8")
    return text


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("split_dir", type=Path)
    parser.add_argument("--out", type=Path, help="Defaults to RUN_DIR.")
    args = parser.parse_args()
    data = rows(args.run_dir, args.split_dir)
    print(write_report(data, args.run_dir, args.split_dir, args.out or args.run_dir))


if __name__ == "__main__":
    main()
