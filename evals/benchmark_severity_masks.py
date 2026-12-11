"""Score polygon-based severity checkpoints on existing frozen photos."""

import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path

from PIL import Image

from training.calibrate_severity_area import calibrate_prediction
from training.prepare_severity_masks import CUTS, annotation_area, severity
from training.severity_masks import metrics, predictions, sha

ROOT = Path(__file__).resolve().parents[1]


def read_json(path):
    return json.loads(path.read_text())


def legacy_rows():
    root = ROOT / "evals/splits/photo-test"
    frozen = dict(line.split("  ", 1)[::-1] for line in root.with_suffix(".sha256").read_text().splitlines())
    with (ROOT / "results/photo-test/vision_photos.csv").open(newline="") as stream:
        rows = [row for row in csv.DictReader(stream) if row["assessed"] == "True"]
    for path in ("claims.json", "labels.json"):
        if sha(root / path) != frozen[path]:
            raise ValueError(f"Frozen benchmark metadata changed ({path}).")
    expected = {photo["source_id"]: photo["severity"] for label in read_json(root / "labels.json")
                for photo in label["image_observations"] if photo.get("source") == "vehide_test_photo"}
    for row in rows:
        path = Path("files") / row["claim_id"] / row["image"]
        if sha(root / path) != frozen[str(path)]:
            raise ValueError(f"Frozen benchmark photo changed ({path}).")
        if expected[row["source_id"]] != row["severity"]:
            raise ValueError(f"Historical prediction export disagrees with frozen labels ({path}).")
        row["path"] = root / path
    return rows


def polygon_rows(root, source):
    manifest = root / "photos.json"
    records = []
    for data in read_json(manifest):
        path = root / data["file"]
        if sha(path) != data["sha256"]:
            raise ValueError(f"Reserved photo digest changed ({data['photo_id']}).")
        record = {"photo_id": data["photo_id"], "photo_sha256": data["sha256"], "path": path}
        name = Path(data.get("source_path", "")).name
        annotation = source / (name + ".json")
        if not annotation.is_file():
            records.append(dict(record, excluded="No matched publisher damage polygons."))
            continue
        original = source / name
        if sha(original) != data.get("download_sha256"):
            records.append(dict(record, excluded="Publisher image bytes do not match the reserved source."))
            continue
        polygons = read_json(annotation)
        width, height = polygons["size"]["width"], polygons["size"]["height"]
        with Image.open(original) as image:
            if (width, height) != image.size or image.getexif().get(274, 1) != 1:
                records.append(dict(record, excluded="Image and polygon coordinates do not match."))
                continue
        area = max((annotation_area(obj["points"], width, height)[1] for obj in polygons["objects"]
                    if obj["geometryType"] == "polygon" and obj["classTitle"].casefold() != "license-plate"),
                   default=0.0)
        if area == 0:
            records.append(dict(record, excluded="Publisher file had no usable damage polygon."))
            continue
        records.append(dict(record, annotated_area=area, severity=severity(area), polygon_sha256=sha(annotation)))
    return records


def compare(rows, outputs):
    scores = metrics(rows, outputs)
    groups = defaultdict(list)
    for row, guess in zip(rows, outputs, strict=True):
        groups[row.get("source_id", row.get("photo_id"))].append(row["severity"] == guess["severity"])
    scores["distinct_source_photos"] = len(groups)
    scores["source_weighted_accuracy"] = sum(sum(values) / len(values) for values in groups.values()) / len(groups)
    return scores


def run(candidate, out, annotation_source, severity_classifier, calibration_path=None):
    from ultralytics import YOLO
    from training.vision_train import _predict

    reserve = ROOT / "evals/splits/real-photo-intake"
    records = polygon_rows(reserve, annotation_source)
    labels = [row for row in records if "severity" in row]
    original = legacy_rows()
    holdout_report = {
        "reference": "Publisher damage polygons matched by exact source image SHA-256.",
        "source_photo_manifest_sha256": sha(reserve / "photos.json"),
        "label_count": len(labels),
        "excluded": dict(Counter(row["excluded"] for row in records if "excluded" in row)),
        "rows": [{k: v for k, v in row.items() if k != "path"} for row in records],
    }
    candidate_model = YOLO(str(candidate))
    old_weights = ROOT / "models/yolo/best.pt"
    old_yolo = YOLO(str(old_weights))
    old_classifier = YOLO(str(severity_classifier))
    report = {"candidate_weights_sha256": sha(candidate), "cuts": CUTS}
    calibration = read_json(calibration_path) if calibration_path else None
    if calibration and (calibration["candidate_sha256"] != sha(candidate)
                        or calibration["starting_model_sha256"] != sha(old_weights)):
        raise ValueError("Calibration was fitted with different mask checkpoints.")
    if calibration:
        report["calibration_sha256"] = sha(calibration_path)
    scored_rows = {}
    for name, rows in (("original", original), ("fresh_polygon_subset", labels)):
        if not rows:
            continue
        paths = [row["path"] for row in rows]
        guesses = {
            "retrained_area": list(predictions(candidate_model, paths, CUTS, device="cpu", batch=4)),
            "previous_classifier": [{"severity": row.names[row.probs.top1]} for row in
                                    _predict(old_classifier, [str(path) for path in paths],
                                             batch=8, imgsz=384, device="cpu")],
            "always_moderate": [{"severity": "moderate"} for _ in rows],
        }
        if name == "original":
            guesses["previous_yolo"] = [{"severity": row["yolo_severity"]} for row in rows]
            guesses["original_vision_llm"] = [{"severity": row["llm_severity"]} for row in rows]
        else:
            guesses["previous_yolo"] = list(predictions(old_yolo, paths, (0.05, 0.27), device="cpu", batch=4))
        if calibration:
            previous_masks = (list(predictions(old_yolo, paths, (0.05, 0.27), device="cpu", batch=4))
                              if name == "original" else guesses["previous_yolo"])
            guesses["calibrated_area"] = [
                calibrate_prediction(old["area"], new["area"], calibration)
                for old, new in zip(previous_masks, guesses["retrained_area"], strict=True)
            ]
        report[name] = {name: compare(rows, prediction) for name, prediction in guesses.items()}
        if name == "original":
            report[name]["paired_candidate_vs_previous_yolo"] = {
                "wins": sum(new["severity"] == row["severity"] != row["yolo_severity"]
                            for row, new in zip(rows, guesses["retrained_area"], strict=True)),
                "losses": sum(new["severity"] != row["severity"] == row["yolo_severity"]
                              for row, new in zip(rows, guesses["retrained_area"], strict=True)),
            }
        scored_rows[name] = [
            {"photo": row.get("claim_id", row.get("photo_id")), "reference": row["severity"],
             "predictions": {model: prediction[i] for model, prediction in guesses.items()}}
            for i, row in enumerate(rows)
        ]
    out.mkdir(parents=True, exist_ok=True)
    for filename, content in (("benchmark.json", report), ("predictions.json", scored_rows),
                              ("fresh-polygon-labels.json", holdout_report)):
        (out / filename).write_text(json.dumps(content, indent=2) + "\n")
    print(json.dumps(report, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--previous-classifier", type=Path, required=True)
    parser.add_argument("--calibration", type=Path)
    args = parser.parse_args()
    run(args.weights, args.out, args.annotations, args.previous_classifier, args.calibration)


if __name__ == "__main__":
    main()
