"""Fit the calibration of damage-mask area on VehiDE development photos."""

import argparse
from collections import Counter, defaultdict
import json
from math import expm1, log1p
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image, ImageOps

from training.import_public_vision import digest, image_hashes, reserved_photos, similar
from training.prepare_severity_masks import CUTS, annotation_area, severity
from training.severity_masks import metrics, predictions
from training.vehide_to_yolo import region_polygon, regions_of

SCALE = 100
ROOT = Path(__file__).resolve().parents[1]


def calibrate_prediction(existing, retrained, calibration):
    if existing <= 0 and retrained <= 0:
        return {"severity": "none", "area": 0.0}
    estimate = calibration["intercept"] + sum(
        weight * log1p(SCALE * area)
        for weight, area in zip(calibration["weights"], [existing, retrained], strict=True)
    )
    area = min(1.0, max(0.0, expm1(estimate) / SCALE))
    return {"area": area, "severity": severity(area)}


def frame_bounds(image):
    grey = np.asarray(image.convert("L"))
    visible = grey > 16
    ys = np.flatnonzero(visible.mean(axis=1) > 0.02)
    xs = np.flatnonzero(visible.mean(axis=0) > 0.02)
    if not len(ys) or not len(xs):
        raise ValueError("Empty visible frame.")
    return int(xs[0]), int(ys[0]), int(xs[-1]+1), int(ys[-1]+1)


def development_rows(source, temporary):
    calibration_path = ROOT / "results/calibration/severity_thresholds.json"
    allowed = json.loads(calibration_path.read_text())["largest_mask_area_by_image"]
    reserve = ROOT / "evals/splits/real-photo-intake/photos.json"
    protected, near = reserved_photos(reserve)
    chosen, rows = [], []
    for path in sorted(source.glob("*.jpg")):
        if path.name not in allowed:
            continue
        hashes = image_hashes(path)
        if (digest(path) in protected
                or any(similar(hashes, excluded, 5) for excluded in near)
                or any(similar(hashes, prev, 4) for prev in chosen)):
            continue
        raw = json.loads(path.with_name(path.name + ".json").read_text())
        if raw["name"] != path.name:
            raise ValueError(f"Annotation belongs to a different photo ({path.name}).")
        with Image.open(path) as photo:
            image = ImageOps.exif_transpose(photo).convert("RGB")
        left, top, right, bottom = frame_bounds(image)
        width, height = right-left, bottom-top
        areas = []
        for region in regions_of(raw):
            if polygon := region_polygon(region):
                xs, ys, _ = polygon
                points = [(x-left, y-top) for x, y in zip(xs, ys, strict=True)]
                areas.append(annotation_area({"exterior": points}, width, height)[1])
        if not areas or max(areas) <= 0:
            continue
        dest = temporary / path.name
        image.crop((left, top + round(height*0.1), right, bottom)).save(dest)
        chosen.append(hashes)
        area = max(areas)
        rows.append({"path": dest, "area": area, "severity": severity(area), "source_sha256": digest(path)})
    return rows


def fit(source, mask_weights, out):
    from scipy.optimize import nnls
    from ultralytics import YOLO

    existing_weights = ROOT / "models/yolo/best.pt"
    with TemporaryDirectory(prefix="vericlaim-severity-calibration-") as folder:
        rows = development_rows(source, Path(folder))
        if len(rows) < 50:
            raise ValueError(f"Only {len(rows)} eligible development photos.")
        paths = [row["path"] for row in rows]
        for key, path in (("existing", existing_weights), ("retrained", mask_weights)):
            result = predictions(YOLO(str(path)), paths, CUTS, device="cpu", batch=4)
            for row, guess in zip(rows, result, strict=True):
                row[key] = guess

    groups = defaultdict(list)
    for row in rows:
        groups[row["severity"]].append(row)
    rng = Random(42)
    train, validation = [], []
    for group in groups.values():
        rng.shuffle(group)
        count = max(1, round(len(group) / 4))
        train.extend(group[count:])
        validation.extend(group[:count])

    data = [row for row in train if row["existing"]["area"] > 0 or row["retrained"]["area"] > 0]
    features = np.array([[log1p(SCALE*row[key]["area"]) for key in ("existing", "retrained")] for row in data])
    labels = np.array([log1p(SCALE*row["area"]) for row in data])
    feature_mean, label_mean = features.mean(axis=0), labels.mean()
    ridge = np.sqrt(3.0) * np.eye(features.shape[1])
    weights, _ = nnls(np.vstack([features - feature_mean, ridge]),
                      np.concatenate([labels - label_mean, np.zeros(len(ridge))]))
    calibration = dict(weights=weights.tolist(), intercept=float(label_mean - feature_mean @ weights),
                       dataset="VehiDE official Train polygons on the pre-existing development calibration sample",
                       candidate_sha256=digest(mask_weights), starting_model_sha256=digest(existing_weights),
                       fit_photos=len(train), fitted_nonempty=len(data), validation_photos=len(validation),
                       fit_class_counts=dict(Counter(row["severity"] for row in train)),
                       validation_class_counts=dict(Counter(row["severity"] for row in validation)))
    calibrated = [calibrate_prediction(row["existing"]["area"], row["retrained"]["area"], calibration)
                  for row in validation]
    calibration["validation"] = {
        "calibrated": metrics(validation, calibrated),
        **{key: metrics(validation, [row[key] for row in validation]) for key in ("existing", "retrained")},
    }
    out.write_text(json.dumps(calibration, indent=2) + "\n")
    print(json.dumps(calibration, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("weights", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    fit(args.source, args.weights, args.out)


if __name__ == "__main__":
    main()
