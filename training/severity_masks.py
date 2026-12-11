"""Train and score an area-based severity model on annotated photos."""

import argparse
from collections import Counter
from hashlib import file_digest
import json
from pathlib import Path

LABELS = ("minor", "moderate", "major")


def predictions(model, paths, cuts, *, device, batch, imgsz=640):
    for start in range(0, len(paths), batch):
        results = model.predict(source=[str(p) for p in paths[start:start + batch]], batch=batch,
                                imgsz=imgsz, device=device, retina_masks=True, verbose=False, stream=True)
        for result in results:
            height, width = result.orig_shape
            largest = (max(mask.count_nonzero().item() for mask in result.masks.data) / (height * width)
                       if result.masks is not None and len(result.masks.data) else 0.0)
            predicted = LABELS[sum(largest >= cut for cut in cuts)] if largest else "none"
            yield {"area": largest, "severity": predicted}


def metrics(expected, outputs):
    confusion = {truth: dict.fromkeys((*LABELS, "none"), 0) for truth in LABELS}
    for row, prediction in zip(expected, outputs, strict=True):
        confusion[row["severity"]][prediction["severity"]] += 1
    recalls = {label: row[label] / sum(row.values()) for label, row in confusion.items() if sum(row.values())}
    return dict(photos=len(expected),
                accuracy=sum(row[label] for label, row in confusion.items()) / len(expected),
                balanced_accuracy=sum(recalls.values()) / len(recalls),
                recall=recalls, confusion=confusion)


def sha(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def train(dataset, output, initial_weights, epochs, batch, device):
    from ultralytics import YOLO

    manifest_path = dataset / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    photos = manifest["photos"]
    for row in photos:
        split, photo_id = row["split"], row["photo_id"]
        image = dataset / "images" / split / f"{photo_id}.jpg"
        label = dataset / "labels" / split / f"{photo_id}.txt"
        if sha(image) != row["image_sha256"] or sha(label) != row["polygon_sha256"]:
            raise ValueError(f"Data changed after preparation ({photo_id}).")
    output.mkdir(parents=True, exist_ok=False)
    config = output / "damage.yaml"
    config.write_text(json.dumps({"path": str(dataset), "train": "images/train", "val": "images/val",
                                  "names": {0: "damage"}}))
    model = YOLO(str(initial_weights))
    model.train(data=str(config), epochs=epochs, imgsz=640, project=str(output), name="fit",
                batch=batch, device=device, workers=6, seed=42, patience=10, mosaic=0.0,
                scale=0.0, translate=0.0, fliplr=0.0, flipud=0.0, plots=False)
    weights = output / "fit/weights/best.pt"
    rows = [row for row in photos if row["split"] == "val"]
    paths = [dataset / "images/val" / f"{row['photo_id']}.jpg" for row in rows]
    cuts = tuple(manifest["cuts"])
    scores = {}
    for name, path in (("retrained", weights), ("existing_yolo", initial_weights)):
        guesses = list(predictions(YOLO(str(path)), paths, cuts, device=device, batch=batch))
        scores[name] = metrics(rows, guesses)
    report = dict(metrics=scores, cuts=cuts, counts=manifest["counts"], weights_sha256=sha(weights),
                  manifest_sha256=sha(manifest_path), transfer_weights_sha256=sha(initial_weights))
    (output / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("weights", type=Path)
    parser.add_argument("--epochs", type=int, default=24)
    parser.add_argument("--batch", type=int, default=24)
    parser.add_argument("--device", default="0")
    args = parser.parse_args()
    train(args.dataset.resolve(), args.output.resolve(), args.weights.resolve(), args.epochs, args.batch, args.device)


if __name__ == "__main__":
    main()
