"""Train or evaluate one vision task from a prepared photo dataset."""

import argparse
from collections import Counter
from hashlib import file_digest
import json
from pathlib import Path
from tempfile import TemporaryDirectory

SEED = 42


def sha256_file(path: Path) -> str:
    with path.open("rb") as file:
        return file_digest(file, "sha256").hexdigest()


def panel_config(dataset: Path, manifest: dict, destination: Path) -> Path:
    config = {
        "path": str(dataset / "panel"),
        "train": "images/train",
        "val": "images/val",
        "names": manifest["panel_classes"],
    }
    if (dataset / "panel/images/test").is_dir():
        config["test"] = "images/test"
    path = destination / "panels.yaml"
    path.write_text(json.dumps(config), encoding="utf-8")  # JSON is valid YAML.
    return path


def validate_dataset(dataset: Path, manifest: dict, task: str, splits: tuple[str, ...]) -> None:
    for split in splits:
        rows = [row for row in manifest["rows"] if row["split"] == split and f"{task}_file" in row]
        if not rows:
            raise ValueError(f"The {task} dataset has zero reviewed {split} photos.")
        for row in rows:
            photo = dataset / row[f"{task}_file"]
            if sha256_file(photo) != row[f"{task}_sha256"]:
                raise ValueError(f"Prepared photo changed ({row['photo_id']}).")
            if task == "panel":
                label = dataset / "panel/labels" / split / f"{photo.stem}.txt"
                if sha256_file(label) != row["panel_labels_sha256"]:
                    raise ValueError(f"Prepared panel label changed ({row['photo_id']}).")
        if task == "severity" and {row["severity"] for row in rows} != set(manifest["severity_classes"]):
            raise ValueError(f"The severity {split} split needs reviewed photos in each severity class.")
        if task == "panel" and not any(row["panels"] for row in rows):
            raise ValueError(f"The panel {split} split needs reviewed damaged-panel boxes.")


def severity_metrics(rows: list[dict], guesses: list[str], classes: list[str], training_majority: str) -> dict:
    counts = Counter((row["severity"], guess) for row, guess in zip(rows, guesses, strict=True))
    support = Counter(row["severity"] for row in rows)
    hits = sum(counts[label, label] for label in classes)
    by_angle = {}
    for row, guess in zip(rows, guesses, strict=True):
        group = by_angle.setdefault(row["angle"], {"correct": 0, "photos": 0})
        group["correct"] += row["severity"] == guess
        group["photos"] += 1
    recall = {label: counts[label, label] / support[label] for label in classes if support[label]}
    return {
        "photos": len(rows),
        "top1_accuracy": hits / len(rows),
        "balanced_accuracy": sum(recall.values()) / len(recall),
        "training_majority_class": training_majority,
        "training_majority_baseline": support[training_majority] / len(rows),
        "always_moderate_baseline": support["moderate"] / len(rows),
        "recall": recall,
        "class_support": {label: support[label] for label in classes},
        "confusion": {label: {predicted: counts[label, predicted] for predicted in classes} for label in classes},
        "by_angle": by_angle,
    }


def _predict(model, paths: list[str], *, batch: int, **options):
    for start in range(0, len(paths), batch):
        yield from model.predict(source=paths[start:start + batch], stream=True, verbose=False, **options)


def evaluate_panel(model, dataset: Path, manifest: dict, config: Path, split: str, device: str, batch: int) -> dict:
    rows = [row for row in manifest["rows"] if row["split"] == split and "panel_file" in row]
    box = model.val(data=str(config), split=split, imgsz=768, batch=batch, device=device,
                    plots=False, workers=8).box
    labels = manifest["panel_classes"]
    support = Counter(panel["part"] for row in rows for panel in row["panels"])
    class_ap = {
        labels[int(index)]: {"ap50": float(ap50), "ap50_95": float(ap)}
        for index, ap50, ap in zip(box.ap_class_index, box.ap50, box.ap, strict=True)
    }
    by_angle = {}
    class_swaps = Counter()
    predictions = _predict(model, [str(dataset / row["panel_file"]) for row in rows],
                           imgsz=768, batch=batch, device=device, conf=0.25)
    for row, prediction in zip(rows, predictions, strict=True):
        truths = {panel["part"] for panel in row["panels"]}
        guesses = {prediction.names[int(category)] for category in prediction.boxes.cls.tolist()}
        group = by_angle.setdefault(row["angle"], {"photos": 0, "exact_panel_set": 0, "any_label_hit": 0})
        group["photos"] += 1
        group["exact_panel_set"] += truths == guesses
        group["any_label_hit"] += bool(truths & guesses)
        if len(truths) == len(guesses) == 1 and truths != guesses:
            class_swaps[next(iter(truths)), next(iter(guesses))] += 1
    return {
        "photos": len(rows),
        "mAP50": float(box.map50),
        "mAP50_95": float(box.map),
        "per_panel": {label: {"boxes": support[label], **class_ap.get(label, {})} for label in labels},
        "by_angle_at_confidence_0.25": by_angle,
        "single_label_swaps": [{"expected": truth, "predicted": guess, "photos": count}
                               for (truth, guess), count in class_swaps.most_common()],
    }


def evaluate_severity(model, dataset: Path, manifest: dict, split: str, device: str, batch: int) -> dict:
    rows = [row for row in manifest["rows"] if row["split"] == split and "severity_file" in row]
    result = _predict(model, [str(dataset / row["severity_file"]) for row in rows],
                      imgsz=manifest.get("image_size", 512), batch=batch, device=device)
    guesses = [prediction.names[prediction.probs.top1] for prediction in result]
    training_labels = Counter(row["severity"] for row in manifest["rows"]
                              if row["split"] == "train" and "severity_file" in row)
    majority = max(manifest["severity_classes"], key=training_labels.__getitem__)
    return severity_metrics(rows, guesses, manifest["severity_classes"], majority)


def run(task: str, dataset: Path, out: Path, *, epochs: int, batch: int, device: str,
        weights: Path | None = None) -> dict:
    from ultralytics import YOLO

    dataset = dataset.resolve()
    manifest_path = dataset / "manifest.json"
    raw = manifest_path.read_bytes()
    manifest = json.loads(raw)
    split = "test" if weights else "val"
    validate_dataset(dataset, manifest, task, ("train", split))
    out = out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    with TemporaryDirectory(prefix="vericlaim-vision-") as folder:
        config = panel_config(dataset, manifest, Path(folder)) if task == "panel" else None
        if not weights:
            start = "yolo11s.pt" if task == "panel" else "yolo11s-cls.pt"
            model = YOLO(start)
            model.train(
                data=str(config or dataset / "severity"), imgsz=manifest.get("image_size", 768 if config else 512),
                epochs=epochs, batch=batch, device=device, project=str(out), name="fit",
                seed=SEED, workers=8, amp=True, patience=12,
                fliplr=0.0, flipud=0.0, **({"mosaic": 0.0} if config else {}),
            )
            weights = out / "fit/weights/best.pt"
        model = YOLO(str(weights))
        if config:
            metrics = evaluate_panel(model, dataset, manifest, config, split, device, batch)
        else:
            metrics = evaluate_severity(model, dataset, manifest, split, device, batch)
    report = dict(metrics, task=task, split=split, weights_sha256=sha256_file(weights),
                  manifest_sha256=sha256_file(manifest_path), seed=SEED)
    (out / "metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=("panel", "severity"))
    parser.add_argument("dataset", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch", type=int, default=48)
    parser.add_argument("--device", default="0")
    parser.add_argument("--weights", type=Path, help="Evaluate a fixed checkpoint on the reviewed test partition.")
    parser.add_argument("--check", action="store_true", help="Check prepared input and labels without loading a model.")
    args = parser.parse_args()
    if args.epochs < 1 or args.batch < 1:
        parser.error("Epochs and batch size must be positive.")
    if args.check:
        manifest = json.loads((args.dataset / "manifest.json").read_text(encoding="utf-8"))
        split = "test" if args.weights else "val"
        validate_dataset(args.dataset, manifest, args.task, ("train", split))
        print(json.dumps(manifest["counts"], indent=2))
        return
    print(json.dumps(run(args.task, args.dataset, args.out, epochs=args.epochs, batch=args.batch,
                         device=args.device, weights=args.weights), indent=2))


if __name__ == "__main__":
    main()
