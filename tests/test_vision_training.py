import json
from hashlib import sha256

from PIL import Image
import pytest

from training.import_public_vision import obscured_fraction, photo_angle
from training.vision_dataset import prepare
from training.vision_train import severity_metrics, validate_dataset


def _photo(path, number, split, *, group=None, severity="minor"):
    name = f"photo-{number}"
    file = path / f"{name}.png"
    Image.new("RGB", (16, 10), (number, 20, 30)).save(file)
    return dict(
        photo_id=name, file=file.name, sha256=sha256(file.read_bytes()).hexdigest(),
        vehicle_group=group or name, split=split, angle="left", privacy_approved=True,
        reviewer="reviewer-a", second_reviewer="reviewer-b" if split == "test" else None,
        panels=[] if severity == "none" else [{"part": "front_left_door", "xyxy": [0.1, 0.2, 0.5, 0.8]}],
        severity=severity,
    )


def _json(path, rows):
    path.write_text(json.dumps(rows), encoding="utf-8")
    return path


def test_prepares_separate_tasks_and_detects_modified_training_labels(tmp_path):
    rows = [
        _photo(tmp_path, 4 * index + j, split, severity=severity)
        for index, split in enumerate(("train", "val", "test"))
        for j, severity in enumerate(("none", "minor", "moderate", "major"))
    ]
    out = tmp_path / "prepared"
    manifest = prepare(_json(tmp_path / "labels.json", rows), tmp_path,
                       _json(tmp_path / "holdout.json", [rows[8]]), out)

    for task in ("panel", "severity"):
        validate_dataset(out, manifest, task, ("train", "val", "test"))
    assert manifest["counts"]["test"]["vehicle_groups"] == 4
    assert len(manifest["counts"]["train"]["cells"]) == 4
    label = out / "panel/labels/train/photo-1.txt"
    assert label.read_text() == "0 0.3 0.5 0.4 0.6\n"
    assert (out / "panel/labels/train/photo-0.txt").read_text() == ""
    label.write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="Prepared panel label changed"):
        validate_dataset(out, manifest, "panel", ("train", "val"))


def test_blocks_vehicle_crossing_splits_and_reserved_photo_in_training(tmp_path):
    train = _photo(tmp_path, 1, "train")
    val = _photo(tmp_path, 2, "val", group=train["vehicle_group"])
    labels = _json(tmp_path / "labels.json", [train, val])
    reserve = _json(tmp_path / "holdout.json", [])
    with pytest.raises(ValueError, match="vehicle or incident spans splits"):
        prepare(labels, tmp_path, reserve, tmp_path / "dataset")

    _json(reserve, [{**train, "photo_id": "separate-id"}])
    with pytest.raises(ValueError, match="Reserved holdout photo"):
        prepare(labels, tmp_path, reserve, tmp_path / "dataset")


def test_majority_baseline_and_balanced_accuracy_expose_severity_imbalance():
    rows = [{"severity": label, "angle": "front"} for label in ("moderate", "moderate", "moderate", "major")]
    metrics = severity_metrics(rows, ["moderate"] * 4, ["none", "minor", "moderate", "major"], "moderate")
    assert metrics["top1_accuracy"] == metrics["always_moderate_baseline"] == 0.75
    assert metrics["balanced_accuracy"] == 0.5
    assert metrics["confusion"]["major"]["moderate"] == 1


def test_public_photo_screen_counts_covered_area_once_and_keeps_angles_unsided():
    assert obscured_fraction([]) == 0
    boxes = [[0.0, 0.0, 1.0, 1.0], [0.0, 0.0, 1.0, 1.0]]
    assert obscured_fraction(boxes) == 1
    assert photo_angle({"front_bumper", "front_door"}) == "front_oblique"
    assert photo_angle({"rear_window", "rear_bumper"}) == "rear"
