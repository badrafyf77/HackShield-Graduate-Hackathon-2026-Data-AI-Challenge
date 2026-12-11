from pathlib import Path

from PIL import Image
import pytest

from training.prepare_severity_masks import AnnotatedPhoto, annotation_area, detail_crop, severity
from training.severity_masks import metrics
from vericlaim.models.calibrated_severity import AreaCalibration, area_severity


def test_polygon_labels_use_frame_area_and_frozen_thresholds():
    polygon = {"exterior": [(0, 0), (50, 0), (50, 50), (0, 50)],
               "interior": [[(10, 10), (30, 10), (30, 30), (10, 30)]]}
    _, area = annotation_area(polygon, 100, 100)
    assert area == pytest.approx(0.21, abs=0.002)
    assert severity(area) == "moderate"
    assert [severity(n) for n in (0.04979, 0.0498, 0.27179, 0.2718)] == [
        "minor", "moderate", "moderate", "major",
    ]


def test_training_detail_crop_keeps_damage_and_adjusts_area(tmp_path: Path):
    photo = tmp_path / "car.png"
    Image.new("RGB", (720, 560)).save(photo)
    panel = [(0.25, 0.25), (0.6, 0.25), (0.6, 0.65), (0.25, 0.65)]
    example = AnnotatedPhoto(photo, "train", "", (0, 0), severity="moderate", area=0.14, polygons=[panel])
    _, polygons, new_area = detail_crop(example)
    assert severity(new_area) == "major"
    assert all(0 <= coordinate <= 1 for point in polygons[0] for coordinate in point)


def test_missing_masks_are_scored_as_incorrect():
    rows = [{"severity": "minor"}, {"severity": "moderate"}]
    score = metrics(rows, [{"severity": "none"}, {"severity": "moderate"}])
    assert score["accuracy"] == score["balanced_accuracy"] == 0.5
    assert score["confusion"]["minor"]["none"] == 1


def test_runtime_calibration_preserves_absent_masks_and_bounds_visible_area():
    calibration = AreaCalibration(weights=(1.0, 1.0), intercept=1.0,
                                  candidate_sha256="", starting_model_sha256="")
    assert area_severity(calibration.estimate(0, 0)) == "none"
    assert calibration.estimate(1, 1) == pytest.approx(1)
    assert area_severity(0.0498) == "moderate"
    assert area_severity(0.2718) == "major"
