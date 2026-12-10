from types import SimpleNamespace

import pytest

from vericlaim.models import yolo


def test_detector_normalizes_original_size_mask_and_returns_detection(tmp_path, monkeypatch):
    original = tmp_path / "photo.jpg"
    box = SimpleNamespace(
        cls=SimpleNamespace(item=lambda: 2), conf=SimpleNamespace(item=lambda: 0.82),
        xyxy=[SimpleNamespace(tolist=lambda: [1.0, 2.0, 6.0, 8.0])],
    )
    mask = SimpleNamespace(count_nonzero=lambda: SimpleNamespace(item=lambda: 25))
    result = SimpleNamespace(
        boxes=[box], masks=SimpleNamespace(data=[mask]), names={2: "dent"}, orig_shape=(10, 20),
    )

    def predict(**kwargs):
        assert kwargs == {"source": str(original), "device": "cpu", "retina_masks": True, "verbose": False}
        return [result]

    monkeypatch.setattr(yolo, "_load_model", lambda: SimpleNamespace(predict=predict))

    assert yolo.detect_damage(original) == [
        yolo.Detection(damage_class="dent", confidence=0.82, area_ratio=0.125, bbox=(1, 2, 6, 8)),
    ]


def test_detector_reports_missing_weights(tmp_path, monkeypatch):
    monkeypatch.setattr(yolo, "WEIGHTS", tmp_path / "missing.pt")
    yolo._load_model.cache_clear()
    with pytest.raises(yolo.ModelUnavailable, match="weights are missing"):
        yolo.detect_damage(tmp_path / "photo.jpg")
