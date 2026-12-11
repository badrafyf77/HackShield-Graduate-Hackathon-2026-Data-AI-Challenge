"""Build separate vision datasets from reviewed photo labels."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re
from typing import Literal

from PIL import Image, ImageOps
from pydantic import BaseModel, ConfigDict, Field, model_validator

from vericlaim.agents.parts import Part

ROOT = Path(__file__).resolve().parents[1]
SEVERITIES = ("none", "minor", "moderate", "major")
SPLITS = ("train", "val", "test")
Angle = Literal["front", "rear", "left", "right", "front_left", "front_right",
                "rear_left", "rear_right", "detail", "unknown"]
Severity = Literal["none", "minor", "moderate", "major"]
PANEL_NAMES = [part.value for part in Part if part != Part.OTHER]


class Panel(BaseModel):
    model_config = ConfigDict(extra="forbid")
    part: Part
    xyxy: tuple[float, float, float, float]

    @model_validator(mode="after")
    def check_box(self):
        left, top, right, bottom = self.xyxy
        if self.part == Part.OTHER or not (0 <= left < right <= 1 and 0 <= top < bottom <= 1):
            raise ValueError("Use a known panel and a positive normalized box within the image.")
        return self


class Photo(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    photo_id: str = Field(pattern=r"^[A-Za-z0-9_-]{1,100}$")
    file: str
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    vehicle_group: str = Field(min_length=1)
    split: Literal["train", "val", "test"]
    angle: Angle
    privacy_approved: Literal[True]
    reviewer: str = Field(min_length=1)
    second_reviewer: str | None = None
    panels: list[Panel] | None = None
    severity: Severity | None = None

    @model_validator(mode="after")
    def check_review(self):
        if self.panels is None and self.severity is None:
            raise ValueError("Include at least one reviewed task label.")
        if self.split == "test" and (
            not self.second_reviewer or self.second_reviewer.casefold() == self.reviewer.casefold()
        ):
            raise ValueError("Test labels need agreement from a second, distinct reviewer.")
        if self.severity == "none" and self.panels:
            raise ValueError("A no-damage photo cannot have damaged-panel boxes.")
        return self


def _digest(data: bytes) -> str:
    return sha256(data).hexdigest()


def _read_rows(path: Path) -> list[dict]:
    return json.loads(path.read_text(encoding="utf-8"))


def _inventory(labels: Path, photos_dir: Path, reserve: Path) -> list[tuple[Photo, Path]]:
    reserved = _read_rows(reserve)
    protected_ids = {item["photo_id"].casefold() for item in reserved}
    protected_hashes = {item["sha256"] for item in reserved}
    legacy_manifest = ROOT / "evals/splits/photo-test.sha256"
    protected_hashes.update(line.split("  ", 1)[0] for line in legacy_manifest.read_text().splitlines()
                            if re.search(r"\.(jpe?g|png|webp)$", line, flags=re.IGNORECASE))
    photos = [Photo.model_validate(item) for item in _read_rows(labels)]
    if not photos:
        raise ValueError("The label manifest is empty.")
    ids, hashes, groups = set(), set(), {}
    approved = []
    for photo in sorted(photos, key=lambda item: item.photo_id):
        path = (photos_dir / photo.file).resolve()
        if Path(photo.file).is_absolute() or not path.is_relative_to(photos_dir):
            raise ValueError(f"Photo path escapes the photo root ({photo.photo_id}).")
        raw_digest = _digest(path.read_bytes())
        if raw_digest != photo.sha256:
            raise ValueError(f"Photo changed after review ({photo.photo_id}).")
        key = photo.photo_id.casefold()
        if photo.split != "test" and (key in protected_ids or raw_digest in protected_hashes):
            raise ValueError(f"Reserved holdout photo cannot enter train or validation ({photo.photo_id}).")
        with Image.open(path) as im:
            oriented = ImageOps.exif_transpose(im).convert("RGB")
            pixels = _digest(str(oriented.size).encode() + oriented.tobytes())
        if key in ids or pixels in hashes:
            raise ValueError(f"Duplicate photo ID or pixels ({photo.photo_id}).")
        group = photo.vehicle_group.casefold()
        if groups.setdefault(group, photo.split) != photo.split:
            raise ValueError(f"A vehicle or incident spans splits ({photo.vehicle_group}).")
        ids.add(key)
        hashes.add(pixels)
        approved.append((photo, path))
    return approved


def _counts(rows: list[dict]) -> dict:
    result = {}
    for split in SPLITS:
        cohort = [row for row in rows if row["split"] == split]
        cells = Counter((row["angle"], row["severity"] or "unlabelled",
                         panel["part"] if panel else "no_panel_label" if row["panels"] is None else "no_damage")
                        for row in cohort for panel in ({item["part"]: item for item in row["panels"] or []}.values() or [None]))
        # Track the joint distribution so missing views cannot be hidden by totals.
        result[split] = {
            "photos": len(cohort),
            "vehicle_groups": len({row["vehicle_group"].casefold() for row in cohort}),
            "angles": dict(Counter(row["angle"] for row in cohort)),
            "severities": dict(Counter(row["severity"] or "unlabelled" for row in cohort)),
            "panels": dict(Counter(part for row in cohort for part in {item["part"] for item in row["panels"] or []})),
            "cells": [dict(angle=angle, severity=severity, panel=part, photos=n)
                      for (angle, severity, part), n in sorted(cells.items())],
        }
    return result


def prepare(labels: Path, photos_dir: Path, reserve: Path, out: Path) -> dict:
    approved = _inventory(labels, photos_dir.resolve(), reserve)
    all_panels = {box.part for photo, _ in approved for box in photo.panels or []}
    train_panels = {box.part for photo, _ in approved if photo.split == "train" for box in photo.panels or []}
    if unseen := all_panels - train_panels:
        raise ValueError("These evaluation panels need reviewed training examples: " + ", ".join(sorted(unseen)))
    panel_classes = [name for name in PANEL_NAMES if name in train_panels]
    out.mkdir(parents=True, exist_ok=False)
    rows = []
    for photo, path in approved:
        row = photo.model_dump(mode="json", exclude={"file"})
        with Image.open(path) as im:
            pixels = ImageOps.exif_transpose(im).convert("RGB")
        # The reviewed boxes use displayed (EXIF-corrected) coordinates.
        if photo.panels is not None:
            dest = out / "panel/images" / photo.split / f"{photo.photo_id}.jpg"
            label = out / "panel/labels" / photo.split / f"{photo.photo_id}.txt"
            dest.parent.mkdir(parents=True, exist_ok=True)
            label.parent.mkdir(parents=True, exist_ok=True)
            pixels.save(dest, quality=95)
            lines = []
            for panel in photo.panels:
                x1, y1, x2, y2 = panel.xyxy
                values = ((x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1)
                lines.append(f"{panel_classes.index(panel.part)} " + " ".join(f"{value:.9g}" for value in values))
            label.write_text("".join(line + "\n" for line in lines), encoding="utf-8")
            row["panel_file"] = dest.relative_to(out).as_posix()
            row["panel_sha256"] = _digest(dest.read_bytes())
            row["panel_labels_sha256"] = _digest(label.read_bytes())
        if photo.severity is not None:
            dest = out / "severity" / photo.split / photo.severity / f"{photo.photo_id}.jpg"
            dest.parent.mkdir(parents=True, exist_ok=True)
            pixels.save(dest, quality=95)
            row["severity_file"] = dest.relative_to(out).as_posix()
            row["severity_sha256"] = _digest(dest.read_bytes())
        rows.append(row)
    manifest = {
        "label_manifest_sha256": _digest(labels.read_bytes()),
        "reserved_manifest_sha256": _digest(reserve.read_bytes()),
        "panel_classes": panel_classes,
        "severity_classes": list(SEVERITIES),
        "counts": _counts(rows),
        "rows": rows,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("labels", type=Path)
    parser.add_argument("--photos", type=Path, required=True)
    parser.add_argument("--reserve", type=Path, required=True, help="The reserved holdout photo manifest.")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    try:
        report = prepare(args.labels, args.photos, args.reserve, args.out)
    except (ValueError, OSError) as error:
        parser.exit(2, f"{error}\n")
    for split, counts in report["counts"].items():
        print(f"{split}: {counts['photos']} photos, {counts['vehicle_groups']} vehicle groups")
        print("  severity:", counts["severities"], "angle:", counts["angles"], "panels:", counts["panels"])


if __name__ == "__main__":
    main()
