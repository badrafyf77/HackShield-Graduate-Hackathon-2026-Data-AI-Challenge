"""Prepare damage segmentation and severity labels from public annotated polygons."""

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import json
from pathlib import Path
from random import Random

from PIL import Image, ImageDraw

from training.import_public_vision import Candidate, digest, filter_duplicates, image_hashes, obscured_fraction
from training.import_public_vision import reserved_photos, save_photo, scan_photos

ROOT = Path(__file__).resolve().parents[1]
CALIBRATION = json.loads((ROOT / "results/calibration/severity_thresholds.json").read_text())
LABELS = ("minor", "moderate", "major")
CUTS = (CALIBRATION["p40_moderate"], CALIBRATION["p80_major"])


def severity(area: float) -> str:
    return LABELS[sum(area >= cut for cut in CUTS)]


@dataclass
class AnnotatedPhoto(Candidate):
    polygons: list[list[tuple[float, float]]] | None = None
    area: float = 0.0


def annotation_area(region: dict, width: int, height: int) -> tuple[list[tuple[float, float]], float]:
    def normalize(points):
        return [(min(1.0, max(0.0, x / width)), min(1.0, max(0.0, y / height))) for x, y in points]

    def raster(points):
        return [(round(x * 1023), round(y * 1023)) for x, y in points]

    exterior = normalize(region["exterior"])
    if len(set(exterior)) < 3:
        return [], 0.0
    mask = Image.new("L", (1024, 1024))
    ink = ImageDraw.Draw(mask)
    ink.polygon(raster(exterior), fill=255)
    for ring in region.get("interior", []):
        if len(ring) >= 3:
            ink.polygon(raster(normalize(ring)), fill=0)
    return exterior, mask.histogram()[255] / 1024**2


def read_photo(annotation: Path) -> AnnotatedPhoto:
    source = annotation.with_name(annotation.name.removesuffix(".json"))
    data = json.loads(annotation.read_text())
    width, height = data["size"]["width"], data["size"]["height"]
    with Image.open(source) as image:
        if image.size != (width, height) or image.getexif().get(274, 1) != 1:
            raise ValueError("Annotation and image coordinates differ.")
    areas = [annotation_area(obj["points"], width, height) for obj in data["objects"]
             if obj["geometryType"] == "polygon" and obj["classTitle"].casefold() != "license-plate"]
    polygons = [outer for outer, area in areas if area >= 0.0001]
    area = max((area for _, area in areas), default=0.0)
    if not polygons:
        raise ValueError("No usable damage polygons.")
    return AnnotatedPhoto(source.resolve(), "train", digest(source), image_hashes(source),
                          severity=severity(area), polygons=polygons, area=area)


def detail_crop(photo: AnnotatedPhoto):
    if photo.severity != "moderate":
        return None
    with Image.open(photo.path) as image:
        width, height = image.size
    xs, ys = zip(*(point for polygon in photo.polygons for point in polygon), strict=True)
    left = max(0, int((min(xs) - 0.06) * width))
    top = max(0, int((min(ys) - 0.06) * height))
    right = min(width, int((max(xs) + 0.06) * width + 1))
    bottom = min(height, int((max(ys) + 0.06) * height + 1))
    if min(right-left, bottom-top) < 128:
        return None
    fraction = (right-left) * (bottom-top) / (width*height)
    largest_area = photo.area / fraction
    if severity(largest_area) != "major":
        return None
    polygons = [[((x*width-left)/(right-left), (y*height-top)/(bottom-top)) for x, y in polygon]
                for polygon in photo.polygons]
    return (left, top, right, bottom), polygons, largest_area


def prepare(source: Path, reserve: Path, scanner: Path, out: Path) -> dict:
    photos, exclusions = [], Counter()
    for annotation in sorted(source.glob("*.json")):
        try:
            photos.append(read_photo(annotation))
        except (OSError, ValueError, KeyError, TypeError):
            exclusions["unusable"] += 1
    photos = filter_duplicates(photos, reserved_photos(reserve), exclusions)
    scans = scan_photos([photo.path for photo in photos], scanner)
    eligible = defaultdict(list)
    for photo in photos:
        if photo.path not in scans:
            exclusions["privacy_scan_failed"] += 1
        elif obscured_fraction(scans[photo.path]) > 0.22:
            exclusions["large_privacy_mask"] += 1
        else:
            eligible[photo.severity].append(photo)

    rng = Random(42)
    out.mkdir(parents=True, exist_ok=False)
    rows, training_moderate = [], []

    def write_example(photo, split, label, polygons, area, crop=None):
        photo_id = f"mask-{len(rows):04d}"
        image_path = out / "images" / split / f"{photo_id}.jpg"
        polygon_path = out / "labels" / split / f"{photo_id}.txt"
        polygon_path.parent.mkdir(parents=True, exist_ok=True)
        save_photo(photo, scans[photo.path], image_path, 960, crop=crop)
        polygon_path.write_text("".join(
            "0 " + " ".join(f"{value:.8f}" for point in polygon for value in point) + "\n"
            for polygon in polygons
        ))
        rows.append(dict(photo_id=photo_id, split=split, severity=label, annotated_area=area,
                         source_file=photo.path.name, source_sha256=photo.source_sha256,
                         crop=crop, image_sha256=digest(image_path), polygon_sha256=digest(polygon_path)))

    for label in LABELS:
        group = eligible[label]
        if len(group) < 2:
            raise ValueError(f"Insufficient annotated {label} photos ({len(group)}).")
        rng.shuffle(group)
        for index, photo in enumerate(group):
            split = "val" if index < max(1, round(len(group) * 0.2)) else "train"
            write_example(photo, split, label, photo.polygons, photo.area)
            if split == "train" and label == "moderate":
                training_moderate.append(photo)
    for photo in training_moderate:
        if details := detail_crop(photo):
            crop, polygons, area = details
            write_example(photo, "train", "major", polygons, area, crop=crop)
    counts = {split: dict(Counter(row["severity"] for row in rows if row["split"] == split))
              for split in ("train", "val")}
    manifest = dict(source="Humans in the Loop, Car Parts and Car Damages, CC0",
                    source_revision="2dbf46f7e23eb0d6f551d38e4f77a11fe9d045b9",
                    cuts=CUTS, reserved_manifest_sha256=digest(reserve),
                    exclusions=dict(exclusions), counts=counts, photos=rows)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--reserve", type=Path, required=True)
    parser.add_argument("--scanner", type=Path, required=True)
    args = parser.parse_args()
    manifest = prepare(args.source, args.reserve, args.scanner, args.out)
    print(json.dumps({key: manifest[key] for key in ("counts", "exclusions")}, indent=2))


if __name__ == "__main__":
    main()
