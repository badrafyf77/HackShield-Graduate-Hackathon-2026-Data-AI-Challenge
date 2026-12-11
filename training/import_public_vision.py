"""Prepare development baselines from public photo annotations without using the reserved holdout."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
from random import Random
import subprocess

from PIL import Image, ImageDraw, ImageOps

SEVERITY = {"01-minor": "minor", "02-moderate": "moderate", "03-severe": "major"}
PANEL = {
    "Front-bumper": "front_bumper", "Back-bumper": "rear_bumper", "Hood": "hood", "Trunk": "trunk",
    "Roof": "roof", "Windshield": "windscreen", "Back-windshield": "rear_window",
    "Front-window": "front_side_window", "Back-window": "rear_side_window",
    "Front-door": "front_door", "Back-door": "rear_door", "Fender": "fender",
    "Quarter-panel": "quarter_panel", "Rocker-panel": "rocker_panel",
    "Headlight": "headlight", "Tail-light": "taillight", "Mirror": "mirror",
    "Front-wheel": "front_wheel", "Back-wheel": "rear_wheel", "Grille": "grille",
}


@dataclass
class Candidate:
    path: Path
    split: str
    source_sha256: str
    hash_pair: tuple[int, int]
    severity: str | None = None
    panels: list[dict] | None = None
    plates: list[tuple[float, float, float, float]] | None = None
    angle: str = "unlabelled"


def digest(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def _dhash(grey: Image.Image) -> int:
    grey = grey.resize((9, 8), Image.Resampling.LANCZOS)
    return sum((grey.getpixel((x, y)) > grey.getpixel((x + 1, y))) << (y * 8 + x)
               for y in range(8) for x in range(8))


def image_hashes(path: Path) -> tuple[int, int]:
    with Image.open(path) as image:
        image = ImageOps.exif_transpose(image).convert("L")
        if min(image.size) < 100 or image.entropy() < 2:
            raise ValueError("Image too small or has too little visual information.")
        return _dhash(image), _dhash(ImageOps.mirror(image))


def similar(hashes: tuple[int, int], other: tuple[int, int], threshold: int) -> bool:
    return min((hashes[0] ^ item).bit_count() for item in other) <= threshold


def photo_angle(parts: set[str]) -> str:
    front = bool(parts & {"front_bumper", "headlight", "hood", "windscreen"})
    rear = bool(parts & {"rear_bumper", "taillight", "trunk", "rear_window"})
    side = bool(parts & {"front_door", "rear_door", "front_side_window", "rear_side_window", "rocker_panel"})
    if front == rear:
        return "side_or_detail" if side else "unlabelled"
    view = "front" if front else "rear"
    return f"{view}_oblique" if side else view


def load_candidate(path: Path, task: str) -> Candidate:
    hashes = image_hashes(path)
    candidate = Candidate(path, "train", digest(path), hashes)
    if task == "severity":
        with Image.open(path) as image:
            if image.getexif().get(274, 1) != 1:
                raise ValueError("The privacy scanner requires display-oriented source files.")
        source_split, category = path.parents[1].name, path.parent.name
        candidate.split = "val" if source_split == "validation" else "train"
        candidate.severity = SEVERITY[category]
        return candidate
    data = json.loads(path.with_name(path.name + ".json").read_text(encoding="utf-8"))
    width, height = data["size"]["width"], data["size"]["height"]
    with Image.open(path) as image:
        if image.size != (width, height) or image.getexif().get(274, 1) != 1:
            raise ValueError("Annotation and displayed image coordinates differ.")
    candidate.panels, candidate.plates = [], []
    for obj in data["objects"]:
        part = obj["classTitle"]
        if part not in PANEL and part != "License-plate":
            continue
        points = obj["points"]["exterior"]
        if len(points) < 2:
            continue
        xs, ys = zip(*points, strict=True)
        left, top, right, bottom = (
            max(0, min(xs)) / width, max(0, min(ys)) / height,
            min(width, max(xs)) / width, min(height, max(ys)) / height,
        )
        if right <= left or bottom <= top:
            continue
        box = (left, top, right, bottom)
        if part == "License-plate":
            candidate.plates.append(box)
        elif (right - left) * width >= 6 and (bottom - top) * height >= 6:
            candidate.panels.append({"part": PANEL[part], "xyxy": box})
    if not candidate.panels:
        raise ValueError("No usable panel polygons.")
    candidate.angle = photo_angle({box["part"] for box in candidate.panels})
    return candidate


def reserved_photos(reserve: Path, *, include_fresh: bool = True) -> tuple[set[str], list[tuple[int, int]]]:
    rows = json.loads(reserve.read_text(encoding="utf-8"))
    hashes = {row[key] for row in rows for key in ("sha256", "download_sha256") if row.get(key)}
    repository = Path(__file__).resolve().parents[1]
    split = repository / "evals/splits/photo-test"
    hashes.update(line.split("  ", 1)[0] for line in split.with_suffix(".sha256").read_text().splitlines())
    paths = [*(reserve.parent / row["file"] for row in rows),
             *(repository / "data/vehide/photo_bank").glob("*.jpg"), *split.rglob("*.jpg")]
    fresh = split.with_name("fresh-photo-holdout")
    if include_fresh and fresh.with_suffix(".sha256").exists() and (fresh / "provenance.json").exists():
        for row in json.loads((fresh / "provenance.json").read_text(encoding="utf-8")):
            hashes.update((row["source_sha256"], row["prepared_sha256"]))
        paths.extend(fresh.rglob("*.jpg"))
    return hashes, [image_hashes(path) for path in paths]


def scan_photos(paths: list[Path], scanner: Path, *, scanner_args: tuple[str, ...] = ()) -> dict:
    def scan(chunk):
        command = subprocess.run([str(scanner.resolve()), *scanner_args], input="".join(f"{path}\n" for path in chunk),
                                 capture_output=True, text=True, check=True)
        return [json.loads(line) for line in command.stdout.splitlines()]
    chunks = [paths[start:start + 64] for start in range(0, len(paths), 64)]
    with ThreadPoolExecutor(max_workers=4) as pool:
        scanned = {}
        for received, rows in enumerate(pool.map(scan, chunks), 1):
            scanned.update((Path(row["path"]), row["boxes"]) for row in rows if row["ok"])
            print(f"Privacy scan blocks completed: {received}/{len(chunks)}", flush=True)
    return scanned


def obscured_fraction(regions: list) -> float:
    grid = Image.new("1", (128, 128))
    draw = ImageDraw.Draw(grid)
    for left, top, right, bottom in regions:
        margin = max(0.01, (bottom - top) * 0.2)
        draw.rectangle(((left-margin)*128, (top-margin)*128,
                        (right+margin)*128, (bottom+margin)*128), fill=255)
    return grid.histogram()[255] / (128**2)


def filter_duplicates(candidates: list[Candidate], reserved: tuple[set[str], list[tuple[int, int]]], report: Counter):
    exact, perceptual = reserved
    clusters: dict[int, list[Candidate]] = defaultdict(list)
    searchable = []
    for candidate in candidates:
        if candidate.source_sha256 in exact or any(similar(candidate.hash_pair, other, 5) for other in perceptual):
            report["reserved_overlap"] += 1
            continue
        match = next((i for i, other in enumerate(searchable) if similar(candidate.hash_pair, other, 4)), None)
        if match is None:
            match = len(searchable)
            searchable.append(candidate.hash_pair)
        clusters[match].append(candidate)
    accepted = []
    for group in clusters.values():
        if len({item.severity for item in group}) > 1:
            report["duplicate_with_conflicting_severity"] += len(group)
            continue
        # Preserve an existing validation member when the publisher split contains a near duplicate.
        accepted.append(next((item for item in group if item.split == "val"), group[0]))
        report["duplicate_removed"] += len(group) - 1
    return accepted


def save_photo(candidate: Candidate, redactions: list, destination: Path, max_edge: int,
               *, crop: tuple[int, int, int, int] | None = None) -> int:
    with Image.open(candidate.path) as image:
        image = ImageOps.exif_transpose(image).convert("RGB")
    width, height = image.size
    draw = ImageDraw.Draw(image)
    regions = [*redactions, *(candidate.plates or [])]
    for left, top, right, bottom in regions:
        margin = max(0.01, (bottom - top) * 0.2)
        draw.rectangle((max(0, left-margin)*width, max(0, top-margin)*height,
                        min(1, right+margin)*width, min(1, bottom+margin)*height), fill=(127, 127, 127))
    if crop is not None:
        image = image.crop(crop)
    image.thumbnail((max_edge, max_edge), Image.Resampling.LANCZOS)
    destination.parent.mkdir(parents=True, exist_ok=True)
    image.save(destination, format="JPEG", quality=93)
    return len(regions)


def create_dataset(task: str, source: Path, reserve: Path, scanner: Path, out: Path) -> dict:
    source = source.resolve()
    filepaths = sorted(path for path in source.rglob("*")
                       if path.suffix.lower() in {".jpeg", ".jpg", ".png", ".webp"})
    report = Counter(source_photos=len(filepaths))
    candidates = []
    for path in filepaths:
        try:
            candidates.append(load_candidate(path, task))
        except (OSError, ValueError, KeyError, TypeError):
            report["unusable_image_or_annotation"] += 1
    candidates = filter_duplicates(candidates, reserved_photos(reserve), report)
    scans = scan_photos([candidate.path for candidate in candidates], scanner)
    report["privacy_scan_failed"] = len(candidates) - len(scans)
    candidates = [candidate for candidate in candidates if candidate.path in scans]
    screened = []
    for candidate in candidates:
        if obscured_fraction([*scans[candidate.path], *(candidate.plates or [])]) > 0.22:
            report["large_privacy_mask"] += 1
        else:
            screened.append(candidate)
    candidates = screened
    if task == "panel":
        Random(42).shuffle(candidates)
        n_val = round(len(candidates) * 0.18)
        for candidate in candidates[:n_val]:
            candidate.split = "val"
    support = {split: Counter(part for item in candidates if item.split == split
                              for part in {panel["part"] for panel in item.panels or []})
               for split in ("train", "val")}
    panel_classes = [name for name in PANEL.values() if support["train"][name] >= 15 and support["val"][name] >= 5]
    if task == "panel" and not panel_classes:
        raise ValueError("No panel category has enough training examples to form a baseline.")

    out.mkdir(parents=True, exist_ok=False)
    rows = []
    for index, item in enumerate(candidates):
        photo_id = f"public-{task}-{index:04d}"
        split = item.split
        panels = [panel for panel in item.panels or [] if panel["part"] in panel_classes]
        row = dict(photo_id=photo_id, split=split, angle=item.angle, severity=item.severity, panels=panels,
                   source_file=item.path.relative_to(source).as_posix(), source_sha256=item.source_sha256)
        if task == "panel":
            if not panels:
                report["only_sparse_panel_classes"] += 1
                continue
            dest = out / "panel/images" / split / f"{photo_id}.jpg"
            label = out / "panel/labels" / split / f"{photo_id}.txt"
            label.parent.mkdir(parents=True, exist_ok=True)
            with label.open("w", encoding="utf-8") as handle:
                for box in panels:
                    left, top, right, bottom = box["xyxy"]
                    values = ((left+right)/2, (top+bottom)/2, right-left, bottom-top)
                    handle.write(f"{panel_classes.index(box['part'])} " + " ".join(f"{n:.9g}" for n in values) + "\n")
            row["panel_labels_sha256"] = digest(label)
        else:
            dest = out / "severity" / split / item.severity / f"{photo_id}.jpg"

        redactions = save_photo(item, scans[item.path], dest, 1056 if task == "panel" else 576)
        report["photos_with_masked_regions"] += bool(redactions)
        row[f"{task}_file"] = dest.relative_to(out).as_posix()
        row[f"{task}_sha256"] = digest(dest)
        rows.append(row)
    counts = {
        split: {"photos": sum(row["split"] == split for row in rows),
                "severities": dict(Counter(row["severity"] for row in rows if row["split"] == split and row["severity"])),
                "panels": dict(Counter(box["part"] for row in rows if row["split"] == split for box in row["panels"])),
                "view_buckets": dict(Counter(row["angle"] for row in rows if row["split"] == split))}
        for split in ("train", "val")
    }
    manifest = {
        "stage": "development_baseline",
        "source": ("Humans in the Loop Car Parts and Car Damages, CC0, pinned mirror revision"
                   if task == "panel" else "Kaggle Car Damage Severity Dataset v1, CC BY-NC-SA 4.0"),
        "source_url": ("https://humansintheloop.org/resources/datasets/car-parts-and-car-damages-dataset/"
                       if task == "panel" else "https://www.kaggle.com/datasets/prajwalbhamere/car-damage-severity-dataset"),
        "panel_classes": panel_classes,
        "severity_classes": list(SEVERITY.values()),
        "image_size": 768 if task == "panel" else 384,
        "reserved_manifest_sha256": digest(reserve),
        "filter_counts": dict(report),
        "counts": counts,
        "rows": rows,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=("panel", "severity"))
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--reserve", type=Path, required=True)
    parser.add_argument("--scanner", type=Path, required=True)
    args = parser.parse_args()
    manifest = create_dataset(args.task, args.source, args.reserve, args.scanner, args.out)
    print(json.dumps({"counts": manifest["counts"], "filter_counts": manifest["filter_counts"]}, indent=2))


if __name__ == "__main__":
    main()
