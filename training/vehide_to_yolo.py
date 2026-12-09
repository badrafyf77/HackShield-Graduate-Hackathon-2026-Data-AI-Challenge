"""Convert VehiDE VIA-style polygon annotations to Ultralytics YOLO-seg format.

Split policy (written down before training, see PLAN.md section 3):
  - VehiDE's official Val file becomes OUR TEST split. YOLO never trains on it.
  - Our own val split is carved out of VehiDE Train with a fixed seed.

Usage:
  python training/vehide_to_yolo.py --src data/vehide --out data/vehide_yolo --inspect
  python training/vehide_to_yolo.py --src data/vehide --out data/vehide_yolo
"""

from __future__ import annotations

import argparse
import json
import os
import random
from collections import Counter
from pathlib import Path

from PIL import Image

# VehiDE labels are Vietnamese. Known ones are mapped to English; any label not
# listed here is kept as-is and reported, so nothing is silently dropped.
CLASS_NAMES_EN = {
    "rach": "scratch",
    "tray_son": "paint_chip",
    "mop_lom": "dent",
    "thung": "puncture",
    "vo_kinh": "broken_glass",
    "be_den": "broken_lamp",
    "mat_bo_phan": "missing_part",
}

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def find_annotation_files(src: Path) -> tuple[Path, Path]:
    """Locate the Train and Val annotation JSON files anywhere under src."""
    train, val = None, None
    for path in src.rglob("*.json"):
        name = path.name.lower()
        if "train" in name and train is None:
            train = path
        elif "val" in name and val is None:
            val = path
    if train is None or val is None:
        raise FileNotFoundError(f"Could not find Train/Val annotation JSON under {src} (found train={train}, val={val})")
    return train, val


def index_images(src: Path) -> dict[str, Path]:
    """Map image file name -> path, searching the whole tree (dataset layout varies)."""
    index: dict[str, Path] = {}
    for root, _dirs, files in os.walk(src):
        for f in files:
            if Path(f).suffix.lower() in IMAGE_EXTS:
                index.setdefault(f, Path(root) / f)
    return index


def iter_records(data) -> list[dict]:
    """VIA exports are either a dict keyed by image id, or contain a `_via_img_metadata` dict."""
    if isinstance(data, dict) and "_via_img_metadata" in data:
        data = data["_via_img_metadata"]
    if isinstance(data, dict):
        return list(data.values())
    if isinstance(data, list):
        return data
    raise ValueError(f"Unsupported annotation container: {type(data)}")


def region_polygon(region: dict) -> tuple[list[float], list[float], str] | None:
    """Return (xs, ys, label) for one region. Handles VehiDE (`all_x`/`all_y`/`class`)
    and standard VIA (`shape_attributes.all_points_x` + `region_attributes`)."""
    if "all_x" in region and "all_y" in region:
        xs, ys = region["all_x"], region["all_y"]
        label = region.get("class") or region.get("label")
    else:
        shape = region.get("shape_attributes", {})
        xs, ys = shape.get("all_points_x"), shape.get("all_points_y")
        attrs = region.get("region_attributes", {})
        label = attrs.get("class") or attrs.get("label") or attrs.get("name")
        if label is None and len(attrs) == 1:
            label = next(iter(attrs.values()))
    if not xs or not ys or label is None or len(xs) != len(ys) or len(xs) < 3:
        return None
    return list(map(float, xs)), list(map(float, ys)), str(label).strip()


def regions_of(record: dict) -> list[dict]:
    regions = record.get("regions", [])
    return list(regions.values()) if isinstance(regions, dict) else list(regions)


def inspect(src: Path) -> None:
    train_json, val_json = find_annotation_files(src)
    images = index_images(src)
    print(f"train annotations: {train_json}\nval annotations:   {val_json}\nimages indexed:    {len(images)}")
    for path in (train_json, val_json):
        records = iter_records(json.loads(path.read_text(encoding="utf-8")))
        labels = Counter()
        for rec in records:
            for reg in regions_of(rec):
                poly = region_polygon(reg)
                labels[poly[2] if poly else "<unparseable>"] += 1
        print(f"\n{path.name}: {len(records)} records")
        print("first record keys:", list(records[0].keys()))
        if regions_of(records[0]):
            print("first region:", json.dumps(regions_of(records[0])[0])[:400])
        print("labels:", dict(labels.most_common()))


def to_yolo_lines(record: dict, width: int, height: int, class_ids: dict[str, int], stats: Counter) -> list[str]:
    lines = []
    for reg in regions_of(record):
        poly = region_polygon(reg)
        if poly is None:
            stats["regions_skipped"] += 1
            continue
        xs, ys, label = poly
        cid = class_ids[label]
        coords = []
        for x, y in zip(xs, ys):
            coords.append(f"{min(max(x / width, 0.0), 1.0):.6f}")
            coords.append(f"{min(max(y / height, 0.0), 1.0):.6f}")
        lines.append(f"{cid} " + " ".join(coords))
        stats["regions_written"] += 1
    return lines


def link_or_copy(src: Path, dst: Path) -> None:
    if dst.exists():
        return
    try:
        os.symlink(src.resolve(), dst)
    except OSError:  # Windows without symlink rights
        import shutil

        shutil.copy2(src, dst)


def convert(src: Path, out: Path, val_fraction: float = 0.1, seed: int = 42) -> dict:
    train_json, val_json = find_annotation_files(src)
    images = index_images(src)
    train_records = iter_records(json.loads(train_json.read_text(encoding="utf-8")))
    test_records = iter_records(json.loads(val_json.read_text(encoding="utf-8")))

    # Fixed class order: known classes first (stable ids), then any unknown labels sorted.
    seen = set()
    for rec in train_records + test_records:
        for reg in regions_of(rec):
            poly = region_polygon(reg)
            if poly:
                seen.add(poly[2])
    ordered = [c for c in CLASS_NAMES_EN if c in seen] + sorted(seen - set(CLASS_NAMES_EN))
    class_ids = {c: i for i, c in enumerate(ordered)}

    rng = random.Random(seed)
    shuffled = sorted(train_records, key=lambda r: str(r.get("name") or r.get("filename")))
    rng.shuffle(shuffled)
    n_val = int(len(shuffled) * val_fraction)
    splits = {"val": shuffled[:n_val], "train": shuffled[n_val:], "test": test_records}

    stats = Counter()
    manifest: dict[str, list[str]] = {}
    for split, records in splits.items():
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)
        manifest[split] = []
        for rec in records:
            fname = rec.get("name") or rec.get("filename")
            img_path = images.get(fname) if fname else None
            if img_path is None:
                stats[f"{split}_missing_image"] += 1
                continue
            with Image.open(img_path) as im:
                width, height = im.size
            lines = to_yolo_lines(rec, width, height, class_ids, stats)
            link_or_copy(img_path, out / "images" / split / fname)
            (out / "labels" / split / (Path(fname).stem + ".txt")).write_text("\n".join(lines), encoding="utf-8")
            manifest[split].append(fname)
            stats[f"{split}_images"] += 1

    names = [CLASS_NAMES_EN.get(c, c) for c in ordered]
    yaml_lines = [f"path: {out.resolve().as_posix()}", "train: images/train", "val: images/val", "test: images/test", "names:"]
    yaml_lines += [f"  {i}: {n}" for i, n in enumerate(names)]
    (out / "data.yaml").write_text("\n".join(yaml_lines) + "\n", encoding="utf-8")

    # The manifest lets the case generator prove it only uses test-split photos (integrity rule 6).
    summary = {"classes": names, "source_labels": ordered, "seed": seed, "val_fraction": val_fraction, "stats": dict(stats)}
    (out / "split_manifest.json").write_text(json.dumps({**summary, "files": manifest}, indent=1), encoding="utf-8")
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--val-fraction", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--inspect", action="store_true", help="Print the annotation structure and label counts, then exit")
    args = ap.parse_args()
    if args.inspect:
        inspect(args.src)
        return
    print(json.dumps(convert(args.src, args.out, args.val_fraction, args.seed), indent=1))


if __name__ == "__main__":
    main()
