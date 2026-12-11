"""Freeze document scenarios with screened, distinct real vehicle photos."""

import argparse
from collections import Counter
from dataclasses import dataclass, replace
from datetime import date, timedelta
import json
from pathlib import Path
from random import Random
from statistics import median
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from PIL import Image

from evals.ablation import CONTRACT, ROOT
from evals.generator.freeze import manifest
from evals.golden.run import read_json, write_json
from training.import_public_vision import Candidate, digest, image_hashes, obscured_fraction
from training.import_public_vision import reserved_photos, save_photo, scan_photos, similar
from training.prepare_severity_masks import annotation_area, severity
from training.vehide_to_yolo import region_polygon, regions_of

SEED = 2026121102
RESERVE = ROOT / "evals/splits/real-photo-intake"
TOTAL_PHOTOS = 375
MINIMUM_MAJOR = 18
MIRROR_REVISION = "a985718973659d8aa6764311d736145e6e764c6b"


@dataclass(frozen=True)
class Photo:
    photo_id: str
    source: str
    raw: Path
    privacy_regions: list
    severity: str | None
    qualitative_severity: str | None
    original_sha256: str
    polygon_area: float | None
    vehicle_group: str | None
    damage_family: str | None = None
    archive_photo_path: str | None = None


def original_dimensions(polygons, box_path):
    """Recover and verify the original canvas from the mirror's normalized boxes."""
    boxes = [tuple(map(float, line.split()[1:])) for line in box_path.read_text().splitlines()]
    if len(boxes) != len(polygons) or not boxes:
        raise ValueError("Polygon and box counts differ.")
    extents = [(min(xs), min(ys), max(xs), max(ys)) for xs, ys, _ in polygons]
    pairs = [(shape, box) for shape, box in zip(extents, boxes, strict=True) if box[2] > 0 and box[3] > 0]
    if not pairs:
        raise ValueError("No measurable box.")
    width = round(median((x2-x1)/w for (x1, _, x2, _), (_, _, w, _) in pairs))
    height = round(median((y2-y1)/h for (_, y1, _, y2), (_, _, _, h) in pairs))
    if min(width, height) <= 0:
        raise ValueError("Invalid original dimensions.")
    for (x1, y1, x2, y2), (x, y, w, h) in pairs:
        normalized = ((x1+x2)/(2*width), (y1+y2)/(2*height), (x2-x1)/width, (y2-y1)/height)
        if any(abs(a-b) > 0.001 for a, b in zip(normalized, (x, y, w, h), strict=True)):
            raise ValueError("Mirror boxes do not match the publisher polygons.")
    return width, height


def supplier_candidates(source, scratch, skipped):
    originals = source / "vehide-val"
    protected, fingerprints = reserved_photos(RESERVE / "photos.json", include_fresh=False)
    raw_root = ROOT / "data/raw"
    for name in ("vision-severity-masks-v2", "vision-public-panel-v3", "vision-public-severity-v3"):
        training_dir = raw_root / name
        document = read_json(training_dir / "manifest.json")
        for row in document.get("photos", document.get("rows", [])):
            protected.add(row["source_sha256"])
            for key in ("image", "panel", "severity"):
                if row.get(f"{key}_file") and (path := training_dir / row[f"{key}_file"]).is_file():
                    fingerprints.append(image_hashes(path))
    with ZipFile(raw_root / "vision-public-sources/vehide-train-annotations.json") as archive:
        train_data = json.loads(archive.read("0Train_via_annos.json"))
    train_ids = {row["name"] for row in (train_data.values() if isinstance(train_data, dict) else train_data)}
    for record in read_json(source / "selected_mirror_rows.json"):
        path = originals / record["name"]
        boxes = path.with_suffix(".txt")
        if not path.is_file() or not boxes.is_file():
            skipped["download_failed"] += 1
            continue
        source_hash = digest(path)
        if source_hash in protected or path.name in train_ids:
            skipped["known_file"] += 1
            continue
        with Image.open(path) as photo:
            if photo.getexif().get(274, 1) != 1:
                skipped["orientation_metadata"] += 1
                continue
            photo = photo.convert("RGB")
        polygons = [polygon for region in regions_of(record) if (polygon := region_polygon(region))]
        try:
            original_width, original_height = original_dimensions(polygons, boxes)
        except ValueError:
            skipped["unverified_geometry"] += 1
            continue
        scale = min(1, photo.width / original_width, photo.height / original_height)
        width, height = round(original_width * scale), round(original_height * scale)
        left, top = (photo.width-width)//2, (photo.height-height)//2
        if min(width, height) < 280:
            skipped["small_crop"] += 1
            continue
        # Remove letterbox padding and the source's top assessor overlay.
        overlay = round(height * 0.10)
        candidates = [(annotation_area({"exterior": [(x * width / original_width, y * height / original_height - overlay)
                                                     for x, y in zip(xs, ys, strict=True)]},
                                       width, height-overlay), kind) for xs, ys, kind in polygons]
        (_, area), kind = max(candidates, key=lambda row: row[0][1])
        if area < 0.005:
            skipped["small_visible_damage"] += 1
            continue
        crop = scratch / path.name
        photo.crop((left, top+overlay, left+width, top+height)).save(crop, quality=94)
        fingerprint = image_hashes(crop)
        if any(similar(fingerprint, existing, 5) for existing in fingerprints):
            skipped["similar_photo"] += 1
            continue
        fingerprints.append(fingerprint)
        yield Photo("vehide-" + path.stem, "VehiDE official validation", crop, [], severity(area), None,
                    source_hash, area, record["vehicle_group"], kind, record["archive_photo_path"])


def review_photos(source, scanner, scratch, skipped):
    labels = {row["photo_id"]: row for row in read_json(RESERVE / "ai-visual-review.json")["reviews"]}
    polygons = {row["photo_id"]: row for row in read_json(
        ROOT / "results/run-severity-mask-rerun-20261211/fresh-polygon-labels.json")["rows"]}
    reserve = []
    if set(labels) != set(polygons):
        raise ValueError("Reserved photo label inventories differ.")
    seen = []
    for row in read_json(RESERVE / "photos.json"):
        path = RESERVE / row["file"]
        if digest(path) != row["sha256"]:
            raise ValueError(f"Reserved image changed ({row['photo_id']}).")
        label = labels[row["photo_id"]]
        polygon = polygons[row["photo_id"]]
        fingerprints = image_hashes(path)
        if any(similar(fingerprints, other, 5) for other in seen):
            skipped["reserved_similarity"] += 1
            continue
        seen.append(fingerprints)
        reserve.append(Photo(row["photo_id"], "reserved real photos", path, [], polygon.get("severity"),
                             label.get("visual_severity"), row["sha256"], polygon.get("annotated_area"),
                             row["vehicle_group"]))
    candidates = [*reserve, *supplier_candidates(source, scratch, skipped)]
    scans = scan_photos([item.raw for item in candidates], scanner, scanner_args=("--high-recall",))
    final = []
    for item in candidates:
        if item.raw not in scans:
            skipped["privacy_scan_failed"] += 1
            continue
        regions = scans[item.raw]
        if obscured_fraction(regions) > 0.18:
            skipped["large_privacy_mask"] += 1
            continue
        final.append(replace(item, privacy_regions=regions))
    return final


DESIGNS = (
    "standard", "standard", "standard", "standard", "standard", "standard", "standard",
    "standard", "standard", "standard", "standard", "standard", "standard", "standard",
    "start_day", "last_day", "below_deductible", "at_deductible",
    "before_policy", "after_policy", "liability_only",
    "missing_total", "missing_date", "estimate_before_incident", "conflicting_total",
)


def scenario(index, photo, out, design):
    # Scenario facts and the outcome specification are fixed before the pipeline sees the cases.
    claim_id = f"CLM-FRESH-{index:04d}"
    policy_id = f"POL-FRESH-{index:04d}"
    start = date(2025, 1, 1) + timedelta(days=index % 180)
    end = start + timedelta(days=364)
    incident = {
        "start_day": start, "last_day": end, "before_policy": start-timedelta(days=1),
        "after_policy": end+timedelta(days=1),
    }.get(design, start + timedelta(days=45 + index % 185))
    deductible = (200, 300, 500)[index % 3]
    total = 490 + (index * 137) % 4500
    if design == "below_deductible":
        total = deductible - 40
    if design == "at_deductible":
        total = deductible
    declared = total + 960 if design == "conflicting_total" else total
    estimate_date = incident + timedelta(days=-1 if design == "estimate_before_incident" else 2)
    coverage = ["third_party_liability"] if design == "liability_only" else ["collision_damage"]
    folder = out / "files" / claim_id
    photo_path = folder / "image-1.jpg"
    photo_input = Candidate(photo.raw, "test", photo.original_sha256, (0, 0))
    save_photo(photo_input, photo.privacy_regions, photo_path, 960)
    estimate = folder / "estimate.txt"
    # Do not assign a side or specific panel to a claim unless the source establishes it.
    estimate.write_text(
        "Repair estimate\nDamaged parts: exterior bodywork\n"
        + (f"Total incl. VAT: {total} EUR\n" if design != "missing_total" else "")
        + (f"Estimate date: {estimate_date.isoformat()}\n" if design != "missing_date" else "")
    )
    descriptions = (
        "My vehicle made contact with another vehicle. The photo shows the area submitted for repair.",
        "I am reporting bodywork damage after a collision. The photo and the repair quote are attached.",
        "The car contacted another vehicle during a manoeuvre. This is the photo I am submitting with the estimate.",
        "The vehicle was damaged in a collision. The repair estimate covers the bodywork in the photograph.",
    )
    claim = {"claim_id": claim_id, "policy_id": policy_id, "incident": {
        "date": incident.isoformat(), "type": "collision", "description": descriptions[index % len(descriptions)]},
        "estimated_amount_eur": declared, "attachments": [photo_path.relative_to(out).as_posix(),
                                                         estimate.relative_to(out).as_posix()],
        "reported_by": "policyholder"}
    policy = dict(policy_id=policy_id, coverage=coverage, effective_from=start.isoformat(),
                  effective_to=end.isoformat(), deductible_eur=deductible)

    case_key = {
        "before_policy": ("not_covered", "automatic", ["C-01"]),
        "after_policy": ("not_covered", "automatic", ["C-01"]),
        "liability_only": ("not_covered", "automatic", ["C-01"]),
        "missing_total": ("undetermined", "human_review", ["C-03"]),
        "missing_date": ("undetermined", "human_review", ["C-03"]),
        "estimate_before_incident": ("undetermined", "fraud_review", ["C-04"]),
        "conflicting_total": ("undetermined", "fraud_review", ["C-04"]),
    }
    decision, route, citations = case_key.get(design, ("covered", "automatic", ["C-01", "C-05"]))
    photo_label = {"source": photo.source, "source_id": photo.photo_id, "severity": photo.severity,
                   "qualitative_severity": photo.qualitative_severity, "polygon_area": photo.polygon_area}
    label = dict(claim_id=claim_id, scenario_id=design, decision=decision, route=route,
                 eligible_amount_eur=max(0, total-deductible) if decision == "covered" else None,
                 required_citations=citations, image_observations=[photo_label])
    provenance = dict(claim_id=claim_id, photo_id=photo.photo_id, vehicle_group=photo.vehicle_group,
                      source=photo.source, source_sha256=photo.original_sha256, prepared_sha256=digest(photo_path),
                      privacy_mask_count=len(photo.privacy_regions), damage_family=photo.damage_family,
                      archive_photo_path=photo.archive_photo_path)
    return claim, policy, label, provenance


def build(source, scanner, out):
    skipped = Counter()
    with TemporaryDirectory(prefix="vericlaim-holdout-") as temp:
        photos = review_photos(source, scanner, Path(temp), skipped)
        rng = Random(SEED)
        print("Screened pool:", Counter((p.source, p.severity) for p in photos), dict(skipped), flush=True)
        reserved = [p for p in photos if p.source == "reserved real photos"]
        supplier = [p for p in photos if p.source == "VehiDE official validation"]
        rng.shuffle(supplier)
        major = [p for p in supplier if p.severity == "major"][:MINIMUM_MAJOR]
        remaining = [p for p in supplier if p not in major]
        photos = reserved + major + remaining[:TOTAL_PHOTOS-len(reserved)-len(major)]
        rng.shuffle(photos)
        if len(photos) != TOTAL_PHOTOS or len(major) < MINIMUM_MAJOR:
            raise ValueError(f"The screened pool needs {TOTAL_PHOTOS} photos and {MINIMUM_MAJOR} publisher-polygon major examples.")
        out.mkdir(parents=True, exist_ok=False)
        items = [scenario(i, photo, out, DESIGNS[(i-1) % len(DESIGNS)])
                 for i, photo in enumerate(photos, 1)]
        claims, policies, labels, provenance = map(list, zip(*items, strict=True))
        for name, payload in (("claims", claims), ("policies", policies), ("labels", labels), ("provenance", provenance)):
            write_json(out / f"{name}.json", payload)
        (out / "contract.md").write_bytes(CONTRACT.read_bytes())
        counts = dict(seed=SEED, exclusions=dict(skipped), photos=len(photos), mirror_revision=MIRROR_REVISION,
                      sources=dict(Counter(item.source for item in photos)),
                      benchmark_classes=dict(Counter(item.severity or "unscored" for item in photos)),
                      scenarios=dict(Counter(row["scenario_id"] for row in labels)),
                      expected_automatic=sum(row["route"] == "automatic" for row in labels))
        write_json(out / "design.json", counts)
    out.with_suffix(".sha256").write_bytes(manifest(out))
    print(counts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--scanner", type=Path, required=True)
    args = parser.parse_args()
    build(args.source, args.scanner, args.output)


if __name__ == "__main__":
    main()
