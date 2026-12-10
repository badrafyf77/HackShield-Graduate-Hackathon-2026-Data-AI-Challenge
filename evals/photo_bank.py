"""Build the local VehiDE photo bank from the committed manifest (PLAN_V2 Phase 3b).

The manifest `evals/photo_bank.json` holds no images: per photo the VehiDE source id, the crop box applied to the
raw official-Val image (letterbox padding and the top 10 % overlay band removed, plus any extra crop that hides a
plate), whether it is mirrored, the zone and severity labels (rule: `evals/analysis/rubric.md` §7) and the
dev/test partition. Every listed photo was checked by eye for plates, people and burned-in personal data.

    python evals/photo_bank.py partition            # once: assign dev/test, stratified, fixed seed
    python evals/photo_bank.py build RAW_DIR        # RAW_DIR holds the official VehiDE Val jpgs
        -> data/vehide/photo_bank_full/  every photo + bank.json, the --photo-bank for --photo-twin (gitignored:
                                         test photos never go in git)
        -> data/vehide/photo_bank/       the dev partition only + bank.json (committed, like the first dev bank)
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from random import Random

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "evals/photo_bank.json"
BANK = ROOT / "data/vehide/photo_bank_full"
DEV_BANK = ROOT / "data/vehide/photo_bank"
SEED = 20261213
DEV_SHARE = 0.3


def partition(rows):
    """~30 % dev / ~70 % test per (zone, severity) stratum. Photos already in dev stay there (seen in Phase 4)."""
    strata = defaultdict(list)
    for row in rows:
        strata[(row["zone"], row["severity"])].append(row)
    rng = Random(SEED)
    for key in sorted(strata):
        group = strata[key]
        fixed = [row for row in group if row.get("partition")]
        free = sorted((row for row in group if not row.get("partition")), key=lambda row: row["source_id"])
        rng.shuffle(free)
        dev = max(0, round(DEV_SHARE * len(group)) - sum(row["partition"] == "dev" for row in fixed))
        for index, row in enumerate(free):
            row["partition"] = "dev" if index < dev else "test"


def build(rows, raw):
    from PIL import Image, ImageOps

    bank = []
    for folder in (BANK, DEV_BANK):
        folder.mkdir(parents=True, exist_ok=True)
    for row in rows:
        image = Image.open(raw / row["file"]).convert("RGB").crop(tuple(row["crop"]))
        if row["flipped"]:
            image = ImageOps.mirror(image)
        name = f"{row['source_id']}.jpg"
        for folder in (BANK, DEV_BANK) if row["partition"] == "dev" else (BANK,):
            image.save(folder / name, quality=92)
        bank.append({"source_id": row["source_id"], "file": name, "vehide_split": "test", "partition": row["partition"],
                     "redacted": True, "zone": row["zone"], "severity": row["severity"]})
    (BANK / "bank.json").write_text(json.dumps(bank, indent=1) + "\n", encoding="utf-8")
    dev = [row for row in bank if row["partition"] == "dev"]
    (DEV_BANK / "bank.json").write_text(json.dumps(dev, indent=1) + "\n", encoding="utf-8")
    return bank


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("operation", choices=("partition", "build"))
    parser.add_argument("raw", nargs="?", type=Path)
    args = parser.parse_args()
    rows = json.loads(MANIFEST.read_text(encoding="utf-8"))
    if args.operation == "partition":
        partition(rows)
        MANIFEST.write_text(json.dumps(rows, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    else:
        if args.raw is None:
            parser.error("build needs RAW_DIR.")
        rows = build(rows, args.raw)
    counts = defaultdict(int)
    for row in rows:
        counts[row.get("partition"), row["zone"], row["severity"]] += 1
    for key in sorted(counts, key=str):
        print(*key, counts[key])
    print(len(rows), "photos")


if __name__ == "__main__":
    main()
