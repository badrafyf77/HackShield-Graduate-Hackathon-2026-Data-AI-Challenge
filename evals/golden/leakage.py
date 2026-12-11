"""Detect held-out material in repository prompts, examples, and compiled programs."""

import ast
import base64
import binascii
import hashlib
import json
import re
import subprocess
import sys
import unicodedata
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from tempfile import TemporaryDirectory

from defusedxml import ElementTree
from defusedxml.common import DefusedXmlException
from PIL import Image

from evals.generator.freeze import manifest
from evals.golden.run import MANIFEST, ROOT, case_input, load_cases, official_inputs, read_json
from vericlaim.agents.image_input import RASTER_FORMATS, _read_image

PROMPT_SUFFIXES = {".py", ".json", ".jsonl", ".md", ".txt", ".jinja", ".jinja2", ".yaml", ".yml", ".toml"}
DATA_URI = re.compile(r"data:[^;,\s]+;base64,([A-Za-z0-9+/=]+)")
BARE_BASE64 = re.compile(r"[A-Za-z0-9+/]{128,}={0,2}")
INPUT_ID = re.compile(r"(?<![\w-])(?:clm|pol|vehide)-[\w-]+(?![\w-])")


def normalize(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


@dataclass
class Fingerprints:
    identifiers: dict[str, str] = field(default_factory=dict)
    passages: dict[str, str] = field(default_factory=dict)
    digests: dict[str, str] = field(default_factory=dict)

    def claim(self, payload: dict, source: str) -> None:
        for key in ("claim_id", "policy_id"):
            if value := payload.get(key):
                self.identifiers[normalize(value)] = source
        if description := payload.get("incident", {}).get("description"):
            self.passage(description, source)

    def passage(self, text: str, source: str) -> None:
        value = normalize(text)
        if len(value) >= 24:
            self.passages[value] = source

    def attachment(self, path: Path, source: str) -> None:
        data = path.read_bytes()
        self.digests[hashlib.sha256(data).hexdigest()] = source
        suffix = path.suffix.lower()
        if suffix in {".txt", ".svg"}:
            self.passage(data.decode("utf-8"), source)
        if suffix == ".svg" or suffix in RASTER_FORMATS:
            try:
                pixels = _read_image(path, encode_raster=True)
            except (OSError, ValueError, SyntaxError, ElementTree.ParseError, DefusedXmlException,
                    Image.DecompressionBombError):
                # The holdouts intentionally include unreadable attachments. The
                # raw fingerprint still applies when there is no model image.
                return
            self.digests[hashlib.sha256(pixels).hexdigest()] = source


def frozen_fingerprints(root: Path, result: Fingerprints, directory: Path) -> None:
    splits = root / "evals/splits"
    modes = ("test", "photo-test")
    for name in modes:
        for row in (splits / f"{name}.sha256").read_text(encoding="utf-8").splitlines():
            digest, path = row.split("  ", 1)
            if path.startswith("files/"):
                result.identifiers[Path(path).parts[1].casefold()] = name
                result.digests[digest] = name

    test = splits / "test"
    if not test.exists():
        subprocess.run([sys.executable, str(root / "evals/generator/generate.py"), "test",
                        "--output", str(directory)], check=True, capture_output=True)
        test = directory / "test"
    if manifest(test) != (splits / "test.sha256").read_bytes():
        raise ValueError("Cannot fingerprint an unverified drawing holdout.")
    # The photo twin shares the drawing claim headers, policies, and estimate text.
    # Its committed manifest supplies hashes for the photo bytes without reading them.
    for claim in read_json(test / "claims.json"):
        result.claim(claim, "frozen holdout")
        for reference in claim["attachments"]:
            path = test / reference
            if path.suffix.lower() in {".svg", ".txt"}:
                result.attachment(path, "frozen holdout")
    photos = splits / "photo-test"
    if photos.exists():
        if manifest(photos) != (splits / "photo-test.sha256").read_bytes():
            raise ValueError("Cannot fingerprint an unverified photo holdout.")
        for photo in (photos / "files").rglob("*"):
            if photo.suffix.lower() in RASTER_FORMATS:
                result.attachment(photo, "photo-test")
    for row in read_json(root / "evals/photo_bank.json"):
        if row["partition"] == "test":
            result.identifiers[row["source_id"].casefold()] = "frozen photo bank"


def build_fingerprints(root: Path = ROOT) -> Fingerprints:
    result = Fingerprints()
    claims, policies = official_inputs()
    for case in load_cases(MANIFEST):
        claim, policy, sources, estimate = case_input(case, claims, policies)
        result.claim(claim, case["id"])
        result.identifiers[policy["policy_id"].casefold()] = case["id"]
        if estimate:
            result.passage(estimate, case["id"])
        for path in sources:
            result.attachment(path, case["id"])
    with TemporaryDirectory(prefix="vericlaim-leakage-") as temp:
        frozen_fingerprints(root, result, Path(temp))
    return result


def string_values(value) -> Iterator[str]:
    if isinstance(value, str):
        yield value
        if value.lstrip().startswith(("{", "[")):
            try:
                nested = json.loads(value)
            except (ValueError, RecursionError):
                return
            yield from string_values(nested)
    elif isinstance(value, dict):
        for key, item in value.items():
            yield key
            yield from string_values(item)
    elif isinstance(value, list):
        for item in value:
            yield from string_values(item)


def source_text(path: Path) -> Iterator[str]:
    text = path.read_text(encoding="utf-8")
    yield text
    if path.suffix == ".py":
        for node in ast.walk(ast.parse(text)):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                yield from string_values(node.value)
    elif path.suffix in {".json", ".jsonl"}:
        values = [json.loads(row) for row in text.splitlines() if row.strip()] if path.suffix == ".jsonl" else [json.loads(text)]
        for value in values:
            yield from string_values(value)


def find_leaks(text: str, fingerprints: Fingerprints) -> set[tuple[str, str]]:
    normalized = normalize(text)
    found = {("identifier", fingerprints.identifiers[value]) for value in INPUT_ID.findall(normalized)
             if value in fingerprints.identifiers}
    found.update(("passage", source) for passage, source in fingerprints.passages.items() if passage in normalized)
    payloads = set(DATA_URI.findall(text))
    if BARE_BASE64.fullmatch(text.strip()):
        payloads.add(text.strip())
    for payload in payloads:
        try:
            digest = hashlib.sha256(base64.b64decode(payload, validate=True)).hexdigest()
        except (ValueError, binascii.Error):
            continue
        if digest in fingerprints.digests:
            found.add(("attachment", fingerprints.digests[digest]))
    return found


def prompt_surfaces(root: Path) -> Iterator[tuple[str, str]]:
    for folder in (root / "src", root / "prompts"):
        for path in sorted(folder.rglob("*")):
            if path.is_file() and path.suffix in PROMPT_SUFFIXES:
                for text in source_text(path):
                    yield path.relative_to(root).as_posix(), text

    judge = root / "evals/judges"
    # The benchmark rows are evaluation data. Only the examples selected for actual
    # use in the judge prompt should be checked as examples.
    from evals.judges.calibration import reviewed_cases, training_examples

    for path in sorted(judge.rglob("*")):
        if path.is_file() and path.suffix in PROMPT_SUFFIXES and path.name not in {
            "README.md", "decisions.md", "pairs.jsonl", "labels.jsonl", "splits.json",
        }:
            for text in source_text(path):
                yield path.relative_to(root).as_posix(), text
    pairs, labels = ([json.loads(row) for row in (judge / name).read_text(encoding="utf-8").splitlines() if row.strip()]
                     for name in ("pairs.jsonl", "labels.jsonl"))
    train, _ = reviewed_cases(pairs, read_json(judge / "splits.json"), labels)
    for example in training_examples(train):
        for text in string_values(example):
            yield "citation judge few-shot examples", text


def scan_repository(root: Path, fingerprints: Fingerprints) -> list[tuple[str, str, str]]:
    return sorted({(path, kind, source) for path, text in prompt_surfaces(root)
                   for kind, source in find_leaks(text, fingerprints)})
