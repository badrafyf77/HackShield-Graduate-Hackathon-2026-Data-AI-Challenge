import json
import subprocess
import sys
from pathlib import Path

import pytest
from dspy.utils import DummyLM

from vericlaim.agents.document import DSPyEstimateExtractor, analyze_documents, extract_demo_estimate
from vericlaim.intake import load_submissions, normalize_claim

ROOT = Path(__file__).resolve().parents[1]
GENERATOR = ROOT / "evals/generator/generate.py"


def _read(directory, name):
    return json.loads((directory / f"{name}.json").read_text(encoding="utf-8"))


def _files(root):
    return {path.relative_to(root): path.read_bytes() for path in root.rglob("*") if path.is_file()}


def test_dev_and_perturb_generation_is_deterministic_and_blind(tmp_path):
    args = [sys.executable, str(GENERATOR), "dev", "perturb", "--output", str(tmp_path)]
    subprocess.run(args, check=True, capture_output=True)
    first = _files(tmp_path)
    subprocess.run(args, check=True, capture_output=True)
    assert _files(tmp_path) == first
    dev, perturb = tmp_path / "dev", tmp_path / "perturb"
    assert len(_read(dev, "claims")) == 60
    assert len(_read(perturb, "claims")) == 40
    dev_ids = {claim["claim_id"] for claim in _read(dev, "claims")}
    perturb_ids = {claim["claim_id"] for claim in _read(perturb, "claims")}
    assert len(dev_ids | perturb_ids) == 100
    for split in (dev, perturb):
        claims = _read(split, "claims")
        labels = _read(split, "labels")
        assert {claim["claim_id"] for claim in claims} == {label["claim_id"] for label in labels}
        assert all("scenario_id" not in claim and "route" not in claim for claim in claims)
        assert all((split / name).is_file() for claim in claims for name in claim["attachments"])
    assert any(label.get("evaluation_fixture") == "estimate_timeout" for label in _read(perturb, "labels"))


@pytest.mark.parametrize("use_dspy", [False, True], ids=["offline", "dspy-fake"])
def test_all_present_dev_estimates_extract_to_generated_values(tmp_path, use_dspy):
    subprocess.run([sys.executable, str(GENERATOR), "dev", "--output", str(tmp_path)], check=True, capture_output=True)
    dev = tmp_path / "dev"
    labels = {label["claim_id"]: label for label in _read(dev, "labels")}
    checked = 0
    for submission in load_submissions(dev, dev):
        label = labels[submission.claim_id]
        if "estimate" not in label or label.get("error_state") == "invalid_input":
            continue
        claim = normalize_claim(submission)
        extractor = extract_demo_estimate
        if use_dspy:
            (attachment,) = [item for item in claim.attachments if item.kind == "pdf"]
            fields = extract_demo_estimate(attachment.path.read_text(encoding="utf-8"))
            extractor = DSPyEstimateExtractor(DummyLM([{"estimate": fields.model_dump()}]))
        result = analyze_documents(claim.attachments, extractor)
        assert result.errors == []
        facts = {item.evidence_id: item.attributes for item in result.evidences}
        expected = label["estimate"]
        assert facts["ev-pdf-estimate-amount"]["amount_eur"] == expected["amount_eur"]
        assert facts["ev-pdf-estimate-date"]["estimate_date"] == expected["estimate_date"]
        checked += 1
    assert checked == 52
