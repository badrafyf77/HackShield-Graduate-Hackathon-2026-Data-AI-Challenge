"""Integrity rules: no regex extraction, no label access, and a blind arbiter that needs only the saved store."""

import ast
import json
import shutil
from pathlib import Path

import pytest
from jsonschema import Draft202012Validator

from vericlaim.agents.arbiter import BlindArbiter, Ground, Judgment
from vericlaim.agents.document import extract_demo_estimate
from vericlaim.graph import PipelineState, build_graph
from vericlaim.intake import load_submissions
from vericlaim.retrieval import ClauseIndex, read_clauses
from vericlaim.routing import decide
from vericlaim.schemas import EvidenceStore

ROOT = Path(__file__).resolve().parents[1]
SOURCES = sorted((ROOT / "src").rglob("*.py"))
SCHEMA = ROOT / "contracts/evidence-store.schema.json"


def _imports(path: Path) -> set[str]:
    modules = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            modules.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            modules.add(node.module)
    return {module.split(".")[0] for module in modules}


@pytest.mark.parametrize("path", SOURCES, ids=lambda path: path.relative_to(ROOT).as_posix())
def test_source_uses_no_regex_and_no_evaluation_code(path):
    assert not _imports(path) & {"re", "regex", "evals"}


@pytest.mark.parametrize("path", SOURCES, ids=lambda path: path.relative_to(ROOT).as_posix())
def test_source_never_names_label_files(path):
    text = path.read_text(encoding="utf-8")
    assert not any(name in text for name in ("expected-results", "expected-evidence-store", "labels.json", "evals/"))


def _arbiter() -> BlindArbiter:
    """A deterministic stand-in for the LLM key: it reads only the serialized store."""
    def predict(serialized, _feedback):
        store = EvidenceStore.model_validate_json(serialized)
        decision = decide(store)
        index = {item.attributes.get("clause_id"): item for item in store.evidences}
        grounds = [Ground(citation=clause, quote=index[clause].claim, assertion=index[clause].claim)
                   for clause in decision.citations if clause in index]
        return Judgment(decision=decision.decision, confidence=0.9, grounds=grounds)
    return BlindArbiter(predict)


def test_blind_arbiter_reaches_the_same_decision_with_the_raw_files_deleted(tmp_path):
    data = shutil.copytree(ROOT / "data", tmp_path / "data", ignore=shutil.ignore_patterns("raw"))
    batch = data / "synthetic-dataset"
    graph = build_graph(extract_demo_estimate, ClauseIndex(read_clauses(batch / "contracts/auto-policy-synthetic.md", data)),
                        Draft202012Validator(json.loads(SCHEMA.read_text(encoding="utf-8"))), arbitrate_store=_arbiter())
    saved = {}
    for submission in load_submissions(batch, data):
        state = PipelineState.model_validate(graph.invoke({"submission": submission}))
        saved[state.decision.claim_id] = (state.store.model_dump_json(), state.decision)
    shutil.rmtree(data)

    for claim_id, (store_json, decision) in saved.items():
        store = EvidenceStore.model_validate_json(store_json)
        replayed = decide(store)
        if replayed.route == "automatic":
            judgment = _arbiter()(store).judgment
            assert judgment is not None and judgment.decision == replayed.decision
            replayed = replayed.model_copy(update={"confidence": round(replayed.confidence * judgment.confidence, 4)})
        assert replayed == decision, claim_id
