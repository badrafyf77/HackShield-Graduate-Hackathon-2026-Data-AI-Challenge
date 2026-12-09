"""Run VeriClaim on a standalone claim or batch."""

import argparse
import json
import os
from pathlib import Path
from tempfile import mkdtemp

import dspy
from dotenv import load_dotenv
from jsonschema import Draft202012Validator
from jsonschema.exceptions import SchemaError

from vericlaim.agents.document import DSPyEstimateExtractor, extract_demo_estimate
from vericlaim.graph import PipelineState, build_graph
from vericlaim.intake import load_submissions
from vericlaim.routing import read_clauses

DEFAULT_LLM_MODEL = "openai/gpt-6-luna"


def _save_result(path: Path, state: PipelineState) -> None:
    path.mkdir()
    if state.store:
        (path / "evidence-store.json").write_text(state.store.model_dump_json(indent=2) + "\n", encoding="utf-8")
    trace = "".join(event.model_dump_json(exclude_none=True) + "\n" for event in state.trace)
    (path / "trace.jsonl").write_text(trace, encoding="utf-8")
    (path / "decision.json").write_text(state.decision.model_dump_json(indent=2) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="Claim file, batch file, or directory containing it.")
    parser.add_argument("--dataset-root", type=Path, default=Path("data"), help="Allowed root for claim and attachment files.")
    parser.add_argument("--contract", type=Path, help="Markdown policy contract with Clause C-xx sections.")
    parser.add_argument("--schema", type=Path, default=Path("contracts/evidence-store.schema.json"))
    parser.add_argument("--output", type=Path, default=Path("results"), help="Parent directory for run artifacts.")
    parser.add_argument("--mode", choices=("offline", "api"), default="offline", help="Document extraction backend.")
    args = parser.parse_args(argv)

    root = args.dataset_root.resolve()
    contract = (args.contract or root / "synthetic-dataset/contracts/auto-policy-synthetic.md").resolve()
    try:
        clauses = read_clauses(contract, root)
        schema = json.loads(args.schema.read_text(encoding="utf-8"))
        Draft202012Validator.check_schema(schema)
    except (OSError, UnicodeError, ValueError, SchemaError) as error:
        parser.error(f"Unable to load the contract or EvidenceStore schema: {error}")

    extract = extract_demo_estimate
    if args.mode == "api":
        load_dotenv()
        configured_model = os.environ.get("LLM_MODEL", "").strip()
        model = configured_model or DEFAULT_LLM_MODEL
        uses_openai = model.startswith("openai/")
        key_name = "OPENAI_API_KEY" if uses_openai else "LLM_API_KEY"
        key = os.environ.get(key_name, "").strip()
        if not key and configured_model and uses_openai:
            key = os.environ.get("LLM_API_KEY", "").strip()
        if not key:
            parser.error(f"API mode needs {key_name} in your local .env or environment.")
        try:
            lm = dspy.LM(
                model, model_type="responses" if uses_openai else "auto",
                api_key=key, cache=False, timeout=30, num_retries=2,
            )
        except (ValueError, TypeError, ImportError):
            parser.error("The configured DSPy model is invalid or its provider adapter is unavailable.")
        extract = DSPyEstimateExtractor(lm)

    graph = build_graph(extract, clauses, Draft202012Validator(schema))
    args.output.mkdir(parents=True, exist_ok=True)
    run_dir = Path(mkdtemp(prefix="run-", dir=args.output))
    for index, submission in enumerate(load_submissions(args.input, root), start=1):
        state = PipelineState.model_validate(graph.invoke({"submission": submission}))
        path = run_dir / state.decision.claim_id
        if path.exists():
            path = run_dir / f"{index}-{state.decision.claim_id}"
            while path.exists():
                path = path.with_name(f"duplicate-{path.name}")
        _save_result(path, state)
        print(f"{state.decision.claim_id}  {state.decision.route}  {path}")
    return 0
