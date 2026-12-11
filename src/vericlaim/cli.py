"""Run VeriClaim on a standalone claim or batch."""

import argparse
import json
import os
import sqlite3
from contextlib import ExitStack, closing
from functools import partial
from pathlib import Path
from tempfile import mkdtemp
from uuid import uuid4

import dspy
from dotenv import load_dotenv
from jsonschema import Draft202012Validator
from jsonschema.exceptions import SchemaError
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import Command
from pydantic import ValidationError

from vericlaim.agents.arbiter import dspy_arbiter
from vericlaim.agents.document import DSPyEstimateExtractor, extract_demo_estimate
from vericlaim.agents.image_input import image_attachment_evidence
from vericlaim.agents.letter import draft_letter, dspy_letter_writer
from vericlaim.agents.vision import dspy_damage_describer
from vericlaim.graph import PipelineState, TraceEvent, build_graph
from vericlaim.intake import ClaimSubmission, NormalizedClaim, load_submissions
from vericlaim.local_models import LocalPolicyModels
from vericlaim.models.calibrated_severity import CalibratedSeverity
from vericlaim.retrieval import ClauseIndex, read_clauses
from vericlaim.review import ReviewResponse
from vericlaim.schemas import (ConsistencyAssessment, Decision, ErrorState, Evidence, EvidenceStore, Finding,
                               FraudAssessment, FraudContribution)

# Exact model id. OpenAI publishes no dated gpt-6-luna snapshot for this account (checked 2026-12-10: the dated
# id returns model_not_found), so the served model id is written to every trace to catch a silent change.
DEFAULT_LLM_MODEL = "openai/gpt-6-luna"


def floating_alias(model: str) -> bool:
    return "latest" in model.casefold() or model.casefold().endswith(("-preview", ":free"))


def _save_result(path: Path, state: PipelineState, *, pending_thread: str | None = None) -> None:
    path.mkdir()
    for index, png in state.image_pngs.items():
        (path / f"image-{index}.png").write_bytes(png)
    (path / "evidence-store.json").write_text(state.store.model_dump_json(indent=2) + "\n", encoding="utf-8")
    trace = "".join(event.model_dump_json(exclude_none=True) + "\n" for event in state.trace)
    (path / "trace.jsonl").write_text(trace, encoding="utf-8")
    if pending_thread:
        (path / "review-pending.json").write_text(json.dumps({"thread_id": pending_thread}) + "\n", encoding="utf-8")
    if state.review_response:
        (path / "review.json").write_text(state.review_response.model_dump_json(indent=2) + "\n", encoding="utf-8")
    if state.letter_text:
        (path / "letter.md").write_text(state.letter_text, encoding="utf-8")
    (path / "decision.json").write_text(state.decision.model_dump_json(indent=2) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, nargs="?", help="Claim file, batch file, or directory containing it.")
    parser.add_argument("--dataset-root", type=Path, default=Path("data"), help="Allowed root for claim and attachment files.")
    parser.add_argument("--contract", type=Path, help="Markdown policy contract with Clause C-xx sections.")
    parser.add_argument("--schema", type=Path, default=Path("contracts/evidence-store.schema.json"))
    parser.add_argument("--output", type=Path, default=Path("results"), help="Parent directory for run artifacts.")
    parser.add_argument("--mode", choices=("offline", "api"), default="offline", help="Document extraction backend.")
    parser.add_argument("--llm-agents", action="store_true", help="Enable vision, model-assisted arbitration, and letters in API mode.")
    parser.add_argument("--severity-model", type=Path,
                        help="Directory containing the calibrated photo model's best.pt and calibration.json.")
    parser.add_argument("--local-models", action="store_true", help="Enable locally hosted embedding, reranking, and citation models.")
    parser.add_argument("--review-db", type=Path, help="SQLite checkpoint file for pausing and resuming reviews.")
    parser.add_argument("--resume", metavar="THREAD_ID", help="Resume an interrupted review from --review-db.")
    parser.add_argument("--review-decision", choices=("covered", "not_covered", "undetermined"))
    parser.add_argument("--review-note", help="Internal explanation for the reviewer decision.")
    args = parser.parse_args(argv)
    if bool(args.input) == bool(args.resume):
        parser.error("Provide a claim input or a --resume thread ID.")
    if args.llm_agents and args.mode != "api":
        parser.error("--llm-agents requires --mode api.")
    if args.severity_model and not args.llm_agents:
        parser.error("--severity-model requires --llm-agents.")
    response = None
    if args.resume:
        if not args.review_db or not args.review_db.is_file():
            parser.error("Resuming requires the existing --review-db checkpoint file.")
        try:
            response = ReviewResponse.model_validate({"decision": args.review_decision, "note": args.review_note})
        except ValidationError:
            parser.error("Resuming requires --review-decision and a non-empty --review-note of at most 2000 characters.")

    root = args.dataset_root.resolve()
    contract = (args.contract or root / "synthetic-dataset/contracts/auto-policy-synthetic.md").resolve()
    try:
        clauses = read_clauses(contract, root)
        schema = json.loads(args.schema.read_text(encoding="utf-8"))
        Draft202012Validator.check_schema(schema)
    except (OSError, UnicodeError, ValueError, SchemaError) as error:
        parser.error(f"Unable to load the contract or EvidenceStore schema: {error}")

    extract = extract_demo_estimate
    estimate_severity = None
    lm = None
    if args.mode == "api":
        load_dotenv()
        configured_severity_dir = os.environ.get("VERICLAIM_SEVERITY_MODEL", "").strip()
        severity_dir = args.severity_model or (Path(configured_severity_dir)
                                               if configured_severity_dir and args.llm_agents else None)
        try:
            estimate_severity = CalibratedSeverity(severity_dir) if severity_dir else None
        except (OSError, ValueError):
            parser.error("Unable to load the calibrated severity model or verify its checkpoint hashes.")
        configured_model = os.environ.get("LLM_MODEL", "").strip()
        model = configured_model or DEFAULT_LLM_MODEL
        if floating_alias(model):
            parser.error(f"LLM_MODEL {model!r} is a floating alias. Pin an exact model id.")
        uses_openai = model.startswith("openai/")
        key_name = "OPENAI_API_KEY" if uses_openai else "LLM_API_KEY"
        key = os.environ.get(key_name, "").strip()
        if not key and configured_model and uses_openai:
            key = os.environ.get("LLM_API_KEY", "").strip()
        # Optional self-hosted OpenAI-compatible server (e.g. DeepSeek on a Modal endpoint): chat API at
        # LLM_API_BASE. Modal proxy auth is "Authorization: Bearer <token id>.<token secret>", i.e. the API key.
        api_base = os.environ.get("LLM_API_BASE", "").strip()
        # Reasoning models (e.g. DeepSeek V4.1 Flash) think before answering and can spend the whole token budget
        # on thinking, leaving DSPy an empty answer. The chat template's "thinking" switch turns it off (measured:
        # 2 s / ~160 tokens instead of 9 s / ~1200). Only DSPy's LiteLLM engine forwards it: install the selfhosted extra.
        endpoint = {"api_base": api_base, "extra_body": {"chat_template_kwargs": {"thinking": False}}} if api_base else {}
        proxy_id, proxy_secret = (os.environ.get(var, "").strip() for var in ("MODAL_PROXY_KEY", "MODAL_PROXY_SECRET"))
        if api_base and proxy_id and proxy_secret:
            key = f"{proxy_id}.{proxy_secret}"
        if not key:
            parser.error(f"API mode needs {key_name} in your local .env or environment.")
        try:
            lm = dspy.LM(
                model, model_type="chat" if api_base else ("responses" if uses_openai else "auto"),
                api_key=key, cache=False, timeout=120 if api_base else 30, max_tokens=4096 if api_base else 1024, num_retries=1,
                **({"reasoning_effort": "low"} if model.startswith("openai/gpt-6") else {}),
                **endpoint,
            )
        except (ValueError, TypeError, ImportError):
            parser.error("The configured DSPy model is invalid or its provider adapter is unavailable.")
        extract = DSPyEstimateExtractor(lm)

    use_agents = args.llm_agents and lm is not None
    try:
        local_models = LocalPolicyModels() if args.local_models else None
        index = ClauseIndex(clauses, embed=local_models.embed if local_models else None,
                            rerank=local_models.rerank if local_models else None)
    except ImportError:
        parser.error("Local models need the local-models extra. Install it with uv sync --extra local-models.")
    except (OSError, RuntimeError, ValueError):
        parser.error("The local policy retrieval models could not be loaded.")
    with ExitStack() as stack:
        checkpointer = None
        if args.review_db:
            args.review_db.parent.mkdir(parents=True, exist_ok=True)
            conn = stack.enter_context(closing(sqlite3.connect(args.review_db, check_same_thread=False)))
            types = (ClaimSubmission, NormalizedClaim, TraceEvent, Decision, Evidence, EvidenceStore, ErrorState,
                     FraudAssessment, FraudContribution, ConsistencyAssessment, Finding, ReviewResponse)
            serde = JsonPlusSerializer(allowed_msgpack_modules=[(cls.__module__, cls.__name__) for cls in types])
            checkpointer = SqliteSaver(conn, serde=serde)
        graph = build_graph(
            extract, index, Draft202012Validator(schema), checkpointer=checkpointer,
            arbitrate_store=dspy_arbiter(lm, support=local_models.supports if local_models else None) if use_agents else None,
            analyze_images=partial(image_attachment_evidence, describe=dspy_damage_describer(lm) if use_agents else None,
                                   estimate_severity=estimate_severity),
            write_letter=dspy_letter_writer(lm) if use_agents else draft_letter,
        )
        args.output.mkdir(parents=True, exist_ok=True)
        if response:
            config = {"configurable": {"thread_id": args.resume}}
            if "review" not in graph.get_state(config).next:
                parser.error("The thread has no pending review.")
            result = graph.invoke(Command(resume=response.model_dump(mode="json")), config)
            state = PipelineState.model_validate(result)
            run_dir = Path(mkdtemp(prefix="run-", dir=args.output))
            _save_result(run_dir / state.decision.claim_id, state)
            print(f"{state.decision.claim_id}  review completed  {run_dir / state.decision.claim_id}")
            return 0
        run_dir = Path(mkdtemp(prefix="run-", dir=args.output))
        for index, submission in enumerate(load_submissions(args.input, root), start=1):
            thread_id = uuid4().hex if checkpointer else None
            config = {"configurable": {"thread_id": thread_id}} if thread_id else None
            result = graph.invoke({"submission": submission}, config)
            state = PipelineState.model_validate(result)
            path = run_dir / state.decision.claim_id
            if path.exists():
                path = run_dir / f"{index}-{state.decision.claim_id}"
                while path.exists():
                    path = path.with_name(f"duplicate-{path.name}")
            pending_thread = thread_id if result.get("__interrupt__") else None
            _save_result(path, state, pending_thread=pending_thread)
            print(f"{state.decision.claim_id}  {state.decision.route}  {path}")
            if pending_thread:
                print(f"Pending review thread {pending_thread}")
    return 0
