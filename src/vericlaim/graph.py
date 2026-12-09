"""Static LangGraph pipeline for the Day 1 claim walkthrough."""

from collections.abc import Callable
from operator import add
from time import perf_counter
from typing import Annotated, Any

from jsonschema import Draft202012Validator
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

from vericlaim.agents.document import EstimateExtractor, analyze_documents
from vericlaim.agents.form import classify_incident, form_evidence, image_attachment_evidence
from vericlaim.intake import ClaimSubmission, NormalizedClaim, intake_error_message, normalize_claim
from vericlaim.routing import Assessment, assess, choose_decision
from vericlaim.schemas import AgentOutput, ClaimState, Decision, ErrorState, Evidence, EvidenceStore


class TraceEvent(BaseModel):
    node: str
    duration_ms: float
    errors: list[ErrorState] = Field(default_factory=list)
    evidence_ids: list[str] = Field(default_factory=list)
    detail: str | None = None


class PipelineState(ClaimState):
    submission: ClaimSubmission
    claim: NormalizedClaim | None = None
    incident_type: str = "unknown"
    assessment: Assessment | None = None
    store: EvidenceStore | None = None
    trace: Annotated[list[TraceEvent], add] = Field(default_factory=list)


Updates = dict[str, Any]


def _traced(node: Callable[[PipelineState], Updates]):
    def run(state: PipelineState) -> Updates:
        start = perf_counter()
        updates = node(state)
        event = TraceEvent(
            node=node.__name__, duration_ms=round((perf_counter() - start) * 1000, 3),
            errors=updates.get("errors", []),
            evidence_ids=[item.evidence_id for item in updates.get("evidences", [])],
            detail=updates.pop("trace_detail", None),
        )
        return {**updates, "trace": [event]}
    return run


def build_graph(
    extract_estimate: EstimateExtractor,
    clauses: dict[str, Evidence],
    evidence_validator: Draft202012Validator,
    *,
    analyze_images: Callable[[NormalizedClaim], AgentOutput] = image_attachment_evidence,
):
    def intake(state: PipelineState) -> Updates:
        try:
            claim = normalize_claim(state.submission)
        except (OSError, UnicodeError, ValueError) as error:
            return {"errors": [ErrorState.INVALID_INPUT], "trace_detail": intake_error_message(error)}
        return {"claim": claim, "claim_id": claim.claim_id, "domain": "auto", "claim_dir": state.submission.source.parent}

    def classify(state: PipelineState) -> Updates:
        return {"incident_type": classify_incident(state.claim)}

    def form(state: PipelineState) -> Updates:
        output = form_evidence(state.claim, state.incident_type)
        return {"evidences": output.evidences, "errors": output.errors}

    def document(state: PipelineState) -> Updates:
        output = analyze_documents(state.claim.attachments, extract_estimate)
        return {"evidences": output.evidences, "errors": output.errors}

    def image(state: PipelineState) -> Updates:
        output = analyze_images(state.claim)
        return {"evidences": output.evidences, "errors": output.errors}

    def consistency_and_fraud(state: PipelineState) -> Updates:
        assessment = assess(state.claim, state.incident_type, state.evidences)
        return {"assessment": assessment, "fraud": assessment.fraud, "consistency": assessment.consistency}

    def route(state: PipelineState) -> Updates:
        if state.claim is None:
            decision = Decision(
                claim_id=state.submission.claim_id, decision="undetermined", route="human_review",
                fraud_score=None, citations=[], confidence=0, explanation="Claim input could not be validated.",
            )
            return {"decision": decision, "trace_detail": decision.explanation}
        requires_review = ErrorState.EXTRACTION_FAILED in state.errors or ErrorState.LOW_QUALITY in state.errors
        decision = choose_decision(state.claim, state.incident_type, state.assessment, extraction_failed=requires_review)
        referenced_clauses = [clauses[citation] for citation in decision.citations if citation in clauses]
        return {"decision": decision, "evidences": referenced_clauses, "trace_detail": decision.explanation}

    def evidence_gate(state: PipelineState) -> Updates:
        decision = state.decision
        evidence_ids = {item.evidence_id for item in state.evidences}
        citation_ids = evidence_ids | {
            str(item.attributes["clause_id"])
            for item in state.evidences if item.source_type == "contract" and "clause_id" in item.attributes
        }
        if not set(decision.citations) <= citation_ids:
            return _reject_decision(decision, ErrorState.CITATION_INVALID, "A required citation could not be verified.")
        if len(evidence_ids) != len(state.evidences):
            return _reject_decision(decision, ErrorState.EXTRACTION_FAILED, "The evidence contains duplicate identifiers.")

        updates = {"errors": [ErrorState.NEEDS_HUMAN_REVIEW] if decision.needs_human_review else []}
        if state.fraud is None or decision.fraud_score is None:
            return updates
        store = EvidenceStore(
            claim_id=decision.claim_id, domain="auto", evidences=state.evidences,
            fraud=state.fraud, consistency=state.consistency,
        )
        if not evidence_validator.is_valid(store.model_dump(mode="json")):
            return _reject_decision(decision, ErrorState.EXTRACTION_FAILED, "The EvidenceStore did not pass the organizer schema.")
        return {**updates, "store": store}

    graph = StateGraph(PipelineState)
    for node in (intake, classify, form, document, image, consistency_and_fraud, route, evidence_gate):
        graph.add_node(node.__name__, _traced(node))
    graph.add_edge(START, "intake")
    graph.add_conditional_edges("intake", lambda state: "route" if state.claim is None else "classify", ["route", "classify"])
    for specialist in ("form", "document", "image"):
        graph.add_edge("classify", specialist)
    graph.add_edge(["form", "document", "image"], "consistency_and_fraud")
    graph.add_edge("consistency_and_fraud", "route")
    graph.add_edge("route", "evidence_gate")
    graph.add_edge("evidence_gate", END)
    return graph.compile()


def _reject_decision(decision: Decision, error: ErrorState, reason: str) -> Updates:
    replacement = Decision(
        claim_id=decision.claim_id, decision="undetermined", route="human_review", fraud_score=None,
        citations=[], confidence=0, explanation=reason,
    )
    return {"decision": replacement, "errors": [error, ErrorState.NEEDS_HUMAN_REVIEW], "trace_detail": reason}
