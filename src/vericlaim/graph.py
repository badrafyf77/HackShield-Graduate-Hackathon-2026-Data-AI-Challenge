"""Static VeriClaim workflow with a checkpointed human review path."""

from collections.abc import Callable
from dataclasses import replace
from operator import add
from time import perf_counter
from typing import Annotated, Any

from jsonschema import Draft202012Validator
from dspy.utils.usage_tracker import track_usage
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt
from pydantic import BaseModel, Field

from vericlaim.agents.arbiter import BlindArbiter, citation_index
from vericlaim.agents.consistency import VisualAudit
from vericlaim.agents.document import EstimateExtractor, analyze_documents
from vericlaim.agents.form import classify_incident, form_evidence
from vericlaim.agents.image_input import image_attachment_evidence
from vericlaim.agents.letter import LetterWriter, draft_letter
from vericlaim.intake import ClaimSubmission, NormalizedClaim, intake_error_message, normalize_claim
from vericlaim.retrieval import ClauseIndex
from vericlaim.review import ReviewEvidence, ReviewResponse, apply_review
from vericlaim.routing import Assessment, assess, changed_automatic_clauses, choose_decision
from vericlaim.schemas import AgentOutput, ClaimState, ConsistencyAssessment, Decision, ErrorState, Evidence, EvidenceStore, FraudAssessment


class TraceEvent(BaseModel):
    node: str
    duration_ms: float
    errors: list[ErrorState] = Field(default_factory=list)
    evidence_ids: list[str] = Field(default_factory=list)
    detail: str | None = None
    attempts: int | None = None
    usage: dict[str, Any] = Field(default_factory=dict)


class PipelineState(ClaimState):
    submission: ClaimSubmission
    claim: NormalizedClaim | None = None
    incident_type: str = "unknown"
    assessment: Assessment | None = None
    store: EvidenceStore | None = None
    review_evidence: ReviewEvidence | None = None
    review_response: ReviewResponse | None = None
    letter_text: str | None = None
    trace: Annotated[list[TraceEvent], add] = Field(default_factory=list)


Updates = dict[str, Any]
FraudScorer = Callable[[NormalizedClaim, list[Evidence]], FraudAssessment | None]


def _traced(node: Callable[[PipelineState], Updates]):
    def run(state: PipelineState) -> Updates:
        start = perf_counter()
        with track_usage() as usage:
            updates = node(state)
        event = TraceEvent(
            node=node.__name__, duration_ms=round((perf_counter() - start) * 1000, 3),
            errors=updates.get("errors", []),
            evidence_ids=[item.evidence_id for item in updates.get("evidences", [])],
            detail=updates.pop("trace_detail", None),
            attempts=updates.pop("trace_attempts", None),
            usage=usage.get_total_tokens(),
        )
        return {**updates, "trace": [event]}
    return run


def build_graph(
    extract_estimate: EstimateExtractor,
    contract_index: ClauseIndex,
    evidence_validator: Draft202012Validator,
    *,
    analyze_images: Callable[[NormalizedClaim], AgentOutput] = image_attachment_evidence,
    score_fraud: FraudScorer | None = None,
    audit_visual: VisualAudit | None = None,
    arbitrate_store: BlindArbiter | None = None,
    write_letter: LetterWriter = draft_letter,
    checkpointer: BaseCheckpointSaver | None = None,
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
        visual_issue = audit_visual(state.evidences) if audit_visual else None
        if visual_issue:
            original = assessment.consistency
            consistency = ConsistencyAssessment(
                status="inconsistent" if original.status == "inconsistent" else "ambiguous",
                issues=[*original.issues, visual_issue],
            )
            assessment = replace(assessment, consistency=consistency)
        detail = None
        if score_fraud and assessment.fraud and not assessment.exclusion:
            try:
                scored = score_fraud(state.claim, state.evidences)
            except (OSError, ValueError, TimeoutError):
                scored = None
                detail = "Fraud model unavailable. Used the rule-based assessment."
            if scored:
                assessment = replace(assessment, fraud=scored)
        return {"assessment": assessment, "fraud": assessment.fraud, "consistency": assessment.consistency,
                "trace_detail": detail}

    def route(state: PipelineState) -> Updates:
        if state.claim is None:
            decision = Decision(
                claim_id=state.submission.claim_id, decision="undetermined", route="human_review",
                fraud_score=None, citations=[], confidence=0, explanation="Claim input could not be validated.",
            )
            return {"decision": decision, "trace_detail": decision.explanation}
        requires_review = ErrorState.EXTRACTION_FAILED in state.errors or ErrorState.LOW_QUALITY in state.errors
        decision = choose_decision(state.claim, state.incident_type, state.assessment, extraction_failed=requires_review)
        return {"decision": decision, "trace_detail": decision.explanation}

    def contract(state: PipelineState) -> Updates:
        required = [citation for citation in state.decision.citations if citation.startswith("C-")]
        query = f"{state.incident_type} {state.claim.incident.description}\n{state.decision.explanation}"
        clauses = contract_index.retrieve(query, required)
        changed = changed_automatic_clauses(state.decision, clauses)
        if changed:
            explanation = "The cited policy wording differs from the automatic rule and requires review."
            decision = state.decision.model_copy(update={
                "route": "human_review", "decision": "undetermined", "confidence": 0,
                "eligible_amount_eur": None, "citations": changed, "explanation": explanation,
            })
            return {"evidences": clauses, "decision": decision, "errors": [ErrorState.CITATION_INVALID],
                    "trace_detail": explanation}
        return {"evidences": clauses}

    def evidence_gate(state: PipelineState) -> Updates:
        decision = state.decision
        evidence_ids = {item.evidence_id for item in state.evidences}
        citation_ids = citation_index(state.evidences)
        if not set(decision.citations) <= citation_ids.keys():
            return _reject_decision(decision, ErrorState.CITATION_INVALID, "A required citation could not be verified.")
        if len(evidence_ids) != len(state.evidences):
            return _reject_decision(decision, ErrorState.EXTRACTION_FAILED, "The evidence contains duplicate identifiers.")

        if state.fraud is None or decision.fraud_score is None:
            if state.consistency is not None and decision.needs_human_review:
                return {"review_evidence": ReviewEvidence(
                    claim_id=decision.claim_id, evidences=state.evidences, consistency=state.consistency,
                )}
            return {}
        store = EvidenceStore(
            claim_id=decision.claim_id, domain="auto", evidences=state.evidences,
            fraud=state.fraud, consistency=state.consistency,
        )
        if not evidence_validator.is_valid(store.model_dump(mode="json")):
            return _reject_decision(decision, ErrorState.EXTRACTION_FAILED, "The EvidenceStore did not pass the organizer schema.")
        return {"store": store}

    def arbitrate(state: PipelineState) -> Updates:
        decision = state.decision
        if not arbitrate_store or state.store is None or decision.route != "automatic":
            return {}
        result = arbitrate_store(state.store)
        if result.judgment is None:
            return {**_reject_decision(decision, ErrorState.CITATION_INVALID, "The arbiter could not verify its citations."),
                    "trace_detail": " ".join(("The arbiter could not verify its citations.", *result.problems)),
                    "trace_attempts": result.attempts}
        if result.judgment.decision != decision.decision or result.judgment.confidence < 0.75:
            return {**_reject_decision(decision, ErrorState.NEEDS_HUMAN_REVIEW, "The arbiter did not confirm the coverage decision."),
                    "trace_attempts": result.attempts}
        return {"decision": decision.model_copy(update={"confidence": result.judgment.confidence}),
                "trace_attempts": result.attempts}

    def review_gate(state: PipelineState) -> Updates:
        if state.decision.needs_human_review and ErrorState.NEEDS_HUMAN_REVIEW not in state.errors:
            return {"errors": [ErrorState.NEEDS_HUMAN_REVIEW]}
        return {}

    def review(state: PipelineState) -> Updates:
        response = ReviewResponse.model_validate(interrupt({"decision": state.decision.model_dump(mode="json")}))
        deductible = state.claim.policy.deductible_eur if state.claim else 0
        return {"review_response": response, "decision": apply_review(state.decision, response, state.assessment, deductible)}

    def letter(state: PipelineState) -> Updates:
        return {"letter_text": write_letter(state.decision)}

    graph = StateGraph(PipelineState)
    for node in (intake, classify, form, document, image, consistency_and_fraud, route, contract,
                 evidence_gate, arbitrate, review_gate, review, letter):
        graph.add_node(node.__name__, _traced(node))
    graph.add_edge(START, "intake")
    graph.add_conditional_edges("intake", lambda state: "route" if state.claim is None else "classify", ["route", "classify"])
    for specialist in ("form", "document", "image"):
        graph.add_edge("classify", specialist)
    graph.add_edge(["form", "document", "image"], "consistency_and_fraud")
    graph.add_edge("consistency_and_fraud", "route")
    graph.add_conditional_edges("route", lambda state: "contract" if state.claim else "evidence_gate", ["contract", "evidence_gate"])
    graph.add_edge("contract", "evidence_gate")
    graph.add_edge("evidence_gate", "arbitrate")
    graph.add_edge("arbitrate", "review_gate")
    graph.add_conditional_edges("review_gate", lambda state: "review" if checkpointer and state.decision.needs_human_review else "letter",
                                ["review", "letter"])
    graph.add_edge("review", "letter")
    graph.add_edge("letter", END)
    return graph.compile(checkpointer=checkpointer)


def _reject_decision(decision: Decision, error: ErrorState, reason: str) -> Updates:
    replacement = Decision(
        claim_id=decision.claim_id, decision="undetermined", route="human_review", fraud_score=None,
        citations=[], confidence=0, explanation=reason,
    )
    return {"decision": replacement, "errors": [error], "trace_detail": reason}
