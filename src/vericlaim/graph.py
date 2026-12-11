"""Static VeriClaim workflow with a checkpointed human review path."""

from collections.abc import Callable
from operator import add
from time import perf_counter
from typing import Annotated, Any

from jsonschema import Draft202012Validator
from dspy.utils.usage_tracker import track_usage
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt
from pydantic import BaseModel, Field, ValidationError

from vericlaim import tracing
from vericlaim.agents.arbiter import BlindArbiter
from vericlaim.agents.consistency import (DAMAGE_EVIDENCE_CHECK_ID, VisualAudit, audit_consistency,
                                         damage_evidence_gaps, missing_evidence, with_finding)
from vericlaim.agents.document import EstimateExtractor, analyze_documents
from vericlaim.agents.form import classify_incident, form_evidence
from vericlaim.agents.fraud import rules_fraud, score_fraud as default_score_fraud, unknown_fraud
from vericlaim.agents.image_input import ImageOutput, image_attachment_evidence
from vericlaim.agents.letter import LetterWriter, draft_letter
from vericlaim.config import CONFIDENCE_THRESHOLD
from vericlaim.guardrails import (RejectedOutput, citation_block, decision_wording_blocked, letter_wording_blocked,
                                  valid_decision_output, valid_letter_output)
from vericlaim.intake import ClaimSubmission, NormalizedClaim, intake_error_message, normalize_claim
from vericlaim.retrieval import ClauseIndex
from vericlaim.review import ReviewResponse, apply_review
from vericlaim.routing import decide, exclusion
from vericlaim.schemas import (AgentOutput, ClaimState, ConsistencyAssessment, Decision,
                               ErrorState, Evidence, EvidenceStore, FraudAssessment)

# One retrieval query per facet of the policy; the incident-dependent facets add the claim's own evidence.
# Rules may only cite clauses that one of these queries brought into the store.
CONTRACT_FACETS = {
    "coverage": "damage covered when the incident occurs between the policy effective dates",
    "exclusion": "excluded failure without an insured event",
    "evidence": "claimant must provide evidence of the damage; missing evidence requires review",
    "review": "contradictions between the declared date, damage description and repair estimate require review",
    "deductible": "deductible subtracted from the eligible repair amount",
}
INCIDENT_FACETS = {"coverage", "exclusion"}


class TraceEvent(BaseModel):
    node: str
    duration_ms: float
    errors: list[ErrorState] = Field(default_factory=list)
    evidence_ids: list[str] = Field(default_factory=list)
    detail: str | None = None
    attempts: int | None = None
    usage: dict[str, Any] = Field(default_factory=dict)
    cost_usd: float | None = None
    llm_calls: list[dict[str, Any]] = Field(default_factory=list)
    exceptions: list[dict[str, str]] = Field(default_factory=list)
    retrieved: list[dict[str, Any]] = Field(default_factory=list)


class PipelineState(ClaimState):
    submission: ClaimSubmission
    claim: NormalizedClaim | None = None
    incident_type: str = "unknown"
    store: EvidenceStore | None = None
    review_response: ReviewResponse | None = None
    letter_text: str | None = None
    image_pngs: dict[int, bytes] = Field(default_factory=dict)
    trace: Annotated[list[TraceEvent], add] = Field(default_factory=list)


Updates = dict[str, Any]
FraudScorer = Callable[[list[Evidence], ConsistencyAssessment], FraudAssessment]


def _traced(node: Callable[[PipelineState], Updates]):
    def run(state: PipelineState) -> Updates:
        start = perf_counter()
        with track_usage() as usage, tracing.collect() as log:
            updates = node(state)
        costs = [call["cost_usd"] for call in log["llm_calls"]]
        event = TraceEvent(
            node=node.__name__, duration_ms=round((perf_counter() - start) * 1000, 3),
            errors=updates.get("errors", []),
            evidence_ids=[item.evidence_id for item in updates.get("evidences", [])],
            detail=updates.pop("trace_detail", None),
            attempts=updates.pop("trace_attempts", None),
            usage=usage.get_total_tokens(),
            # None when a call has no price: unknown cost is not zero.
            cost_usd=None if None in costs else round(sum(costs), 6),
            llm_calls=log["llm_calls"], exceptions=log["exceptions"],
            retrieved=updates.pop("trace_retrieved", []),
        )
        return {**updates, "trace": [event]}
    return run


def build_graph(
    extract_estimate: EstimateExtractor,
    contract_index: ClauseIndex,
    evidence_validator: Draft202012Validator,
    *,
    analyze_images: Callable[[NormalizedClaim], AgentOutput] = image_attachment_evidence,
    assess_consistency: Callable[[list[Evidence]], ConsistencyAssessment] = audit_consistency,
    score_fraud: FraudScorer = default_score_fraud,
    audit_visual: VisualAudit | None = None,
    arbitrate_store: BlindArbiter | None = None,
    write_letter: LetterWriter = draft_letter,
    checkpointer: BaseCheckpointSaver | None = None,
):
    def intake(state: PipelineState) -> Updates:
        try:
            claim = normalize_claim(state.submission)
        except (OSError, UnicodeError, ValueError) as error:
            return _reject(state.submission.claim_id, ErrorState.INVALID_INPUT, intake_error_message(error))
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
        updates = {"evidences": output.evidences, "errors": output.errors}
        if isinstance(output, ImageOutput):
            updates.update(image_pngs=output.pngs, trace_detail=" ".join(output.details) or None)
        return updates

    def contract(state: PipelineState) -> Updates:
        items = {item.evidence_id: item for item in state.evidences}
        context = " ".join(items[key].claim for key in ("ev-form-incident-type", "ev-form-incident-description", "ev-pdf-damaged-parts")
                           if key in items)
        facets: dict[str, list[str]] = {}
        clauses: dict[str, Evidence] = {}
        retrieved = []
        for facet, wording in CONTRACT_FACETS.items():
            query = f"{wording}\n{context}" if facet in INCIDENT_FACETS else wording
            for rank, (clause_id, score) in enumerate(contract_index.ranked(query, limit=1), start=1):
                clause = contract_index.clauses[clause_id]
                clauses[clause.evidence_id] = clause
                facets.setdefault(clause.evidence_id, []).append(facet)
                retrieved.append({"facet": facet, "query": query, "rank": rank, "clause_id": clause_id, "score": score})
        return {"evidences": [clause.model_copy(update={"attributes": {**clause.attributes, "retrieved_for": facets[key]}})
                              for key, clause in clauses.items()], "trace_retrieved": retrieved}

    def consistency(state: PipelineState) -> Updates:
        assessment = assess_consistency(state.evidences)
        if audit_visual and (finding := audit_visual(state.evidences)):
            assessment = with_finding(assessment, finding)
        return {"consistency": assessment}

    def fraud(state: PipelineState) -> Updates:
        evidences, detail = state.evidences, None
        if exclusion(evidences):
            # Materiality: no money is paid, so findings stay logged in consistency but are not scored.
            assessment = FraudAssessment(score=0.0, signals=[], risk_level="low")
        elif missing_evidence(evidences):
            assessment = unknown_fraud("Risk signals were not scored because required damage evidence is missing or unusable.")
        else:
            try:
                assessment = score_fraud(evidences, state.consistency)
            except (OSError, ValueError, RuntimeError, TimeoutError, ImportError):
                tracing.record_exception("fraud scorer")
                assessment, detail = rules_fraud(evidences, state.consistency), "Risk model unavailable. Used the rule-based assessment."
        return {"fraud": assessment, "trace_detail": detail}

    def evidence_gate(state: PipelineState) -> Updates:
        claim_id = state.claim_id or state.submission.claim_id
        checks = []
        if state.claim and not exclusion(state.evidences):
            gaps, citations = damage_evidence_gaps(state.evidences)
            if gaps:
                checks.append(Evidence(
                    evidence_id=DAMAGE_EVIDENCE_CHECK_ID, source_type="form",
                    source_ref=f"{state.claim.source_ref}/attachments",
                    claim="Attachment verification found the following gaps. " + " ".join(gaps),
                    confidence=1.0, attributes={"check": "attachment_verification", "related_evidence_ids": citations},
                ))
        store = EvidenceStore(
            claim_id=claim_id, domain="auto", evidences=[*state.evidences, *checks],
            fraud=state.fraud or unknown_fraud("Risk signals were not scored because the claim input could not be validated."),
            consistency=state.consistency or ConsistencyAssessment(status="ambiguous", issues=[]),
        )
        if len({item.evidence_id for item in store.evidences}) != len(store.evidences):
            return {"store": store, **_reject(claim_id, ErrorState.EXTRACTION_FAILED, "The evidence contains duplicate identifiers.")}
        if not evidence_validator.is_valid(store.model_dump(mode="json")):
            return {"store": store, **_reject(claim_id, ErrorState.EXTRACTION_FAILED, "The EvidenceStore did not pass the organizer schema.")}
        return {"store": store, "evidences": checks}

    def arbitrate(state: PipelineState) -> Updates:
        if state.decision is not None:  # intake or the evidence gate already sent the claim to review
            return {}
        try:
            decision = decide(state.store)
        except ValidationError:
            return _reject(state.store.claim_id, ErrorState.OUTPUT_SCHEMA_INVALID,
                           "The decision format could not be verified.")
        if not isinstance(decision, Decision):
            return _reject(state.store.claim_id, ErrorState.OUTPUT_SCHEMA_INVALID,
                           "The decision format could not be verified.")
        if not arbitrate_store:
            return {"decision": decision, "trace_detail": decision.explanation}
        # Second key: runs on every route so traces show where the LLM and the rules disagree.
        result = arbitrate_store(state.store)
        judgment = result.judgment
        if decision.route != "automatic":
            # Already routed to a person: a disagreement is logged for that reviewer, never used to automate.
            if judgment is None:
                note = "The arbiter could not verify its citations."
            elif judgment.decision == decision.decision:
                note = f"The arbiter agreed ({judgment.decision}, confidence {judgment.confidence:g})."
            else:
                note = f"The arbiter disagreed: it judged {judgment.decision} (confidence {judgment.confidence:g})."
            return {"decision": decision, "trace_detail": f"{decision.explanation} {note}", "trace_attempts": result.attempts}
        if judgment and judgment.decision == decision.decision and judgment.confidence >= CONFIDENCE_THRESHOLD:
            return {"decision": decision.model_copy(update={"confidence": round(decision.confidence * judgment.confidence, 4)}),
                    "trace_detail": decision.explanation, "trace_attempts": result.attempts}
        error = ErrorState.NEEDS_HUMAN_REVIEW
        if judgment is None:
            error = result.error
            reason = ("The arbiter returned an invalid output format." if result.error == ErrorState.OUTPUT_SCHEMA_INVALID
                      else "The arbiter could not verify its citations.")
        elif judgment.decision != decision.decision:
            proposal = "rule-based exclusion" if decision.decision == "not_covered" else "rule-based coverage finding"
            reason = f"The arbiter did not confirm the {proposal}. It returned {judgment.decision}."
        else:
            reason = (f"The arbiter agreed with the rules at confidence {judgment.confidence}, "
                      f"below the required {CONFIDENCE_THRESHOLD}.")
        citations = decision.citations
        block = citation_block(decision, state.store.evidences)
        if block:
            citation_reason, citations = block
            reason = f"{reason} {citation_reason}"
        elif decision.decision == "not_covered":
            reason += f" The rules proposed an exclusion for this reason. {decision.explanation}"
        else:
            reason += (" The rules found a collision within the policy period and verified the estimate and deductible "
                       "under the cited policy terms.")
        rejected = _reject(decision.claim_id, error, reason, citations=citations)
        if block and error != ErrorState.CITATION_INVALID:
            rejected["errors"].append(ErrorState.CITATION_INVALID)
        return {**rejected, "trace_detail": " ".join((reason, *result.problems)), "trace_attempts": result.attempts}

    def output_check(state: PipelineState) -> Updates:
        if not valid_decision_output(state.decision, state.store.claim_id):
            return _reject(state.store.claim_id, ErrorState.OUTPUT_SCHEMA_INVALID,
                           "The decision format could not be verified.")
        if decision_wording_blocked(state.decision):
            return _reject(state.store.claim_id, ErrorState.ACCUSATORY_OUTPUT,
                           "The decision wording requires human review.", citations=state.decision.citations)
        return {}

    def citation_check(state: PipelineState) -> Updates:
        decision, evidences = state.decision, state.store.evidences
        block = citation_block(decision, evidences)
        if block is None:
            return {}
        explanation, citations = block
        if decision.needs_human_review:
            explanation = f"{decision.explanation} {explanation}"
        return _reject(decision.claim_id, ErrorState.CITATION_INVALID, explanation, citations=citations)

    def router(state: PipelineState) -> Updates:
        if state.decision.needs_human_review and ErrorState.NEEDS_HUMAN_REVIEW not in state.errors:
            return {"errors": [ErrorState.NEEDS_HUMAN_REVIEW], "trace_detail": state.decision.route}
        return {"trace_detail": state.decision.route}

    def review(state: PipelineState) -> Updates:
        response = ReviewResponse.model_validate(interrupt({"decision": state.decision.model_dump(mode="json")}))
        return {"review_response": response, "decision": apply_review(state.decision, response, state.store)}

    def letter(state: PipelineState) -> Updates:
        if checkpointer and state.decision.needs_human_review and state.review_response is None:
            return {}
        try:
            text = write_letter(state.decision)
            if not valid_letter_output(text):
                raise RejectedOutput(ErrorState.OUTPUT_SCHEMA_INVALID)
            if letter_wording_blocked(text, state.decision.claim_id):
                raise RejectedOutput(ErrorState.ACCUSATORY_OUTPUT)
        except RejectedOutput as rejection:
            reason = ("The letter wording requires human review." if rejection.error == ErrorState.ACCUSATORY_OUTPUT
                      else "The letter format could not be verified.")
            if state.review_response is not None:
                return {"letter_text": draft_letter(state.decision), "errors": [rejection.error], "trace_detail": reason}
            if state.decision.needs_human_review:
                reason = f"{state.decision.explanation} {reason}"
            stopped = _reject(state.decision.claim_id, rejection.error, reason, citations=state.decision.citations)
            if not checkpointer:
                stopped["letter_text"] = draft_letter(stopped["decision"])
            return stopped
        return {"letter_text": text}

    graph = StateGraph(PipelineState)
    for node in (intake, classify, form, document, image, contract, consistency, fraud,
                 evidence_gate, arbitrate, output_check, citation_check, router, review, letter):
        graph.add_node(node.__name__, _traced(node))
    graph.add_edge(START, "intake")
    graph.add_conditional_edges("intake", lambda state: "evidence_gate" if state.claim is None else "classify",
                                ["evidence_gate", "classify"])
    for specialist in ("form", "document", "image"):
        graph.add_edge("classify", specialist)
    graph.add_edge(["form", "document", "image"], "contract")
    for before, after in (("contract", "consistency"), ("consistency", "fraud"), ("fraud", "evidence_gate"),
                          ("evidence_gate", "arbitrate"), ("arbitrate", "output_check"),
                          ("output_check", "citation_check"), ("citation_check", "letter")):
        graph.add_edge(before, after)
    graph.add_conditional_edges("letter", lambda state: END if state.review_response else "router", [END, "router"])
    graph.add_conditional_edges("router", lambda state: "review" if checkpointer and state.decision.needs_human_review else END,
                                ["review", END])
    graph.add_edge("review", "letter")
    return graph.compile(checkpointer=checkpointer)


def _reject(claim_id: str, error: ErrorState, reason: str, *, citations: list[str] | None = None) -> Updates:
    replacement = Decision(
        claim_id=claim_id, decision="undetermined", route="human_review", fraud_score=None,
        citations=citations or [], confidence=0, explanation=reason,
    )
    return {"decision": replacement, "errors": [error], "trace_detail": reason}
