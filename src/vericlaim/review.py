"""Reviewer input and its effect on a pending claim."""

from decimal import Decimal
from typing import Annotated, Literal

from pydantic import BaseModel, StringConstraints

from vericlaim.routing import Assessment
from vericlaim.schemas import ConsistencyAssessment, CoverageDecision, Decision, Evidence


class ReviewResponse(BaseModel):
    decision: CoverageDecision
    note: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=2000)]


class ReviewEvidence(BaseModel):
    """Evidence retained for an unscored claim that cannot form a complete store."""

    claim_id: str
    domain: Literal["auto"] = "auto"
    status: Literal["incomplete"] = "incomplete"
    evidences: list[Evidence]
    fraud: None = None
    consistency: ConsistencyAssessment


def apply_review(decision: Decision, review: ReviewResponse, assessment: Assessment | None, deductible: float) -> Decision:
    amount = None
    if review.decision == "covered" and assessment and assessment.amount is not None:
        amount = float(max(Decimal(0), assessment.amount - Decimal(str(deductible))))
    return decision.model_copy(update={
        "decision": review.decision,
        "eligible_amount_eur": amount,
        "explanation": f"Reviewer decision: {review.decision}.",
    })
