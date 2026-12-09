"""Reviewer input and its effect on a pending claim."""

from decimal import Decimal
from typing import Annotated

from pydantic import BaseModel, StringConstraints

from vericlaim.routing import Assessment
from vericlaim.schemas import CoverageDecision, Decision


class ReviewResponse(BaseModel):
    decision: CoverageDecision
    note: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=2000)]


def apply_review(decision: Decision, review: ReviewResponse, assessment: Assessment | None, deductible: float) -> Decision:
    amount = None
    if review.decision == "covered" and assessment and assessment.amount is not None:
        amount = float(max(Decimal(0), assessment.amount - Decimal(str(deductible))))
    return decision.model_copy(update={
        "decision": review.decision,
        "eligible_amount_eur": amount,
        "explanation": f"Reviewer decision: {review.decision}.",
    })
