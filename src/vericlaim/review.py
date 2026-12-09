"""Reviewer input and its effect on a pending claim."""

from decimal import Decimal
from typing import Annotated

from pydantic import BaseModel, StringConstraints

from vericlaim.schemas import CoverageDecision, Decision, EvidenceStore


class ReviewResponse(BaseModel):
    decision: CoverageDecision
    note: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=2000)]


def apply_review(decision: Decision, review: ReviewResponse, store: EvidenceStore | None) -> Decision:
    items = {item.evidence_id: item for item in store.evidences} if store else {}
    estimate, deductible = items.get("ev-pdf-estimate-amount"), items.get("ev-form-policy-deductible")
    amount = None
    if review.decision == "covered" and estimate and deductible:
        amount = float(max(Decimal(0), Decimal(str(estimate.attributes["amount_eur"]))
                           - Decimal(str(deductible.attributes["deductible_eur"]))))
    return decision.model_copy(update={
        "decision": review.decision,
        "eligible_amount_eur": amount,
        "explanation": f"Reviewer decision: {review.decision}.",
    })
