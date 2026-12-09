"""Coverage and review rules grounded in the starter policy."""

from dataclasses import dataclass
from datetime import date
from decimal import Decimal

from vericlaim.intake import NormalizedClaim
from vericlaim.schemas import ConsistencyAssessment, Decision, Evidence, FraudAssessment

FRAUD_REVIEW_THRESHOLD = 0.70

# Policy rules below apply to the starter contract wording. Clause numbers
# identify passages, and other contracts can reuse those same identifiers.
AUTOMATIC_CLAUSE_TEXT = {
    "C-01": "Collision damage is covered when the incident occurs between the policy effective dates "
            "and the reported damage is consistent with the declared event.",
    "C-02": "Mechanical failure without an insured collision is excluded from `collision_damage` coverage.",
    "C-05": "When a covered claim is accepted, the deductible stated in the policy is subtracted from "
            "the eligible repair amount.",
}


def changed_automatic_clauses(decision: Decision, clauses: list[Evidence]) -> list[str]:
    if decision.route != "automatic":
        return []
    cited = set(decision.citations)
    return [
        clause_id for clause in clauses
        if isinstance(clause_id := clause.attributes.get("clause_id"), str)
        and clause_id in cited
        and " ".join(clause.claim.split()) != AUTOMATIC_CLAUSE_TEXT.get(clause_id)
    ]


@dataclass(frozen=True)
class Assessment:
    fraud: FraudAssessment | None
    consistency: ConsistencyAssessment
    amount: Decimal | None
    exclusion: tuple[str, str, str] | None
    evidence_missing: bool


def assess(claim: NormalizedClaim, incident_type: str, evidences: list[Evidence]) -> Assessment:
    items = {evidence.evidence_id: evidence for evidence in evidences}
    policy = claim.policy
    collision_coverage = {"collision_damage", "dommages collision"}
    exclusion = None
    if incident_type == "mechanical_failure":
        exclusion = ("C-02", "ev-form-incident-type", "Mechanical failure without an insured collision is excluded.")
    elif incident_type == "collision":
        if not collision_coverage.intersection(coverage.casefold() for coverage in policy.coverage):
            exclusion = ("C-01", "ev-form-policy-coverage", "The policy does not include collision coverage.")
        elif policy.effective_from and policy.effective_to:
            if not policy.effective_from <= claim.incident.date <= policy.effective_to:
                exclusion = ("C-01", "ev-form-policy-period", "The incident falls outside the policy period.")

    date_evidence = items.get("ev-pdf-estimate-date")
    amount_evidence = items.get("ev-pdf-estimate-amount")
    amount = Decimal(str(amount_evidence.attributes["amount_eur"])) if amount_evidence else None
    has_image = any(item.source_type == "image" for item in evidences)
    missing = amount is None or date_evidence is None or not has_image

    issues = []
    if date_evidence and date.fromisoformat(str(date_evidence.attributes["estimate_date"])) < claim.incident.date:
        issues.append("Estimate predates the incident (ev-pdf-estimate-date, ev-form-incident-date).")
    if amount is not None and abs(Decimal(str(claim.declared_amount_eur)) - amount) > amount * Decimal("0.05"):
        issues.append("Declared amount differs from the estimate by more than 5% (ev-form-declared-amount, ev-pdf-estimate-amount).")

    if issues:
        consistency = ConsistencyAssessment(status="inconsistent", issues=issues)
    elif missing or policy.effective_from is None or incident_type == "unknown":
        consistency = ConsistencyAssessment(status="ambiguous", issues=[])
    else:
        consistency = ConsistencyAssessment(status="consistent", issues=[])

    if exclusion:
        fraud = FraudAssessment(score=0, signals=[])
    elif missing:
        fraud = None
    else:
        # Each material rule contributes 0.45 to the provisional, uncalibrated score.
        fraud = FraudAssessment(score=0.45 * len(issues), signals=issues)
    return Assessment(fraud, consistency, amount, exclusion, missing)


def choose_decision(
    claim: NormalizedClaim, incident_type: str, assessment: Assessment, *, extraction_failed: bool,
) -> Decision:
    fraud = assessment.fraud
    common = {
        "claim_id": claim.claim_id,
        "fraud_score": fraud.score if fraud else None,
        "fraud_signals": fraud.signals if fraud else [],
    }
    if assessment.exclusion:
        clause, evidence_id, explanation = assessment.exclusion
        return Decision(**common, decision="not_covered", route="automatic", confidence=1,
                        citations=[clause, evidence_id, "ev-form-incident-date"], explanation=explanation)
    if assessment.evidence_missing or extraction_failed:
        return Decision(
            claim_id=claim.claim_id, fraud_score=None, decision="undetermined", route="human_review",
            confidence=0, citations=["C-03"], explanation="Required damage evidence is missing or could not be verified.",
        )
    material_contradiction = assessment.consistency.status == "inconsistent"
    if fraud and (material_contradiction or fraud.score >= FRAUD_REVIEW_THRESHOLD):
        clauses = ["C-01", "C-04"] if incident_type == "collision" else ["C-04"]
        citations = clauses
        explanation = "The risk assessment includes signals that require a reviewer to check."
        if material_contradiction:
            observable_facts = ("ev-form-incident-date", "ev-pdf-estimate-date", "ev-form-declared-amount", "ev-pdf-estimate-amount")
            citations = [*clauses, *(fact for fact in observable_facts if any(fact in issue for issue in assessment.consistency.issues))]
            explanation = "The claim contains material discrepancies that require review."
        return Decision(**common, decision="undetermined", route="fraud_review", confidence=1,
                        citations=citations, explanation=explanation)
    if incident_type == "collision" and assessment.consistency.status == "consistent" and assessment.amount is not None:
        deductible = Decimal(str(claim.policy.deductible_eur))
        amount = max(Decimal(0), assessment.amount - deductible)
        return Decision(**common, decision="covered", route="automatic", confidence=1,
                        eligible_amount_eur=float(amount),
                        citations=["C-01", "C-05", "ev-form-incident-type", "ev-form-incident-date", "ev-form-policy-period",
                                   "ev-form-policy-coverage", "ev-pdf-estimate-amount", "ev-form-policy-deductible"],
                        explanation=f"The collision is covered. The verified estimate of {assessment.amount:g} EUR less the "
                                    f"{deductible:g} EUR deductible gives {amount:g} EUR payable.")
    return Decision(**common, decision="undetermined", route="human_review", confidence=0,
                    citations=["C-03", "ev-form-incident-description", "ev-form-policy-coverage"],
                    explanation="The applicable coverage could not be confirmed from the available policy and claim information.")
