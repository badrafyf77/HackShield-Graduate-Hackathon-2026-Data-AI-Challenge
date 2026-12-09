"""Risk scoring over audited findings. B replaces `score_fraud` (adds the GBM prior); the graph does not change."""

from vericlaim.schemas import ConsistencyAssessment, Evidence, FraudAssessment, FraudContribution, RiskLevel

FRAUD_REVIEW_THRESHOLD = 0.70
SCORE_CAP = 0.95
# Provisional rule weights, to be set on dev (Phase 4).
FINDING_WEIGHTS = {"material": 0.6, "minor": 0.15}


def noisy_or(contributions: list[FraudContribution]) -> float:
    remaining = 1.0
    for item in contributions:
        remaining *= 1 - item.weight
    return round(min(SCORE_CAP, 1 - remaining), 4)


def risk_level(score: float, consistency: ConsistencyAssessment) -> RiskLevel:
    if score >= FRAUD_REVIEW_THRESHOLD or any(item.severity == "material" for item in consistency.findings):
        return "high"
    return "medium" if score > 0 else "low"


def rules_fraud(evidences: list[Evidence], consistency: ConsistencyAssessment) -> FraudAssessment:
    """Rules-only noisy-OR over the auditor's findings. Also the fallback when a model fails."""
    contributions = [
        FraudContribution(signal=item.message, weight=FINDING_WEIGHTS[item.severity], source="rule",
                          evidence_ids=item.evidence_ids)
        for item in consistency.findings if item.severity in FINDING_WEIGHTS
    ]
    score = noisy_or(contributions)
    return FraudAssessment(score=score, signals=[item.signal for item in contributions],
                           risk_level=risk_level(score, consistency), contributions=contributions)


def score_fraud(evidences: list[Evidence], consistency: ConsistencyAssessment) -> FraudAssessment:
    """Noisy-OR over material findings (rule) and the GBM prior (model, only if ev-form-claim-history exists).
    Contributions listed; score capped at 0.95. Raises nothing: on model error, returns the rules-only
    assessment and adds a signal saying the prior was unavailable.

    Stub: rules only until B wires the GBM prior.
    """
    return rules_fraud(evidences, consistency)


def unknown_fraud(reason: str) -> FraudAssessment:
    return FraudAssessment(score=0.0, signals=[reason], risk_level="unknown")
