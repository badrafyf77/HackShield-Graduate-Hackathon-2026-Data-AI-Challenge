"""Combine audited findings and a capped statistical risk signal."""

from vericlaim.models.fraud_prior import calibrated_prior
from vericlaim.schemas import ConsistencyAssessment, Evidence, FraudAssessment, FraudContribution, RiskLevel
from vericlaim import tracing

FRAUD_REVIEW_THRESHOLD = 0.70
SCORE_CAP = 0.95
PRIOR_WEIGHT_CAP = 0.35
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
    assessment = rules_fraud(evidences, consistency)
    try:
        prior = calibrated_prior(evidences)
    except (ImportError, OSError, ValueError, RuntimeError, KeyError, TypeError):
        tracing.record_exception("lightgbm prior")
        return assessment.model_copy(update={
            "signals": [*assessment.signals, "The statistical risk signal was unavailable. The rule assessment was used."],
        })
    if prior is None or prior.probability < prior.threshold:
        return assessment
    contribution = FraudContribution(
        signal="Claim history and policy features raised the statistical risk signal.",
        weight=min(PRIOR_WEIGHT_CAP, prior.probability), source="model", evidence_ids=prior.evidence_ids,
    )
    contributions = [*assessment.contributions, contribution]
    score = noisy_or(contributions)
    return FraudAssessment(score=score, signals=[item.signal for item in contributions],
                           risk_level=risk_level(score, consistency), contributions=contributions)


def unknown_fraud(reason: str) -> FraudAssessment:
    return FraudAssessment(score=0.0, signals=[reason], risk_level="unknown")
