"""Routing policy R1 → R3 → R2 → R4 → R5 → R6 (PLAN_V2 §3), read from the EvidenceStore only."""

from datetime import date
from decimal import Decimal

from vericlaim.agents.arbiter import citation_index
from vericlaim.agents.consistency import missing_evidence
from vericlaim.agents.fraud import FRAUD_REVIEW_THRESHOLD
from vericlaim.schemas import Decision, Evidence, EvidenceStore

CONFIDENCE_THRESHOLD = 0.75
COLLISION_COVERAGE = {"collision_damage", "dommages collision"}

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


def incident_type(evidences: list[Evidence]) -> str:
    item = next((item for item in evidences if item.evidence_id == "ev-form-incident-type"), None)
    return str(item.attributes["incident_type"]) if item else "unknown"


def exclusion(evidences: list[Evidence]) -> tuple[str, str, str] | None:
    """R3: excluded on the declarant's own statement → (clause, fact evidence id, explanation)."""
    items = {item.evidence_id: item for item in evidences}
    kind = incident_type(evidences)
    if kind == "mechanical_failure":
        return "C-02", "ev-form-incident-type", "Mechanical failure without an insured collision is excluded."
    if kind != "collision" or "ev-form-policy-coverage" not in items:
        return None
    coverage = items["ev-form-policy-coverage"].attributes["coverage"]
    if not COLLISION_COVERAGE.intersection(str(value).casefold() for value in coverage):
        return "C-01", "ev-form-policy-coverage", "The policy does not include collision coverage."
    period, incident = items.get("ev-form-policy-period"), items.get("ev-form-incident-date")
    if period and incident:
        day = date.fromisoformat(str(incident.attributes["incident_date"]))
        if not date.fromisoformat(str(period.attributes["effective_from"])) <= day <= date.fromisoformat(str(period.attributes["effective_to"])):
            return "C-01", "ev-form-policy-period", "The incident falls outside the policy period."
    return None


def _confidence(store: EvidenceStore, citations: list[str]) -> float:
    """Min confidence of the cited evidence. Unknown citations are left to citation_check, which rejects them."""
    index = citation_index(store.evidences)
    return min((index[citation].confidence for citation in citations if citation in index), default=0.0)


def decide(store: EvidenceStore) -> Decision:
    evidences = store.evidences
    items = {item.evidence_id: item for item in evidences}
    fraud = store.fraud
    unknown = fraud.risk_level == "unknown"
    common = {"claim_id": store.claim_id, "fraud_score": None if unknown else fraud.score,
              "fraud_signals": [] if unknown else fraud.signals}

    def make(decision, route, citations, explanation, **extra) -> Decision:
        return Decision(**{**common, **extra}, decision=decision, route=route, citations=citations,
                        confidence=_confidence(store, citations), explanation=explanation)

    if "ev-form-incident-date" not in items:  # R1
        return Decision(claim_id=store.claim_id, decision="undetermined", route="human_review", fraud_score=None,
                        citations=[], confidence=0, explanation="Claim input could not be validated.")
    if excluded := exclusion(evidences):  # R3
        clause, fact, explanation = excluded
        if store.consistency.findings:
            codes = ", ".join(dict.fromkeys(item.code for item in store.consistency.findings))
            explanation += f" Discrepancies were logged but not scored because the claim is excluded: {codes}."
        return make("not_covered", "automatic", [clause, fact, "ev-form-incident-date"], explanation)
    if missing_evidence(evidences):  # R2
        return make("undetermined", "human_review", ["C-03"],
                    "Required damage evidence is missing or could not be verified.", fraud_score=None, fraud_signals=[])
    kind = incident_type(evidences)
    material = [item for item in store.consistency.findings if item.severity == "material"]
    if material or (not unknown and fraud.score >= FRAUD_REVIEW_THRESHOLD):  # R4
        clauses = ["C-01", "C-04"] if kind == "collision" else ["C-04"]
        facts = [evidence_id for item in material for evidence_id in item.evidence_ids]
        explanation = ("The claim contains material discrepancies that require review." if material
                       else "The risk assessment includes signals that require a reviewer to check.")
        return make("undetermined", "fraud_review", list(dict.fromkeys([*clauses, *facts])), explanation)
    if kind == "collision" and store.consistency.status == "consistent":  # R5
        estimate = Decimal(str(items["ev-pdf-estimate-amount"].attributes["amount_eur"]))
        deductible = Decimal(str(items["ev-form-policy-deductible"].attributes["deductible_eur"]))
        amount = max(Decimal(0), estimate - deductible)
        covered = make(
            "covered", "automatic",
            ["C-01", "C-05", "ev-form-incident-type", "ev-form-incident-date", "ev-form-policy-period",
             "ev-form-policy-coverage", "ev-pdf-estimate-amount", "ev-form-policy-deductible"],
            f"The collision is covered. The verified estimate of {estimate:g} EUR less the "
            f"{deductible:g} EUR deductible gives {amount:g} EUR payable.",
            eligible_amount_eur=float(amount))
        if covered.confidence >= CONFIDENCE_THRESHOLD:
            return covered
    return make("undetermined", "human_review", ["C-03", "ev-form-incident-description", "ev-form-policy-coverage"],
                "The applicable coverage could not be confirmed from the available policy and claim information.")
