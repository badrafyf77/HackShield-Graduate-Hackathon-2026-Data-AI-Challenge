"""Map declared claim and policy fields to evidence."""

from pydantic import JsonValue

from vericlaim.intake import NormalizedClaim
from vericlaim.schemas import AgentOutput, Evidence


def classify_incident(claim: NormalizedClaim) -> str:
    if claim.incident.type:
        return claim.incident.type.strip().casefold().replace(" ", "_")
    words = set(claim.incident.description.casefold().split())
    if words & {"choc", "collision", "impact"}:
        return "collision"
    return "unknown"


def form_evidence(claim: NormalizedClaim, incident_type: str) -> AgentOutput:
    incident_date = claim.incident.date.isoformat()
    policy = claim.policy
    start = policy.effective_from.isoformat() if policy.effective_from else None
    end = policy.effective_to.isoformat() if policy.effective_to else None
    items: list[tuple[str, str, str, dict[str, JsonValue]]] = [
        ("incident-date", f"Declared incident date is {incident_date}.",
         f"{claim.source_ref}/incident/date", {"incident_date": incident_date}),
        ("incident-description", claim.incident.description,
         f"{claim.source_ref}/incident/description", {"description": claim.incident.description}),
        ("incident-type", f"Incident type is {incident_type}.",
         f"{claim.source_ref}/incident/{'type' if claim.incident.type else 'description'}",
         {"incident_type": incident_type, "inferred": claim.incident.type is None}),
        ("declared-amount", f"Declared repair amount is {claim.declared_amount_eur:g} EUR.",
         f"{claim.source_ref}{claim.amount_pointer}", {"amount_eur": claim.declared_amount_eur}),
        ("policy-coverage", f"Policy coverage: {', '.join(policy.coverage)}.",
         f"{claim.policy_ref}/coverage", {"coverage": policy.coverage}),
        ("policy-deductible", f"Policy deductible is {policy.deductible_eur:g} EUR.",
         f"{claim.policy_ref}/deductible_eur", {"deductible_eur": policy.deductible_eur}),
    ]
    if start and end:
        items.append(("policy-period", f"The policy is effective from {start} through {end}.",
                      claim.policy_ref, {"effective_from": start, "effective_to": end}))
    if claim.declared_at:
        declared = claim.declared_at.isoformat()
        items.append(("declared-at", f"The claim was declared on {declared}.",
                      f"{claim.source_ref}/declared_at", {"declared_at": declared}))
    if claim.history:
        history = claim.history.model_dump()
        known = ", ".join(f"{name} {value}" for name, value in history.items() if value is not None) or "no recorded fields"
        items.append(("claim-history", f"Claim history: {known}.", f"{claim.source_ref}/history", history))
    return AgentOutput(evidences=[
        Evidence(evidence_id=f"ev-form-{key}", source_type="form", source_ref=source_ref,
                 claim=statement, confidence=1, attributes=attributes)
        for key, statement, source_ref, attributes in items
    ])
