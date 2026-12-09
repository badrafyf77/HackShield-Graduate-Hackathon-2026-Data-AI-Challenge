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
    return AgentOutput(evidences=[
        Evidence(evidence_id=f"ev-form-{key}", source_type="form", source_ref=source_ref,
                 claim=statement, confidence=1, attributes=attributes)
        for key, statement, source_ref, attributes in items
    ])


def image_attachment_evidence(claim: NormalizedClaim) -> AgentOutput:
    """Day 1 placeholder that records file presence without claiming visible damage."""
    return AgentOutput(evidences=[
        Evidence(
            evidence_id=f"ev-image-attachment-{index}", source_type="image", source_ref=item.source_ref,
            claim="Image attachment is present. Visual damage analysis is pending.", confidence=1,
            attributes={"analysis": "attachment_only"},
        )
        for index, item in enumerate(claim.attachments, start=1)
        if item.kind == "image" and item.path.is_file()
    ])
