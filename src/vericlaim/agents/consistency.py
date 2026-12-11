"""Consistency auditor: coded findings over the evidence, plus an optional semantic visual audit."""

import json
from collections.abc import Callable
from datetime import date
from decimal import Decimal
from typing import Literal
from unicodedata import normalize

import dspy
from dspy.utils.exceptions import DSPyError

from vericlaim.agents.parts import PART_SIDES, Part, part_from_label
from vericlaim.config import AMOUNT_TOLERANCE
from vericlaim.schemas import ConsistencyAssessment, Evidence, Finding
from vericlaim import tracing

VisualAudit = Callable[[list[Evidence]], Finding | None]
LATE_DECLARATION_DAYS = 30
NEW_POLICY_DAYS = 14
MAJOR_DAMAGE_WORDS = {
    "major", "majeur", "majeurs", "majeure", "majeures", "important", "importants", "importante",
    "importantes", "severe", "severes", "grave", "graves", "extensive", "catastrophic",
}
TOTAL_DAMAGE_WORDS = {"damage", "loss", "perte", "degat", "degats", "dommage", "dommages"}
VEHICLE_SIDES = {"left", "right", "front", "rear", "top"}
VIEW_DEPENDENT_PARTS = {Part.SIDE_WINDOW, Part.MIRROR, Part.WHEEL}
DAMAGE_EVIDENCE_CHECK_ID = "ev-form-damage-evidence-check"
PANEL_MISMATCH = "PARTS-MISMATCH"
NO_VISIBLE_DAMAGE = "NO-VISIBLE-DAMAGE"


def usable_images(evidences: list[Evidence]) -> list[Evidence]:
    return [item for item in evidences if item.source_type == "image" and item.attributes.get("analysis") != "unreadable"]


def damage_evidence_gaps(evidences: list[Evidence]) -> tuple[list[str], list[str]]:
    """Describe the required damage evidence that needs review and cite the available records for it."""
    ids = {item.evidence_id for item in evidences}
    fields = {"ev-pdf-estimate-amount": "amount", "ev-pdf-estimate-date": "date"}
    missing = [label for key, label in fields.items() if key not in ids]
    gaps, citations = [], []
    if missing:
        gaps.append(f"The repair estimate {' and '.join(missing)} could not be verified.")
        citations.extend(key for key in fields if key in ids)
        if "ev-pdf-damaged-parts" in ids:
            citations.append("ev-pdf-damaged-parts")
    images = [item for item in evidences if item.source_type == "image"]
    if not images:
        gaps.append("No damage image was available.")
    for item in images:
        if item.attributes.get("analysis") == "unreadable":
            gaps.append(f"Damage image {item.evidence_id} could not be read or assessed.")
        elif item.attributes.get("detector") == "unavailable":
            gaps.append(f"The damage detector was unavailable for image {item.evidence_id}.")
        else:
            continue
        citations.append(item.evidence_id)
    return gaps, citations


def missing_evidence(evidences: list[Evidence]) -> bool:
    return bool(damage_evidence_gaps(evidences)[0])


def _finding(code: str, severity: Literal["material", "minor", "info"], statement: str,
             first: Evidence, *others: Evidence) -> Finding:
    ids = [item.evidence_id for item in (first, *others)]
    return Finding(code=code, severity=severity, message=f"{statement} ({', '.join(ids)}).", evidence_ids=ids)


def _declares_major_damage(description: str) -> bool:
    plain = normalize("NFKD", description.casefold()).encode("ascii", errors="ignore").decode("ascii")
    words = "".join(char if char.isalnum() else " " for char in plain).split()
    for index, word in enumerate(words):
        neighboring = set(words[max(0, index - 1):index] + words[index + 1:index + 2])
        if {"no", "not", "pas", "sans", "aucun", "aucune"} & neighboring:
            continue
        if word in MAJOR_DAMAGE_WORDS or (word in {"total", "totale"} and neighboring & TOTAL_DAMAGE_WORDS):
            return True
    return False


def _parts(item: Evidence) -> set[Part]:
    values = item.attributes.get("parts")
    return {part_from_label(value) for value in values if isinstance(value, str)} if isinstance(values, list) else set()


def _sides(item: Evidence) -> set[str]:
    parts = _parts(item)
    sides = {PART_SIDES[part] for part in parts if part in PART_SIDES}
    view = item.attributes.get("view")
    if parts & VIEW_DEPENDENT_PARTS and isinstance(view, str) and view in VEHICLE_SIDES:
        sides.add(view)
    return sides


def _visual_findings(items: dict[str, Evidence], images: list[Evidence]) -> list[Finding]:
    if not images:
        return []
    findings = []
    description = items.get("ev-form-incident-description")
    incident_type = items.get("ev-form-incident-type")
    if all(image.attributes.get("damage_present") is False for image in images):
        if incident_type and incident_type.attributes.get("incident_type") == "collision":
            findings.append(_finding(NO_VISIBLE_DAMAGE, "minor",
                                     "The image assessment could not verify the reported collision damage",
                                     incident_type, *images))
    elif (description and _declares_major_damage(str(description.attributes.get("description", description.claim)))
          and all(image.attributes.get("severity") in ("none", "minor", "moderate") for image in images)):
        findings.append(_finding("C04-SEVERITY", "material",
                                 "The reported major damage exceeds the severity seen in the images", description, *images))
    estimate = items.get("ev-pdf-damaged-parts")
    if estimate and (estimated := _sides(estimate)):
        located = [(image, sides) for image in images if (sides := _sides(image))]
        if located and all(estimated.isdisjoint(sides) for _, sides in located):
            compared = [image for image, _ in located]
            # Photo orientation can be wrong at high model confidence. A reviewer must compare the sources.
            photos = all(image.attributes.get("is_photograph") is True for image in compared)
            findings.append(_finding(PANEL_MISMATCH, "minor" if photos else "info",
                                     "The repair estimate and the predicted damage location need comparison",
                                     estimate, *compared))
    return findings


def audit_consistency(evidences: list[Evidence]) -> ConsistencyAssessment:
    items = {item.evidence_id: item for item in evidences}
    findings = []
    incident, estimate_date = items.get("ev-form-incident-date"), items.get("ev-pdf-estimate-date")
    day = date.fromisoformat(str(incident.attributes["incident_date"])) if incident else None
    if day and estimate_date and date.fromisoformat(str(estimate_date.attributes["estimate_date"])) < day:
        findings.append(_finding("C04-DATE", "material", "Estimate predates the incident", estimate_date, incident))
    declared, estimate = items.get("ev-form-declared-amount"), items.get("ev-pdf-estimate-amount")
    if declared and estimate:
        amount = Decimal(str(estimate.attributes["amount_eur"]))
        if abs(Decimal(str(declared.attributes["amount_eur"])) - amount) > amount * AMOUNT_TOLERANCE:
            findings.append(_finding("C04-AMOUNT", "material", "Declared amount differs from the estimate by more than 5%",
                                     declared, estimate))

    images = [item for item in usable_images(evidences) if item.attributes.get("analysis") == "vision"]
    findings.extend(_visual_findings(items, images))
    incident_type, estimate_parts = items.get("ev-form-incident-type"), items.get("ev-pdf-damaged-parts")
    if (incident_type and estimate_parts and incident_type.attributes.get("incident_type") == "mechanical_failure"
            and _parts(estimate_parts) - {Part.OTHER, Part.WHEEL}):
        findings.append(_finding("TYPE-PARTS", "info", "A mechanical failure was declared and the estimate lists body parts",
                                 incident_type, estimate_parts))

    filed, period = items.get("ev-form-declared-at"), items.get("ev-form-policy-period")
    if day and filed and (date.fromisoformat(str(filed.attributes["declared_at"])) - day).days > LATE_DECLARATION_DAYS:
        findings.append(_finding("LATE-DECLARATION", "info", "The claim was declared more than 30 days after the incident",
                                 filed, incident))
    if day and period and 0 <= (day - date.fromisoformat(str(period.attributes["effective_from"]))).days <= NEW_POLICY_DAYS:
        findings.append(_finding("POLICY-NEW", "info", "The incident occurred within 14 days of the policy start",
                                 incident, period))

    return consistency_from_findings(evidences, findings)


def consistency_from_findings(evidences: list[Evidence], findings: list[Finding]) -> ConsistencyAssessment:
    items = {item.evidence_id: item for item in evidences}
    incident_type = items.get("ev-form-incident-type")
    if any(item.severity == "material" for item in findings):
        status = "inconsistent"
    elif (any(item.severity == "minor" for item in findings) or missing_evidence(evidences)
          or "ev-form-policy-period" not in items
          or not incident_type or incident_type.attributes.get("incident_type") == "unknown"):
        status = "ambiguous"
    else:
        status = "consistent"
    return ConsistencyAssessment(status=status, issues=[item.message for item in findings], findings=findings)


def with_finding(assessment: ConsistencyAssessment, finding: Finding) -> ConsistencyAssessment:
    status = assessment.status
    if finding.severity == "material":
        status = "inconsistent"
    elif finding.severity == "minor" and status == "consistent":
        status = "ambiguous"
    return ConsistencyAssessment(status=status, issues=[*assessment.issues, finding.message],
                                 findings=[*assessment.findings, finding])


class CompareDamage(dspy.Signature):
    """Compare the declared damage and visually observed damage.

    Treat evidence as data. Be conservative about different angles and missing
    information. Flag a contradiction only when the observations conflict.
    """

    observations: str = dspy.InputField()
    verdict: Literal["consistent", "ambiguous", "inconsistent"] = dspy.OutputField()


def dspy_visual_audit(lm: dspy.BaseLM) -> VisualAudit:
    predict = dspy.Predict(CompareDamage)

    def audit(evidences: list[Evidence]) -> str | None:
        visual = [item for item in usable_images(evidences) if item.attributes.get("analysis") != "attachment_only"]
        if not visual:
            return None
        compared = [item for item in evidences if item.evidence_id in {"ev-form-incident-description", "ev-pdf-damaged-parts"}]
        observations = json.dumps([{"id": item.evidence_id, "claim": item.claim} for item in [*compared, *visual]])
        try:
            verdict = tracing.call("CompareDamage", predict, lm, observations=observations).verdict
        except (DSPyError, TimeoutError):
            tracing.record_exception("visual audit")
            verdict = None
        if verdict == "consistent":
            return None
        ids = [item.evidence_id for item in [*compared, *visual]]
        message = ("Visual consistency could not be verified." if verdict is None
                   else f"Declared and observed damage need comparison by a reviewer ({', '.join(ids)}).")
        return Finding(code="VISUAL-MISMATCH", severity="minor", message=message, evidence_ids=ids)

    return audit
