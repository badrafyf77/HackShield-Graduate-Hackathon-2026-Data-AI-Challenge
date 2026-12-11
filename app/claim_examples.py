"""Editable demo claims that exercise VeriClaim's ordinary submission flow."""

from dataclasses import dataclass


@dataclass(frozen=True)
class ClaimExample:
    title: str
    summary: str
    expected: str
    incident_date: str
    estimate_date: str | None
    incident_type: str = "collision"
    description: str = "My car was struck on the left side while I was parking."
    repair: str = "aile avant gauche et portière avant gauche"

    def public_fields(self, example_id: str) -> dict:
        return {
            "id": example_id,
            "title": self.title,
            "summary": self.summary,
            "expected": self.expected,
            "form": {
                "policy_id": "POL-SYN-AUTO-001",
                "incident_date": self.incident_date,
                "incident_type": self.incident_type,
                "description": self.description,
                "past_claims": "0",
                "estimated_amount_eur": "1850",
            },
        }

    def estimate(self) -> str:
        lines = [
            "DOCUMENT SYNTHÉTIQUE - DEVIS DE RÉPARATION",
            f"Zone: {self.repair}",
            "Montant total TTC: 1850 EUR",
        ]
        if self.estimate_date:
            lines.append(f"Date du devis: {self.estimate_date}")
        return "\n".join(lines) + "\n"


EXAMPLES = {
    "straightforward": ClaimExample(
        "Straightforward collision", "The incident, photo, and dated estimate agree.", "Covered",
        incident_date="2026-11-17", estimate_date="2026-11-18",
    ),
    "conflicting-dates": ClaimExample(
        "Conflicting dates", "The estimate is dated before the reported accident.", "Fraud review",
        incident_date="2026-11-17", estimate_date="2026-11-10",
    ),
    "missing-information": ClaimExample(
        "Missing estimate date", "The estimate has a total but leaves out its date.", "Human review",
        incident_date="2026-11-17", estimate_date=None,
    ),
    "mechanical-exclusion": ClaimExample(
        "Mechanical breakdown", "The engine failed without a collision.", "Not covered",
        incident_date="2026-11-17", estimate_date="2026-11-18", incident_type="mechanical_failure",
        description="The engine would not start. There was no collision. The photo shows unrelated older damage.",
        repair="panne moteur sans collision",
    ),
    "outside-policy": ClaimExample(
        "Before the policy started", "The collision happened before coverage began.", "Not covered",
        incident_date="2025-12-22", estimate_date="2025-12-23",
    ),
}
