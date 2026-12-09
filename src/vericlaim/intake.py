"""Load and normalize the two starter claim formats."""

import json
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Annotated, Literal, Self

from pydantic import (AfterValidator, BaseModel, Field, NonNegativeFloat, NonNegativeInt, StringConstraints,
                      ValidationError, field_validator, model_validator)

from vericlaim.schemas import Amount

IMAGE_SUFFIXES = {".svg", ".png", ".jpg", ".jpeg", ".webp"}
DOCUMENT_SUFFIXES = {".txt", ".pdf"}


class Incident(BaseModel):
    date: date
    description: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
    type: str | None = None


class Policy(BaseModel):
    policy_id: str = Field(min_length=1)
    coverage: list[str] = Field(min_length=1)
    deductible_eur: Amount
    effective_from: date | None = None
    effective_to: date | None = None

    @model_validator(mode="after")
    def validate_period(self) -> Self:
        if (self.effective_from is None) != (self.effective_to is None):
            raise ValueError("A policy period must provide both dates.")
        if self.effective_from and self.effective_to and self.effective_from > self.effective_to:
            raise ValueError("The policy end precedes its start.")
        return self


class ClaimHistory(BaseModel):
    """Optional claimant history (generated claims). Missing fields stay None and are read only by the risk model."""

    past_claims: NonNegativeInt | None = None
    police_report: bool | None = None
    witness: bool | None = None
    fault_policyholder: bool | None = None
    accident_urban: bool | None = None
    vehicle_age_years: NonNegativeFloat | None = None
    address_change_years: NonNegativeFloat | None = None
    supplements: NonNegativeInt | None = None


# A filing timestamp ("2026-11-18T09:30:00Z") or a date both become the filing day.
FilingDate = Annotated[date | datetime, AfterValidator(lambda value: value.date() if isinstance(value, datetime) else value)]


class ClaimExtras(BaseModel):
    declared_at: FilingDate | None = None
    history: ClaimHistory | None = None


class Attachment(BaseModel):
    kind: Literal["image", "pdf"]
    path: Path
    source_ref: str


class NormalizedClaim(BaseModel):
    claim_id: str
    incident: Incident
    declared_amount_eur: Amount
    policy: Policy
    attachments: list[Attachment]
    source_ref: str
    policy_ref: str
    amount_pointer: str
    declared_at: date | None = None
    history: ClaimHistory | None = None


class InlineIncident(Incident):
    estimated_amount_eur: Amount


class InlinePolicy(Policy):
    @field_validator("coverage", mode="before")
    @classmethod
    def normalize_coverage(cls, value: object) -> list[str]:
        if not isinstance(value, str) or not value.strip():
            raise ValueError("Inline coverage must be a non-empty string.")
        return [value.strip()]


class InlineAttachment(BaseModel):
    type: Literal["image", "pdf"]
    path: str = Field(min_length=1)


class InlineClaim(ClaimExtras):
    domain: Literal["auto"]
    incident: InlineIncident
    policy: InlinePolicy
    attachments: list[InlineAttachment]


class IndexedClaim(ClaimExtras):
    domain: Literal["auto"] = "auto"
    incident: Incident
    policy_id: str = Field(min_length=1)
    estimated_amount_eur: Amount
    attachments: list[str]


@dataclass(frozen=True)
class ClaimSubmission:
    payload: object
    source: Path
    root: Path
    row: int | None = None
    read_error: str | None = None

    @property
    def claim_id(self) -> str:
        value = self.payload.get("claim_id") if isinstance(self.payload, dict) else None
        if isinstance(value, str) and len(value) <= 100:
            safe_characters = value.replace("-", "").replace("_", "")
            if safe_characters.isascii() and safe_characters.isalnum():
                return value
        return f"invalid-input-{(self.row or 0) + 1}"


def _read_json(path: Path) -> object:
    return json.loads(path.read_text(encoding="utf-8"))


def load_submissions(path: Path, root: Path) -> list[ClaimSubmission]:
    """Read a standalone claim, a batch, or a directory containing either."""
    root = root.resolve()
    if path.is_dir():
        path = path / ("claim.json" if (path / "claim.json").exists() else "claims.json")
    path = path.resolve()
    if not path.is_relative_to(root):
        return [ClaimSubmission(None, path, root, read_error="Claim file is outside the dataset root.")]
    try:
        payload = _read_json(path)
    except (OSError, UnicodeError, ValueError):
        return [ClaimSubmission(None, path, root, read_error="Claim file is unreadable or invalid JSON.")]
    if isinstance(payload, list):
        if not payload:
            return [ClaimSubmission(None, path, root, read_error="The claim batch is empty.")]
        return [ClaimSubmission(claim, path, root, row) for row, claim in enumerate(payload)]
    return [ClaimSubmission(payload, path, root)]


def _attachment(submission: ClaimSubmission, reference: str) -> Attachment:
    relative = Path(reference)
    path = (submission.source.parent / relative).resolve()
    if relative.is_absolute() or not path.is_relative_to(submission.root):
        raise ValueError("An attachment path is outside the dataset root.")
    suffix = path.suffix.lower()
    if suffix in IMAGE_SUFFIXES:
        kind = "image"
    elif suffix in DOCUMENT_SUFFIXES:
        kind = "pdf"
    else:
        raise ValueError("An attachment uses an unsupported file type.")
    return Attachment(kind=kind, path=path, source_ref=path.relative_to(submission.root).as_posix())


def _find_policy(submission: ClaimSubmission, policy_id: str) -> tuple[Policy, str]:
    path = submission.source.with_name("policies.json").resolve()
    if not path.is_relative_to(submission.root):
        raise ValueError("The policy index is outside the dataset root.")
    records = _read_json(path)
    if not isinstance(records, list):
        raise ValueError("The policy index must be a JSON list.")
    matches = [
        (index, record)
        for index, record in enumerate(records)
        if isinstance(record, dict) and record.get("policy_id") == policy_id
    ]
    if len(matches) != 1:
        raise ValueError("The claim must resolve to one policy.")
    index, record = matches[0]
    return Policy.model_validate(record), f"{path.relative_to(submission.root).as_posix()}#/{index}"


def normalize_claim(submission: ClaimSubmission) -> NormalizedClaim:
    if submission.read_error:
        raise ValueError(submission.read_error)
    payload = submission.payload
    if not isinstance(payload, dict) or payload.get("claim_id") != submission.claim_id:
        raise ValueError("Each claim requires a valid claim identifier.")

    pointer = "" if submission.row is None else f"/{submission.row}"
    source_ref = f"{submission.source.relative_to(submission.root).as_posix()}#{pointer}"
    if "policy" in payload:
        incoming = InlineClaim.model_validate(payload)
        attachments = [_attachment(submission, item.path) for item in incoming.attachments]
        if any(item.type != attachment.kind for item, attachment in zip(incoming.attachments, attachments)):
            raise ValueError("An attachment's declared type does not match its extension.")
        return NormalizedClaim(
            claim_id=submission.claim_id,
            incident=incoming.incident,
            declared_amount_eur=incoming.incident.estimated_amount_eur,
            policy=incoming.policy,
            attachments=attachments,
            source_ref=source_ref,
            policy_ref=f"{source_ref}/policy",
            amount_pointer="/incident/estimated_amount_eur",
            declared_at=incoming.declared_at,
            history=incoming.history,
        )

    incoming = IndexedClaim.model_validate(payload)
    policy, policy_ref = _find_policy(submission, incoming.policy_id)
    return NormalizedClaim(
        claim_id=submission.claim_id,
        incident=incoming.incident,
        declared_amount_eur=incoming.estimated_amount_eur,
        policy=policy,
        attachments=[_attachment(submission, reference) for reference in incoming.attachments],
        source_ref=source_ref,
        policy_ref=policy_ref,
        amount_pointer="/estimated_amount_eur",
        declared_at=incoming.declared_at,
        history=incoming.history,
    )


def intake_error_message(error: Exception) -> str:
    if isinstance(error, ValidationError):
        issue = error.errors(include_input=False)[0]
        location = ".".join(map(str, issue["loc"])) or "claim"
        return f"Invalid {location}: {issue['msg']}"
    if isinstance(error, (OSError, UnicodeError)):
        return "Claim input or policy index is unreadable."
    return str(error)
