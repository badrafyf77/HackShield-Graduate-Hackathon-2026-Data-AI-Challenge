"""Shared data contracts for the VeriClaim agents and graph."""

from enum import StrEnum
from operator import add
from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, Field, JsonValue, computed_field, field_validator

Probability = Annotated[float, Field(ge=0, le=1, strict=True)]
EvidenceId = Annotated[str, Field(pattern=r"^ev-[a-z0-9-]+$")]
SourceType = Literal["form", "image", "pdf", "audio", "contract"]
CoverageDecision = Literal["covered", "not_covered", "undetermined"]
Route = Literal["automatic", "human_review", "fraud_review"]
Amount = Annotated[float, Field(ge=0, strict=True, allow_inf_nan=False)]


class ErrorState(StrEnum):
    INVALID_INPUT = "invalid_input"
    LOW_QUALITY = "low_quality"
    EXTRACTION_FAILED = "extraction_failed"
    CITATION_INVALID = "citation_invalid"
    OUTPUT_SCHEMA_INVALID = "output_schema_invalid"
    ACCUSATORY_OUTPUT = "accusatory_output"
    NEEDS_HUMAN_REVIEW = "needs_human_review"


class Evidence(BaseModel):
    evidence_id: EvidenceId
    source_type: SourceType
    claim: str
    confidence: Probability
    source_ref: str | None = Field(default=None, exclude_if=lambda value: value is None)
    attributes: dict[str, JsonValue] = Field(default_factory=dict)

    @field_validator("source_ref")
    @classmethod
    def validate_source_ref(cls, value: str | None) -> str:
        if value is None:
            raise ValueError("source_ref must be a string when provided")
        return value


RiskLevel = Literal["low", "medium", "high", "unknown"]


class FraudContribution(BaseModel):
    signal: str = Field(min_length=1)
    weight: Probability
    source: Literal["rule", "model", "llm"]
    evidence_ids: list[EvidenceId]


class FraudAssessment(BaseModel):
    score: Probability
    signals: list[str]
    # Optional only so the organisers' example (which lacks it) still round-trips; the pipeline always sets it.
    risk_level: RiskLevel | None = Field(default=None, exclude_if=lambda value: value is None)
    contributions: list[FraudContribution] = Field(default_factory=list, exclude_if=lambda value: not value)


class Finding(BaseModel):
    code: str = Field(min_length=1)
    severity: Literal["material", "minor", "info"]
    message: str = Field(min_length=1)
    evidence_ids: list[EvidenceId]


class ConsistencyAssessment(BaseModel):
    status: Literal["consistent", "ambiguous", "inconsistent"]
    issues: list[str]
    findings: list[Finding] = Field(default_factory=list, exclude_if=lambda value: not value)


class EvidenceStore(BaseModel):
    """Validated evidence and assessments passed to the arbiter."""

    claim_id: str
    domain: Literal["auto"]
    evidences: list[Evidence]
    fraud: FraudAssessment
    consistency: ConsistencyAssessment


class AgentOutput(BaseModel):
    """Evidence and errors returned by a specialist for the current claim."""

    evidences: list[Evidence] = Field(default_factory=list)
    errors: list[ErrorState] = Field(default_factory=list)


class Decision(BaseModel):
    claim_id: str
    decision: CoverageDecision
    route: Route
    fraud_score: Probability | None = Field(description="Null when fraud risk is unknown.")
    fraud_signals: list[str] = Field(default_factory=list)
    eligible_amount_eur: Amount | None = None
    citations: list[str]
    confidence: Probability
    explanation: str

    @computed_field
    @property
    def needs_human_review(self) -> bool:
        return self.route != "automatic"


class ClaimState(BaseModel):
    """Working state that accumulates specialist outputs and a final decision."""

    claim_dir: Path | None = None
    claim_id: str | None = None
    domain: Literal["auto"] | None = None
    evidences: Annotated[list[Evidence], add] = Field(default_factory=list)
    errors: Annotated[list[ErrorState], add] = Field(default_factory=list)
    fraud: FraudAssessment | None = None
    consistency: ConsistencyAssessment | None = None
    decision: Decision | None = None
