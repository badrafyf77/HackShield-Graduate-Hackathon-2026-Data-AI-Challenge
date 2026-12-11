"""Checks for decision and customer-facing output before publication."""

from unicodedata import category, normalize

from pydantic import ValidationError

from vericlaim.agents.arbiter import citation_index
from vericlaim.routing import changed_automatic_clauses
from vericlaim.schemas import Decision, ErrorState, Evidence

ACCUSATORY_WORDS = frozenset({
    "fraud", "frauds", "fraudulent", "fraude", "fraudes", "fraudeur", "fraudeuse", "frauduleux",
    "frauduleuse", "lie", "lies", "lied", "liar", "liars", "lying", "mensonge", "menteur",
    "menteuse", "fake", "faux", "falsified", "falsifie",
})


def accusing_words(text: str) -> frozenset[str]:
    plain = normalize("NFKD", text.casefold())
    words = "".join(char if char.isalnum() else " " for char in plain if category(char) != "Mn").split()
    return ACCUSATORY_WORDS.intersection(words)


def valid_decision_output(payload: object, claim_id: str) -> bool:
    try:
        if isinstance(payload, Decision):
            # Revalidate the values even if a collaborator constructed or copied the model without validation.
            fields = payload.model_dump(exclude_computed_fields=True, warnings=False)
        else:
            fields = payload
        decision = Decision.model_validate(fields, strict=True)
    except ValidationError:
        return False
    if decision.claim_id != claim_id or not decision.explanation.strip():
        return False
    if decision.route == "automatic":
        return ((decision.decision == "covered" and decision.eligible_amount_eur is not None)
                or (decision.decision == "not_covered" and decision.eligible_amount_eur is None))
    return decision.decision == "covered" or decision.eligible_amount_eur is None


def valid_letter_output(text: object) -> bool:
    return isinstance(text, str) and bool(text.strip())


def decision_wording_blocked(decision: Decision) -> bool:
    return any(accusing_words(text) for text in (decision.explanation, *decision.fraud_signals))


def letter_wording_blocked(text: str, claim_id: str) -> bool:
    # Identifiers are metadata in the fixed letter template, not a statement about the claimant.
    body = "\n".join(line for line in text.splitlines() if line.strip() != f"Claim reference {claim_id}")
    return bool(accusing_words(body))


def citation_block(decision: Decision, evidence: list[Evidence]) -> tuple[str, list[str]] | None:
    citations = set(decision.citations)
    if not citations <= citation_index(evidence).keys():
        return "A required citation could not be verified.", []
    if decision.route == "automatic":
        complete = ({"C-01", "C-05"} <= citations if decision.decision == "covered"
                    else bool({"C-01", "C-02"} & citations))
        if not complete:
            return "The automatic decision lacks required policy citations.", []
    if changed := changed_automatic_clauses(decision, [item for item in evidence if item.source_type == "contract"]):
        return "The cited policy wording differs from the automatic rule and requires review.", changed
    return None


class RejectedOutput(Exception):
    def __init__(self, error: ErrorState):
        super().__init__(error.value)
        self.error = error
