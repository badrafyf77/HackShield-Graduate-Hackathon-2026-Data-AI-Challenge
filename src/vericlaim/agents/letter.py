"""Write a neutral, claimant-facing update from the settled decision."""

from collections.abc import Callable

import dspy
from dspy.utils.exceptions import AdapterParseError, DSPyError
from pydantic import ValidationError

from vericlaim.guardrails import RejectedOutput, accusing_words, valid_letter_output
from vericlaim.schemas import Decision, ErrorState
from vericlaim import tracing

LetterWriter = Callable[[Decision], str]


def draft_letter(decision: Decision) -> str:
    if decision.decision == "covered":
        body = "Your claim is covered."
        if decision.eligible_amount_eur is not None:
            body += f" The eligible payment is EUR {decision.eligible_amount_eur:,.2f} after the deductible."
    elif decision.decision == "not_covered":
        body = "The documents and policy terms reviewed do not support coverage for this claim."
    elif decision.route == "fraud_review":
        body = "We need to clarify discrepancies in the information provided before we can reach a decision."
    else:
        body = "Your claim needs additional review before we can reach a decision."
    return f"# Claim update\n\nClaim reference {decision.claim_id}\n\n{body}\n"


class DraftLetter(dspy.Signature):
    """Draft a neutral opening sentence for a claim update.

    Use only the status provided. Avoid amounts, policy terms, findings,
    accusations, promises, and new instructions. Return a single sentence.
    """

    status: str = dspy.InputField()
    opening: str = dspy.OutputField()


def dspy_letter_writer(lm: dspy.BaseLM) -> LetterWriter:
    predict = dspy.Predict(DraftLetter)

    def write(decision: Decision) -> str:
        template = draft_letter(decision)
        try:
            opening = tracing.call("DraftLetter", predict, lm, status=decision.decision).opening
        except (AdapterParseError, ValidationError):
            tracing.record_exception("letter writer")
            raise RejectedOutput(ErrorState.OUTPUT_SCHEMA_INVALID) from None
        except (DSPyError, TimeoutError):
            tracing.record_exception("letter writer")
            return template
        if not valid_letter_output(opening):
            raise RejectedOutput(ErrorState.OUTPUT_SCHEMA_INVALID)
        opening = opening.strip()
        if accusing_words(opening):
            raise RejectedOutput(ErrorState.ACCUSATORY_OUTPUT)
        allowed_openings = {"thank you for submitting your claim.", "thank you for providing your claim information."}
        if opening.casefold() not in allowed_openings:
            return template
        title, reference, body = template.split("\n\n", maxsplit=2)
        return f"{title}\n\n{reference}\n\n{opening}\n\n{body}"

    return write
