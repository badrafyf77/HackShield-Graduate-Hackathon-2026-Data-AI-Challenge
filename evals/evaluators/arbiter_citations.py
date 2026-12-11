"""Replay the pipeline's citation validator on saved arbiter judgments."""

from pydantic import ValidationError

from vericlaim.agents.arbiter import Judgment, citation_problems
from vericlaim.schemas import EvidenceStore


def evaluate(event: dict, store: EvidenceStore | None, *, skipped: bool) -> dict:
    calls = [call for call in event.get("llm_calls", []) if call.get("program") == "Arbitrate"]
    total = event.get("attempts") or len(calls)
    decisions, problems = [], []
    invalid, malformed, valid = 0, 0, 0
    validated_decision = None
    for call in calls if not skipped and store is not None else ():
        try:
            judgment = Judgment.model_validate((call.get("outputs") or {}).get("judgment"))
        except ValidationError:
            malformed += 1
            continue
        decisions.append(judgment.decision)
        if failures := citation_problems(judgment, store):
            invalid += 1
            problems.extend(failures)
        else:
            valid += 1
            validated_decision = judgment.decision

    if skipped or not total:
        outcome = "skipped"
    elif len(calls) != total or store is None:
        outcome = "unavailable"
    elif valid:
        outcome = "first_pass" if total == 1 else "recovered"
    else:
        outcome = "exhausted" if total >= 3 else "unresolved"
    return {
        "outcome": outcome, "attempts": total if outcome != "skipped" else 0,
        "parsed_decisions": decisions, "validated_decision": validated_decision, "invalid_attempts": invalid,
        "malformed_attempts": malformed, "valid_attempts": valid,
        "problems": list(dict.fromkeys(problems)),
    }
