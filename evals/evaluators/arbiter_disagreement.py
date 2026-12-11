"""Score the arbiter's parsed decisions against the rules and expected coverage."""


def evaluate(decisions: list[str], rules: str | None) -> dict:
    return {
        "rules_decision": rules,
        "parsed_attempts": len(decisions),
        "wrong_attempts": sum(decision != rules for decision in decisions),
        "disagreed_with_rules": any(decision != rules for decision in decisions) if decisions else None,
    }
