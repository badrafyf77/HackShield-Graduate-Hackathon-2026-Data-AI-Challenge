"""Score labelled parts and check the shape of unlabelled vision observations."""

from vericlaim.agents.parts import Part

PARTS = {part.value for part in Part}


def valid_parts(attributes: dict) -> bool:
    parts = attributes.get("parts")
    return isinstance(parts, list) and all(isinstance(part, str) and part in PARTS for part in parts)


def evaluate(expected: str | None, attributes: dict) -> bool | None:
    if attributes.get("analysis") != "vision" or not valid_parts(attributes):
        return None
    parts = attributes["parts"]
    return expected in parts if expected is not None else not parts
