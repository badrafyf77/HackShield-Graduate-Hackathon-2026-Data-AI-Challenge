"""Score vision and detector severity independently."""

from evals.vision_metrics import SEVERITIES, llm_severity


def evaluate(expected: str, attributes: dict) -> dict[str, bool | None]:
    predicted = {"llm": llm_severity(attributes), "yolo": attributes.get("detector_severity")}
    return {model: value == expected if value in SEVERITIES else None for model, value in predicted.items()}
