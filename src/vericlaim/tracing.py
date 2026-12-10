"""Per-node trace log: every LLM call (what the model saw and said) and every model or tool error with its traceback."""

import json
import traceback
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from hashlib import sha256
from time import perf_counter
from typing import Any

import dspy

_LOG: ContextVar[dict[str, list] | None] = ContextVar("vericlaim_trace_log", default=None)


@contextmanager
def collect() -> Iterator[dict[str, list]]:
    """Collect the LLM calls and errors recorded while one graph node runs."""
    log: dict[str, list] = {"llm_calls": [], "exceptions": []}
    token = _LOG.set(log)
    try:
        yield log
    finally:
        _LOG.reset(token)


def record_exception(where: str) -> None:
    """Call inside an `except` block: keeps the traceback that the node itself turns into a safe fallback."""
    if (log := _LOG.get()) is not None:
        log["exceptions"].append({"where": where, "traceback": traceback.format_exc()})


def prompt_version(predict: dspy.Predict) -> str:
    """Hash of the signature (instructions, fields, output types) and any compiled demos."""
    state = predict.dump_state()
    state.pop("lm", None)
    types = {name: repr(field.annotation) for name, field in predict.signature.fields.items()}
    return sha256(json.dumps([state, types], sort_keys=True, default=str).encode()).hexdigest()[:12]


def _part(part: Any) -> Any:
    if getattr(part, "type", None) == "text":
        return part.text
    data = getattr(part, "data", None)
    # Images are kept out of the trace; the hash ties the call to the saved image-<n>.png.
    return {"type": getattr(part, "type", "unknown"), "sha256": sha256(str(data).encode()).hexdigest() if data else None}


def _prompt(entry: dict) -> list[dict]:
    request = entry.get("request")
    if request is None:
        return entry.get("messages") or []
    messages = [{"role": "system", "content": [request.system]}] if getattr(request, "system", None) else []
    return messages + [{"role": message.role, "content": [_part(part) for part in message.parts]}
                       for message in request.messages]


def _reasoning(entry: dict) -> str | None:
    message = getattr(entry.get("response"), "message", None)
    thoughts = [part.text for part in getattr(message, "parts", ()) if getattr(part, "type", None) == "thinking"]
    return "\n".join(thoughts) or None


def _plain(value: Any) -> Any:
    if hasattr(value, "model_dump"):
        return value.model_dump(mode="json")
    return value if isinstance(value, str | int | float | bool | type(None) | list | dict) else repr(value)


def call(program: str, predict: dspy.Predict, lm: dspy.BaseLM, **inputs: Any) -> dspy.Prediction:
    """Run one DSPy program and log the exact prompt, the raw and parsed answer, tokens, cost and latency."""
    local = lm.copy()  # a copy has its own history, so parallel nodes never read each other's calls
    start = perf_counter()
    prediction, error = None, None
    try:
        with dspy.context(lm=local, adapter=dspy.JSONAdapter()):
            prediction = predict(**inputs)
        return prediction
    except Exception:
        error = traceback.format_exc()
        raise
    finally:
        if (log := _LOG.get()) is not None:
            entries = local.history
            costs = [entry.get("cost") for entry in entries]
            log["llm_calls"].append({
                "program": program,
                "prompt_version": prompt_version(predict),
                "model": getattr(lm, "model", None),
                "served_model": entries[-1].get("response_model") if entries else None,
                "prompt": _prompt(entries[-1]) if entries else None,
                "response": getattr(entries[-1].get("response"), "text", None) if entries else None,
                "reasoning": _reasoning(entries[-1]) if entries else None,
                "outputs": {key: _plain(value) for key, value in prediction.items()} if prediction is not None else None,
                "usage": [entry.get("usage") for entry in entries],
                "lm_requests": len(entries),
                "cost_usd": sum(costs) if costs and None not in costs else None,
                "latency_ms": round((perf_counter() - start) * 1000, 1),
                "error": error,
            })
