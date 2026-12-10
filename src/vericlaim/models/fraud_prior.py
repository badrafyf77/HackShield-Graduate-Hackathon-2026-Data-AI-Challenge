"""Encode claim evidence for the calibrated LightGBM bridge model."""

import json
from concurrent.futures import ProcessPoolExecutor
from datetime import date
from functools import lru_cache
from multiprocessing import get_context
from pathlib import Path
from typing import NamedTuple

import numpy as np

from vericlaim.schemas import Evidence

ARTIFACTS = Path(__file__).resolve().parents[3] / "artifacts/fraud"
HISTORY_ID = "ev-form-claim-history"
HISTORY_FIELDS = (
    "past_claims", "police_report", "witness", "fault_policyholder",
    "accident_urban", "vehicle_age_years", "address_change_years", "supplements",
)
POLICY_LEVELS = ("Liability", "Collision", "All Perils")
COLLISION = {"collision_damage", "dommages collision"}
ADDITIONAL_COVERAGE = {"theft", "glass", "vol", "bris de glace"}


class Prior(NamedTuple):
    probability: float
    threshold: float
    evidence_ids: list[str]


def _date_feature(items: dict[str, Evidence], evidence_id: str, field: str) -> date | None:
    evidence = items.get(evidence_id)
    value = evidence.attributes.get(field) if evidence else None
    return date.fromisoformat(value) if isinstance(value, str) else None


def _policy_days(start: date | None, event: date | None) -> float:
    return float(min(45, max(0, (event - start).days))) if start and event else np.nan


def _policy_code(coverage: object) -> float:
    if not isinstance(coverage, list) or not coverage:
        return np.nan
    names = {str(name).strip().casefold() for name in coverage}
    if names & COLLISION:
        return float(POLICY_LEVELS.index("All Perils" if names & ADDITIONAL_COVERAGE else "Collision"))
    if names <= {"third_party_liability", "responsabilité civile", "liability"}:
        return float(POLICY_LEVELS.index("Liability"))
    return np.nan


def _features(items: dict[str, Evidence]) -> tuple[dict[str, float], list[str]]:
    history = items[HISTORY_ID]
    period = "ev-form-policy-period"
    incident = "ev-form-incident-date"
    filing = "ev-form-declared-at"
    coverage = "ev-form-policy-coverage"
    deductible = "ev-form-policy-deductible"
    start = _date_feature(items, period, "effective_from")
    raw_deductible = items[deductible].attributes.get("deductible_eur") if deductible in items else None
    features = {
        "days_policy_accident": _policy_days(start, _date_feature(items, incident, "incident_date")),
        "days_policy_claim": _policy_days(start, _date_feature(items, filing, "declared_at")),
        "base_policy": _policy_code(items[coverage].attributes.get("coverage")) if coverage in items else np.nan,
        "deductible": float(min(700, max(300, raw_deductible))) if isinstance(raw_deductible, (int, float)) else np.nan,
    }
    for name in HISTORY_FIELDS:
        value = history.attributes.get(name)
        features[name] = float(value) if isinstance(value, (int, float)) else np.nan

    sources = [HISTORY_ID]
    for column, refs in (
        ("days_policy_accident", (period, incident)), ("days_policy_claim", (period, filing)),
        ("base_policy", (coverage,)), ("deductible", (deductible,)),
    ):
        if np.isfinite(features[column]):
            sources.extend(refs)
    return features, list(dict.fromkeys(sources))


# LightGBM and torch (YOLO) each ship their own libomp; once both start in one process on macOS it aborts
# (OMP Error #15). LightGBM therefore runs in a single spawned worker and never loads in the pipeline process.
WORKER_TIMEOUT_S = 120


@lru_cache(maxsize=1)
def _worker() -> ProcessPoolExecutor:
    return ProcessPoolExecutor(max_workers=1, mp_context=get_context("spawn"))


@lru_cache(maxsize=None)
def _booster(file: str):
    from lightgbm import Booster

    return Booster(model_file=file)


def _booster_signature(file: str) -> tuple[list[str], list]:
    model = _booster(file)
    return model.feature_name(), model.pandas_categorical


def _booster_predict(file: str, rows: list[list[float]], num_threads: int) -> list[float]:
    return _booster(file).predict(np.array(rows), num_threads=num_threads).tolist()


class _IsolatedBooster:
    def __init__(self, file: str):
        self.file = file

    def predict(self, row: np.ndarray, *, num_threads: int) -> list[float]:
        return _worker().submit(_booster_predict, self.file, row.tolist(), num_threads).result(timeout=WORKER_TIMEOUT_S)


@lru_cache(maxsize=1)
def _load_prior():
    manifest = json.loads((ARTIFACTS / "fraud_model_manifest.json").read_text(encoding="utf-8"))
    features = manifest["features"]
    files = [str(ARTIFACTS / member["file"]) for member in manifest["members"]]
    signatures = [_worker().submit(_booster_signature, file).result(timeout=WORKER_TIMEOUT_S) for file in files]
    if not files or any(names != features or categorical != [list(POLICY_LEVELS)] for names, categorical in signatures):
        raise ValueError("The statistical risk model does not match the bridge feature encoding.")
    return manifest, [_IsolatedBooster(file) for file in files]


def calibrated_prior(evidences: list[Evidence]) -> Prior | None:
    items = {item.evidence_id: item for item in evidences}
    history = items.get(HISTORY_ID)
    if history is None or all(history.attributes.get(name) is None for name in HISTORY_FIELDS):
        return None

    features, sources = _features(items)
    manifest, models = _load_prior()
    row = np.array([[features[name] for name in manifest["features"]]])
    mean = float(np.mean([model.predict(row, num_threads=1)[0] for model in models]))
    calibration = manifest["calibration"]
    probability = float(np.interp(mean, calibration["x"], calibration["y"]))
    threshold = float(manifest["threshold_fraud_review"])
    if not (0 <= probability <= 1 and 0 <= threshold <= 1):
        raise ValueError("The statistical risk calibration is invalid.")
    return Prior(probability, threshold, sources)
