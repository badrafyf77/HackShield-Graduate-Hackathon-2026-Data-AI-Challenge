import math
import sys
from importlib.util import find_spec

import pytest

from test_interfaces import _store
from vericlaim.agents.fraud import PRIOR_WEIGHT_CAP, score_fraud
from vericlaim.models import fraud_prior
from vericlaim.schemas import ConsistencyAssessment, Evidence

CLEAN = ConsistencyAssessment(status="consistent", issues=[])


def _form(key, **attributes):
    return Evidence(evidence_id=f"ev-form-{key}", source_type="form", claim=key, attributes=attributes, confidence=1)


@pytest.mark.parametrize("position", range(4))
def test_official_claims_abstain_without_history(position, monkeypatch):
    store = _store(position)

    def fail():
        pytest.fail("The model must not load without claim history")

    monkeypatch.setattr(fraud_prior, "_load_prior", fail)
    result = score_fraud(store.evidences, CLEAN)
    assert (result.score, result.risk_level, result.contributions) == (0, "low", [])


def test_empty_history_abstains(monkeypatch):
    monkeypatch.setattr(fraud_prior, "_load_prior", lambda: pytest.fail("Empty history should abstain"))
    result = score_fraud([_form("claim-history", past_claims=None)], CLEAN)
    assert result.score == 0
    assert result.signals == []


@pytest.mark.parametrize(("coverage", "deductible", "code", "encoded"), [
    (["third_party_liability"], 0, 0.0, 300.0),
    (["collision_damage"], 500, 1.0, 500.0),
    (["collision_damage", "glass"], 750, 2.0, 700.0),
])
def test_bridge_clamps_training_range_and_cites_the_input_facts(coverage, deductible, code, encoded, monkeypatch):
    evidence = [
        _form("claim-history", past_claims=0, police_report=False),
        _form("policy-period", effective_from="2026-01-01"),
        _form("incident-date", incident_date="2026-02-01"),
        _form("declared-at", declared_at="2026-11-18"),
        _form("policy-coverage", coverage=coverage),
        _form("policy-deductible", deductible_eur=deductible),
    ]
    manifest = {
        "features": ["base_policy", "deductible", "days_policy_accident", "days_policy_claim",
                     "past_claims", "police_report", "witness"],
        "calibration": {"x": [0.0, 1.0], "y": [0.1, 0.9]},
        "threshold_fraud_review": 0.15,
    }

    class Model:
        def predict(self, row, *, num_threads):
            assert num_threads == 1
            values = row[0].tolist()
            assert values[:-1] == [code, encoded, 31.0, 45.0, 0.0, 0.0]
            assert math.isnan(values[-1])
            return [0.95]

    monkeypatch.setattr(fraud_prior, "_load_prior", lambda: (manifest, [Model()]))
    result = score_fraud(evidence, CLEAN)
    (contribution,) = result.contributions
    assert (result.score, result.risk_level) == (PRIOR_WEIGHT_CAP, "medium")
    assert contribution.source == "model"
    assert contribution.weight == PRIOR_WEIGHT_CAP
    assert set(contribution.evidence_ids) == {item.evidence_id for item in evidence}


def test_prior_below_calibrated_threshold_keeps_low_risk(monkeypatch):
    manifest = {
        "features": ["past_claims"], "calibration": {"x": [0, 1], "y": [0, 1]}, "threshold_fraud_review": 0.15,
    }

    class Model:
        def predict(self, row, *, num_threads):
            return [0.07]

    monkeypatch.setattr(fraud_prior, "_load_prior", lambda: (manifest, [Model()]))
    result = score_fraud([_form("claim-history", past_claims=0)], CLEAN)
    assert (result.score, result.risk_level, result.contributions) == (0, "low", [])


def test_missing_optional_model_falls_back_to_rules(monkeypatch):
    def unavailable():
        raise ImportError("lightgbm")

    monkeypatch.setattr(fraud_prior, "_load_prior", unavailable)
    store = _store(2)
    result = score_fraud([*store.evidences, _form("claim-history", past_claims=0)], store.consistency)
    assert result.risk_level == "high"
    assert all(item.source == "rule" for item in result.contributions)
    assert "signal was unavailable" in result.signals[-1]


@pytest.mark.skipif(find_spec("lightgbm") is None, reason="needs the fraud extra")
def test_real_prior_never_loads_lightgbm_into_the_pipeline_process():
    """LightGBM next to torch aborts the process on macOS (OMP Error #15), so it must stay in its worker."""
    store = _store(0)
    history = _form("claim-history", past_claims=2, police_report=False, fault_policyholder=True, vehicle_age_years=7)
    result = score_fraud([*store.evidences, history], CLEAN)
    assert 0 <= result.score <= 0.95
    assert "lightgbm" not in sys.modules
