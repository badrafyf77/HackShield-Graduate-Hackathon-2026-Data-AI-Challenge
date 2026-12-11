"""Exercise submitted attachments through the portal and the actual review queue."""

import json
from uuid import uuid4

import pytest

pytest.importorskip("starlette")

from starlette.testclient import TestClient

from app import customer_portal, demo_runner


@pytest.fixture()
def portal(tmp_path, monkeypatch):
    monkeypatch.setattr(demo_runner, "WORK", tmp_path)
    execute = demo_runner.execute

    def run_locally(folder, *, live, **kwargs):
        assert live, "The customer portal must request the full pipeline."
        return execute(folder, live=False, **kwargs)

    monkeypatch.setattr(demo_runner, "execute", run_locally)
    with TestClient(customer_portal.app, base_url="http://localhost") as client:
        yield client


def _details():
    return {
        "request_id": str(uuid4()),
        "policy_id": "POL-SYN-AUTO-001",
        "incident_date": "2026-11-17",
        "incident_type": "collision",
        "description": "There was damage to the left door from a collision while parking.",
        "estimated_amount_eur": "1850",
    }


def test_submission_reaches_reviewer_once_and_returns_a_customer_receipt(portal):
    photo = portal.get("/api/sample/photo")
    estimate = portal.get("/api/examples/straightforward/estimate")
    assert photo.status_code == estimate.status_code == 200
    payload = _details()
    payload["incident_type"] = "glass"
    payload["description"] = "The side window cracked while the car was parked."
    files = {"photos": ("damage.jpg", photo.content), "estimate": ("estimate.txt", estimate.content)}

    response = portal.post("/api/claims", data=payload, files=files)
    assert response.status_code == 201
    reference = "CLM-" + payload["request_id"].replace("-", "").upper()
    assert response.json() == {"reference": reference, "status": "in_review"}
    assert portal.post("/api/claims", data=payload, files=files).json() == response.json()
    case, = demo_runner.pending(work=demo_runner.WORK)
    assert case.name == reference
    assert demo_runner.load(case)["inputs"].joinpath("attachment-1.jpg").read_bytes() == photo.content


def test_corrupt_photo_stays_out_of_review_queue(portal):
    files = {"photos": ("broken.png", b"not an image"), "estimate": ("estimate.txt", b"Total: 1850")}
    response = portal.post("/api/claims", data=_details(), files=files)
    assert response.status_code == 422
    assert response.json()["field"] == "photos"
    assert not demo_runner.pending(work=demo_runner.WORK)


@pytest.mark.parametrize(("incident_type", "status"), [("collision", "covered"), ("mechanical_failure", "not_covered")])
def test_portal_streams_customer_checks_then_coverage_result(portal, incident_type, status):
    payload = {**_details(), "incident_type": incident_type}
    files = {
        "photos": ("damage.jpg", portal.get("/api/sample/photo").content),
        "estimate": ("estimate.txt", portal.get("/api/examples/straightforward/estimate").content),
    }
    response = portal.post("/api/claims", data=payload, files=files, headers={"Accept": customer_portal.EVENT_FORMAT})
    assert response.status_code == 200
    assert response.headers["content-type"] == customer_portal.EVENT_FORMAT
    *checks, result = [json.loads(line) for line in response.iter_lines()]
    assert checks[0] == {"type": "check", "name": "intake"}
    assert checks[-1] == {"type": "check", "name": "router"}
    assert all(set(check) == {"type", "name"} and check["type"] == "check" for check in checks)
    assert {"document", "image", "fraud", "evidence_gate", "arbitrate"} <= {check["name"] for check in checks}
    assert result["type"] == "result"
    assert result["data"]["status"] == status
    if status == "covered":
        assert result["data"]["eligible_amount_eur"] == 1550
    else:
        assert "mechanical breakdowns" in result["data"]["reason"]


@pytest.mark.parametrize(("example_id", "expected_route", "expected_decision"), [
    ("straightforward", "automatic", "covered"),
    ("conflicting-dates", "fraud_review", "undetermined"),
    ("missing-information", "human_review", "undetermined"),
    ("mechanical-exclusion", "automatic", "not_covered"),
    ("outside-policy", "automatic", "not_covered"),
])
def test_demo_examples_exercise_distinct_claim_paths(portal, example_id, expected_route, expected_decision):
    catalog = portal.get("/api/examples").json()
    example = next(item for item in catalog if item["id"] == example_id)
    payload = {**example["form"], "request_id": str(uuid4())}
    photo = portal.get("/api/sample/photo")
    estimate = portal.get(f"/api/examples/{example_id}/estimate")
    assert photo.status_code == estimate.status_code == 200
    response = portal.post("/api/claims", data=payload, files={
        "photos": ("damage.jpg", photo.content),
        "estimate": ("estimate.txt", estimate.content),
    })
    assert response.status_code == 201
    reference = response.json()["reference"]
    case, = (demo_runner.WORK / "runs").glob(f"run-*/{reference}")
    decision = demo_runner.read_json(case / "decision.json")
    assert (decision["route"], decision["decision"]) == (expected_route, expected_decision)
