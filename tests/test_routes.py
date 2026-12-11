"""
Tests for the claim, assessment and decision routes. The real models load once for the whole module (about 20 seconds);
the database is in memory and the upload folder is temporary (see conftest.py).
"""
import io
from typing import get_args

import pytest
from fastapi.testclient import TestClient
from PIL import Image
from sqlalchemy import select

from api.db.models import REVIEW_DECISIONS, AuditLog
from api.main import app
from api.schemas import ReviewIn
from src.constants import ALL_OUTCOMES, DATA_DIR

CARDD_TEST = DATA_DIR / "processed" / "cardd_yolo" / "images" / "test"
ADJUSTER = {"X-Actor-ID": "adj-1"}


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as test_client:
        yield test_client


# Bytes of a real CarDD photo, or a skip when the data is not on this machine.
def _photo(index: int = 0):
    files = sorted(CARDD_TEST.glob("*.jpg"))
    if len(files) <= index:
        pytest.skip("CarDD images not available")
    return files[index].name, files[index].read_bytes()


def _new_claim(client, number):
    response = client.post("/api/v1/claims", json={"claim_number": number, "customer_reference": "CUST-1"}, headers=ADJUSTER)
    assert response.status_code == 201
    return response.json()["claim_id"]


def _upload(client, claim_id, name, data):
    return client.post(f"/api/v1/claims/{claim_id}/images", files={"file": (name, data, "image/jpeg")}, headers=ADJUSTER)


def test_review_decisions_match_the_database():
    assert set(get_args(ReviewIn.model_fields["decision"].annotation)) == set(REVIEW_DECISIONS)


def test_create_and_read_claim(client):
    claim_id = _new_claim(client, "T-001")
    assert client.get(f"/api/v1/claims/{claim_id}").json()["claim_number"] == "T-001"
    assert client.post("/api/v1/claims", json={"claim_number": "T-001"}, headers=ADJUSTER).status_code == 409
    assert client.post("/api/v1/claims", json={"claim_number": "T-002"}).status_code == 422       # no X-Actor-ID header
    assert client.get("/api/v1/claims/unknown").status_code == 404


def test_image_upload_rules(client):
    claim_id = _new_claim(client, "T-010")
    name, data = _photo()
    first = _upload(client, claim_id, name, data)
    assert first.status_code == 201 and len(first.json()["sha256"]) == 64 and "storage_path" not in first.json()
    assert _upload(client, claim_id, name, data).status_code == 409                                # same file again
    tiny = io.BytesIO()
    Image.new("RGB", (10, 10), (120, 120, 120)).save(tiny, "PNG")
    refused = _upload(client, claim_id, "tiny.png", tiny.getvalue())
    assert refused.status_code == 422 and refused.json()["detail"]["reason_code"] == "too_small"
    assert _upload(client, "unknown", name, data).status_code == 404
    assert len(client.get(f"/api/v1/claims/{claim_id}").json()["images"]) == 1


def test_assess_keeps_history_newest_first(client):
    claim_id = _new_claim(client, "T-020")
    assert client.post(f"/api/v1/claims/{claim_id}/assess", headers=ADJUSTER).status_code == 404   # no image yet
    name, data = _photo()
    _upload(client, claim_id, name, data)

    first = client.post(f"/api/v1/claims/{claim_id}/assess", headers=ADJUSTER)
    assert first.status_code == 200
    assert first.json()["result"]["gate"]["outcome"] in ALL_OUTCOMES
    assert first.json()["result"]["decision"] == "advisory_only" and first.json()["result"]["image"] == name
    second = client.post(f"/api/v1/claims/{claim_id}/assess", headers=ADJUSTER)

    history = client.get(f"/api/v1/claims/{claim_id}/assessments").json()
    assert [h["assessment_id"] for h in history] == [second.json()["assessment_id"], first.json()["assessment_id"]]
    assert client.get(f"/api/v1/claims/{claim_id}/assessment").json()["assessment_id"] == second.json()["assessment_id"]
    assert client.get(f"/api/v1/assessments/{first.json()['assessment_id']}").status_code == 200


def test_an_image_of_another_claim_is_refused(client):
    claim_a, claim_b = _new_claim(client, "T-030"), _new_claim(client, "T-031")
    name, data = _photo()
    image_id = _upload(client, claim_a, name, data).json()["image_id"]
    response = client.post(f"/api/v1/claims/{claim_b}/assess", json={"image_id": image_id}, headers=ADJUSTER)
    assert response.status_code == 404


def test_review_flow_and_audit_trail(client):
    claim_id = _new_claim(client, "T-040")
    name, data = _photo()
    image_id = _upload(client, claim_id, name, data).json()["image_id"]
    assessment = client.post(f"/api/v1/claims/{claim_id}/assess", headers=ADJUSTER).json()
    assessment_id = assessment["assessment_id"]
    review_url = f"/api/v1/assessments/{assessment_id}/review"

    reviewer = {"X-Actor-ID": "adj-7"}
    assert client.post(review_url, json={"decision": "approved"}, headers=reviewer).status_code == 422        # not an allowed decision
    assert client.post(review_url, json={"decision": "approve", "override_severity": "severe"}, headers=reviewer).status_code == 422   # no reason
    assert client.post(review_url, json={"decision": "approve", "override_cost_low_inr": 9, "override_cost_high_inr": 1,
                                         "override_reason": "x"}, headers=reviewer).status_code == 422       # low above high
    assert client.post("/api/v1/assessments/unknown/review", json={"decision": "approve"}, headers=reviewer).status_code == 404

    done = client.post(review_url, json={"decision": "escalate", "override_severity": "severe",
                                         "override_reason": "frame damage visible"}, headers=reviewer)
    assert done.status_code == 201 and done.json()["reviewer_id"] == "adj-7"
    assert len(client.get(f"/api/v1/assessments/{assessment_id}/reviews").json()) == 1
    assert client.get(f"/api/v1/assessments/{assessment_id}").json()["result"] == assessment["result"]   # model output unchanged

    with client.app.state.session_factory() as db:
        rows = db.scalars(select(AuditLog).where(AuditLog.entity_id.in_([claim_id, image_id, assessment_id]))
                          .order_by(AuditLog.audit_id)).all()
    assert [(r.actor, r.action) for r in rows] == [("adj-1", "claim_created"), ("adj-1", "image_uploaded"),
                                                  ("adj-1", "assessment_created"), ("adj-7", "review_added")]