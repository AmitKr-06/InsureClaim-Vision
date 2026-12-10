"""
Database tests on an in-memory SQLite database (no server needed).
They check the rules that matter: assessments are never overwritten, reviews do not change the model output,
every action leaves an audit entry, and duplicates and bad decisions are refused.
"""
import pytest
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError

from api.db.crud import add_image, add_review, create_claim, list_assessments, save_assessment
from api.db.models import AdjusterReview, AuditLog, DamageDetection
from api.db.session import init_db, make_engine, make_session_factory

# A result shaped like ClaimPipeline.assess() output.
RESULT = {
    "status": "ok", "decision": "advisory_only", "adjuster_review_required": True, "image": "a.jpg",
    "gate": {"outcome": "continue_to_severity", "reason": "x", "manual_review": False},
    "severity_assessment": {
        "triage_tier": "human_review", "risk_score": 0.22, "severity_class": "minor", "expected_multiplier": 1.28,
        "cost_estimate": {"plain": {"low": 7150, "high": 10725}, "merged": {"low": 7150, "high": 10725},
                          "primary": "plain", "currency": "INR"},
        "detections": [{"class": "dent", "confidence": 0.62, "bbox": [0.27, 0.25, 0.23, 0.17]},
                       {"class": "scratch", "confidence": 0.31, "bbox": [0.54, 0.48, 0.08, 0.13]}],
    },
    "model_versions": {"damage_yolo_sha256": "22c87876dcf7"}, "disclaimer": "Advisory only",
}


@pytest.fixture
def db():
    engine = make_engine("sqlite://")
    init_db(engine)
    with make_session_factory(engine)() as session:
        yield session


@pytest.fixture
def image(db):
    claim = create_claim(db, "adj-1", "CLM-001", "CUST-9", {"make": "Maruti"})
    return add_image(db, "adj-1", claim.claim_id, "uploads/a.jpg", "a.jpg", "ab" * 32, 1234, 1000, 667)


def test_assessment_stores_summary_boxes_and_full_result(db, image):
    a = save_assessment(db, image, RESULT)
    assert (a.outcome, a.triage_tier, a.cost_low_inr, a.cost_high_inr, a.detection_count) == \
           ("continue_to_severity", "human_review", 7150, 10725, 2)
    assert a.result == RESULT
    boxes = db.scalars(select(DamageDetection).where(DamageDetection.assessment_id == a.assessment_id)).all()
    assert sorted(b.damage_class for b in boxes) == ["dent", "scratch"]


def test_a_new_run_adds_a_row_and_keeps_the_old_one(db, image):
    first = save_assessment(db, image, RESULT)
    second = save_assessment(db, image, {**RESULT, "gate": {**RESULT["gate"], "outcome": "manual_review"}})
    history = list_assessments(db, image.claim_id)
    assert len(history) == 2 and first.assessment_id != second.assessment_id
    assert {a.outcome for a in history} == {"continue_to_severity", "manual_review"}


def test_review_leaves_the_model_output_unchanged(db, image):
    a = save_assessment(db, image, RESULT)
    add_review(db, "adj-7", a.assessment_id, "approve", comments="looks right",
               override_cost_low_inr=9000, override_cost_high_inr=12000, override_reason="garage quote")
    db.refresh(a)
    assert (a.cost_low_inr, a.cost_high_inr) == (7150, 10725) and a.result == RESULT
    review = db.scalars(select(AdjusterReview)).one()
    assert (review.reviewer_id, review.override_cost_low_inr) == ("adj-7", 9000)


def test_override_without_a_reason_is_refused(db, image):
    a = save_assessment(db, image, RESULT)
    with pytest.raises(ValueError):
        add_review(db, "adj-7", a.assessment_id, "approve", override_severity="severe")


def test_unknown_decision_is_refused(db, image):
    a = save_assessment(db, image, RESULT)
    with pytest.raises(ValueError):
        add_review(db, "adj-7", a.assessment_id, "auto_approved")


def test_every_action_leaves_an_audit_entry(db, image):
    a = save_assessment(db, image, RESULT)
    add_review(db, "adj-7", a.assessment_id, "escalate")
    actions = [(row.actor, row.action) for row in db.scalars(select(AuditLog).order_by(AuditLog.audit_id))]
    assert actions == [("adj-1", "claim_created"), ("adj-1", "image_uploaded"),
                       ("system", "assessment_created"), ("adj-7", "review_added")]


def test_duplicate_claim_number_and_duplicate_image_are_refused(db, image):
    with pytest.raises(IntegrityError):
        create_claim(db, "adj-1", "CLM-001")
    db.rollback()
    with pytest.raises(IntegrityError):
        add_image(db, "adj-1", image.claim_id, "uploads/b.jpg", "b.jpg", "ab" * 32, 99)


def test_error_result_is_stored_without_gate_or_boxes(db, image):
    error = {"status": "error", "decision": "advisory_only", "error": "processing_failed", "message": "boom",
             "model_versions": {"damage_yolo_sha256": "22c87876dcf7"}}
    a = save_assessment(db, image, error)
    assert a.status == "error" and a.outcome is None and a.detection_count == 0