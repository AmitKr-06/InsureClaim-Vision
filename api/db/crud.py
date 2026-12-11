"""
The basic database operations. Every operation that changes data also writes its audit entry in the same
commit, so the audit log cannot miss an action.

  create_claim, add_image      who opened the claim and who uploaded the photo
  save_assessment              stores one model run (always a NEW row) with its boxes
  add_review                   stores the adjuster's decision; the assessment row is never touched
  list_assessments             the history of a claim, newest first
"""
from typing import Dict, List, Optional

from sqlalchemy import select
from sqlalchemy.orm import Session

from api.db.models import REVIEW_DECISIONS, AdjusterReview, Assessment, AuditLog, Claim, ClaimImage, DamageDetection


# Adds one audit entry to the current transaction (the caller commits).
def _audit(db: Session, actor: str, action: str, entity_type: str, entity_id: str, details: Optional[Dict] = None) -> None:
    db.add(AuditLog(actor=actor, action=action, entity_type=entity_type, entity_id=entity_id, details=details))


def create_claim(db: Session, actor: str, claim_number: str, customer_reference: Optional[str] = None,
                 vehicle_details: Optional[Dict] = None) -> Claim:
    claim = Claim(claim_number=claim_number, customer_reference=customer_reference, vehicle_details=vehicle_details)
    db.add(claim)
    db.flush()                                                         # gives the claim its id
    _audit(db, actor, "claim_created", "claim", claim.claim_id, {"claim_number": claim_number})
    db.commit()
    return claim


def add_image(db: Session, actor: str, claim_id: str, storage_path: str, original_filename: str, sha256: str,
              file_bytes: int, width: Optional[int] = None, height: Optional[int] = None) -> ClaimImage:
    image = ClaimImage(claim_id=claim_id, storage_path=storage_path, original_filename=original_filename,
                       sha256=sha256, file_bytes=file_bytes, width=width, height=height)
    db.add(image)
    db.flush()
    _audit(db, actor, "image_uploaded", "image", image.image_id, {"claim_id": claim_id, "sha256": sha256})
    db.commit()
    return image


# Stores one pipeline result (the dict from ClaimPipeline.assess) as a new assessment with its boxes.
def save_assessment(db: Session, image: ClaimImage, result: Dict, actor: str = "system") -> Assessment:
    severity = result.get("severity_assessment") or {}
    cost = (severity.get("cost_estimate") or {}).get("plain")
    gate = result.get("gate") or {}

    assessment = Assessment(
        claim_id=image.claim_id, image_id=image.image_id, status=result["status"],
        outcome=gate.get("outcome"), manual_review=gate.get("manual_review"),
        triage_tier=severity.get("triage_tier"), risk_score=severity.get("risk_score"),
        severity_class=severity.get("severity_class"), expected_multiplier=severity.get("expected_multiplier"),
        cost_low_inr=cost["low"] if cost else None, cost_high_inr=cost["high"] if cost else None,
        detection_count=len(severity.get("detections", [])), result=result, model_versions=result["model_versions"],
    )
    db.add(assessment)
    db.flush()
    for d in severity.get("detections", []):
        x, y, w, h = d["bbox"]
        db.add(DamageDetection(assessment_id=assessment.assessment_id, damage_class=d["class"],
                               confidence=d["confidence"], bbox_x=x, bbox_y=y, bbox_w=w, bbox_h=h))
    _audit(db, actor, "assessment_created", "assessment", assessment.assessment_id,
           {"image_id": image.image_id, "outcome": assessment.outcome, "status": assessment.status})
    db.commit()
    return assessment


# Stores an adjuster's decision. Overrides are separate columns: the model output stays as it was.
def add_review(db: Session, actor: str, assessment_id: str, decision: str, comments: Optional[str] = None,
               override_severity: Optional[str] = None, override_cost_low_inr: Optional[int] = None,
               override_cost_high_inr: Optional[int] = None, override_reason: Optional[str] = None) -> AdjusterReview:
    if decision not in REVIEW_DECISIONS:
        raise ValueError(f"decision must be one of {REVIEW_DECISIONS}, got {decision!r}")
    if (override_severity or override_cost_low_inr or override_cost_high_inr) and not override_reason:
        raise ValueError("an override needs a reason")
    review = AdjusterReview(assessment_id=assessment_id, reviewer_id=actor, decision=decision, comments=comments,
                            override_severity=override_severity, override_cost_low_inr=override_cost_low_inr,
                            override_cost_high_inr=override_cost_high_inr, override_reason=override_reason)
    db.add(review)
    db.flush()
    _audit(db, actor, "review_added", "assessment", assessment_id,
           {"review_id": review.review_id, "decision": decision, "override": bool(override_reason)})
    db.commit()
    return review


# All assessments of a claim, newest first.
def list_assessments(db: Session, claim_id: str) -> List[Assessment]:
    query = select(Assessment).where(Assessment.claim_id == claim_id).order_by(Assessment.created_at.desc())
    return list(db.scalars(query))


# Getters used by the routes.
def get_claim(db: Session, claim_id: str) -> Optional[Claim]:
    return db.get(Claim, claim_id)


def get_image(db: Session, image_id: str) -> Optional[ClaimImage]:
    return db.get(ClaimImage, image_id)


def get_assessment(db: Session, assessment_id: str) -> Optional[Assessment]:
    return db.get(Assessment, assessment_id)


# The copy of this exact file (same hash) already stored for this claim, if any.
def find_image(db: Session, claim_id: str, sha256: str) -> Optional[ClaimImage]:
    query = select(ClaimImage).where(ClaimImage.claim_id == claim_id, ClaimImage.sha256 == sha256)
    return db.scalars(query).first()


# The most recently uploaded image of a claim.
def latest_image(db: Session, claim_id: str) -> Optional[ClaimImage]:
    query = select(ClaimImage).where(ClaimImage.claim_id == claim_id).order_by(ClaimImage.uploaded_at.desc())
    return db.scalars(query).first()


def list_reviews(db: Session, assessment_id: str) -> List[AdjusterReview]:
    query = select(AdjusterReview).where(AdjusterReview.assessment_id == assessment_id).order_by(AdjusterReview.reviewed_at)
    return list(db.scalars(query))


# List claims, newest first (used by the dashboard).
def list_claims(db: Session, limit: int = 100, offset: int = 0) -> List[Claim]:
    query = select(Claim).order_by(Claim.created_at.desc()).limit(limit).offset(offset)
    return list(db.scalars(query))