"""
Pydantic schemas for the advisory assessment response.

These models define the contract between the pipeline and the API.
Every field matches the Notebook 10 output, with additions for gates
and explicit nullability.

No defaults are hidden: a field that can be absent is Optional and
documented as such.
"""
from datetime import datetime
from typing import Dict, List, Literal, Optional

from pydantic import BaseModel, Field


class GateResult(BaseModel):
    """Output of one input gate (vehicle or damage)."""
    passed: bool
    status: str                                   # e.g. "vehicle_detected", "no_vehicle_detected"
    confidence: Optional[float] = None            # gate confidence if applicable
    message: str = ""
    warnings: List[str] = Field(default_factory=list)


class Detection(BaseModel):
    """One damage detection box."""
    class_id: int
    class_name: str                               # "dent", "scratch", ...
    confidence: float
    bbox: List[float]                             # [x1, y1, x2, y2] normalized 0-1
    area_pct: float                               # box area as % of image


class DamageDetectionResult(BaseModel):
    """All damage boxes from the YOLO detector."""
    total_detections: int
    detections: List[Detection] = Field(default_factory=list)
    detection_status: Literal["damage_detected", "no_damage_detected"]


class RiskAssessment(BaseModel):
    """Binary risk model output and triage tier."""
    score: float                                  # P(moderate_or_severe)
    triage: Literal["low_risk_preliminary", "human_review", "priority_inspection"]
    calibrated: bool = False                      # always False; documented limitation


class SeverityAssessment(BaseModel):
    """3-class severity model output (exploratory)."""
    predicted_class: Literal["minor", "moderate", "severe"]
    class_probs: Dict[str, float]                 # {"minor": 0.6, "moderate": 0.3, "severe": 0.1}
    expected_multiplier: float                    # P(minor)*1.0 + P(mod)*1.6 + P(sev)*2.5
    exploratory: bool = True


class RepairCost(BaseModel):
    """Illustrative INR cost estimate."""
    currency: Literal["INR"] = "INR"
    plain_sum: int                                # sum of per-box cost x multiplier
    merged_sum: int                               # after same-class IoU 0.7 dedup
    lower_bound: int                              # 0.8 x plain_sum
    upper_bound: int                              # 1.2 x plain_sum
    illustrative: bool = True                     # always True; documented limitation


class ModelVersions(BaseModel):
    """Frozen model identifiers for audit and reproducibility."""
    yolo_weights_md5: str
    ultralytics: str
    risk_model: str
    risk_threshold: float
    triage_high_cut: float
    severity_model: str
    config_version: str


class AssessmentResponse(BaseModel):
    """Full advisory response for one image."""
    claim_id: Optional[str] = None
    assessment_id: Optional[str] = None
    assessment_status: Literal["completed", "rejected", "error"]
    decision: Literal["advisory_only"] = "advisory_only"

    gates: Dict[str, GateResult]                  # {"vehicle_gate": ..., "damage_gate": ...}
    damage_detection: Optional[DamageDetectionResult] = None
    risk_assessment: Optional[RiskAssessment] = None
    severity: Optional[SeverityAssessment] = None
    repair_cost: Optional[RepairCost] = None

    warnings: List[str] = Field(default_factory=list)
    model_versions: ModelVersions
    disclaimer: str = (
        "Advisory only: no claim is approved or rejected by this output. "
        "Final decisions require human adjuster review."
    )
    generated_at: datetime = Field(default_factory=datetime.utcnow)


class ErrorResponse(BaseModel):
    """Structured error when the image or request fails validation."""
    assessment_status: Literal["error"] = "error"
    decision: Literal["advisory_only"] = "advisory_only"
    error_code: str                               # "file_not_found", "unreadable", ...
    message: str
    warnings: List[str] = Field(default_factory=list)