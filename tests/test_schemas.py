"""
Sanity checks for the assessment schemas.
Just verifies construction and serialization; no model logic.
"""
from datetime import datetime

from src.schemas.assessment import (
    AssessmentResponse, DamageDetectionResult, Detection,
    GateResult, ModelVersions, RepairCost, RiskAssessment, SeverityAssessment,
)


def test_minimal_response_serializes():
    resp = AssessmentResponse(
        assessment_status="completed",
        gates={
            "vehicle_gate": GateResult(passed=True, status="vehicle_detected", confidence=0.9),
            "damage_gate": GateResult(passed=True, status="damage_detected", confidence=0.8),
        },
        model_versions=ModelVersions(
            yolo_weights_md5="abc123",
            ultralytics="8.4.216",
            risk_model="CatBoost",
            risk_threshold=0.15,
            triage_high_cut=0.7,
            severity_model="LogisticRegression",
            config_version="1.0.0",
        ),
    )
    data = resp.model_dump()
    assert data["decision"] == "advisory_only"
    assert data["assessment_status"] == "completed"
    assert "vehicle_gate" in data["gates"]


def test_full_response_serializes():
    resp = AssessmentResponse(
        assessment_status="completed",
        gates={
            "vehicle_gate": GateResult(passed=True, status="vehicle_detected"),
            "damage_gate": GateResult(passed=True, status="damage_detected"),
        },
        damage_detection=DamageDetectionResult(
            total_detections=1,
            detections=[Detection(class_id=0, class_name="dent", confidence=0.9, bbox=[0.1, 0.2, 0.3, 0.4], area_pct=2.0)],
            detection_status="damage_detected",
        ),
        risk_assessment=RiskAssessment(score=0.42, triage="human_review"),
        severity=SeverityAssessment(predicted_class="moderate", class_probs={"minor": 0.3, "moderate": 0.6, "severe": 0.1}, expected_multiplier=1.55),
        repair_cost=RepairCost(plain_sum=24750, merged_sum=24750, lower_bound=19800, upper_bound=29700),
        model_versions=ModelVersions(
            yolo_weights_md5="abc123", ultralytics="8.4.216",
            risk_model="CatBoost", risk_threshold=0.15, triage_high_cut=0.7,
            severity_model="LogisticRegression", config_version="1.0.0",
        ),
    )
    data = resp.model_dump()
    assert data["repair_cost"]["illustrative"] is True
    assert data["severity"]["exploratory"] is True
    assert data["risk_assessment"]["calibrated"] is False