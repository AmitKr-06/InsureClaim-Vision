"""
Claim pipeline: the glue between the tested modules (NB10 Cell 13 + NB11 policy).

Flow. All signals run first and every stage is recorded in the result:
  1. validate the image                              (data_ingestion/image_validator)
  2. vehicle gate, damage classifier, damage YOLO    (vehicle, classification, detection)
  3. the gate policy decides the outcome             (policy/gate_policy)
  4. only when the outcome is continue_to_severity:
     damage YOLO (severity settings) -> 24 features -> risk, severity, cost    (severity/assess)

The result is advisory only: it never says approved or rejected, and the adjuster always decides.
Models are loaded ONCE when ClaimPipeline is created (at application start), never per request.

Run standalone:
    python -m src.pipeline
"""
from dataclasses import asdict
from importlib import metadata
from pathlib import Path
from typing import Dict, Optional

import torch
from PIL import Image

from src.classification.damage_classifier import check_damage, load_damage_classifier
from src.config import get_config
from src.constants import Outcome
from src.data_ingestion.image_validator import ImageSource, load_rgb_image, validate_image
from src.detection.yolo_predictor import detect_for_gate, detect_for_severity, load_damage_model
from src.exception import ConfigError
from src.logger import get_logger
from src.policy.gate_policy import decide
from src.preprocessing.transforms import build_classifier_transform
from src.severity.assess import assess_from_dets
from src.severity.risk_model import load_risk_model
from src.severity.severity_model import load_severity_model
from src.vehicle.vehicle_gate import check_vehicle, load_vehicle_model

logger = get_logger(__name__)

DISCLAIMER_PREFIX = "Advisory only: no claim is approved or rejected by this output. "


# Identifiers stored with every result so an assessment can be reproduced later (short SHA-256 of each model file).
def model_versions() -> Dict:
    cfg = get_config()
    severity = cfg.severity_and_cost
    return {
        "vehicle_gate_sha256": cfg.vehicle_gate.sha256[:12],
        "damage_classifier_sha256": cfg.damage_classifier.sha256[:12],
        "damage_yolo_sha256": cfg.damage_yolo.sha256[:12],
        "risk_model_sha256": severity.risk_sha256[:12],
        "severity_model_sha256": severity.severity_sha256[:12],
        "ultralytics": metadata.version("ultralytics"),
        "risk_threshold": severity.low_below,
        "triage_high_cut": severity.high_at_or_above,
        "severity_model": "LogisticRegression 3-class (exploratory)",
    }


# File name for the result; uploads that arrive as bytes have no name.
def _name(source: ImageSource) -> str:
    return Path(source).name if isinstance(source, (str, Path)) else "upload"


class ClaimPipeline:
    # Loads every model once. Create one instance when the application starts.
    def __init__(self, device: Optional[torch.device] = None):
        cfg = get_config()
        if cfg.severity_and_cost is None:
            raise ConfigError("Contract has no severity_and_cost section: the pipeline cannot start")
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.vehicle_model = load_vehicle_model()
        self.classifier = load_damage_classifier(self.device)
        self.transform = build_classifier_transform()
        self.damage_yolo = load_damage_model()
        self.risk_model = load_risk_model()
        self.severity_model = load_severity_model()
        self.versions = model_versions()
        self.disclaimer = DISCLAIMER_PREFIX + cfg.severity_and_cost.disclaimer

    # Severity part only (NB10 assess_claim): damage YOLO with the severity settings, then the severity assessment.
    def assess_severity(self, image: Image.Image) -> Dict:
        boxes = detect_for_severity(image, self.damage_yolo)
        return assess_from_dets(boxes, self.risk_model, self.severity_model)

    # Full flow for one uploaded image (path, bytes or BytesIO). Never raises; failures come back as status "error".
    def assess(self, source: ImageSource) -> Dict:
        name = _name(source)
        base = {"decision": "advisory_only", "adjuster_review_required": True, "image": name,
                "model_versions": self.versions, "disclaimer": self.disclaimer}
        try:
            validation = validate_image(source)
            image = vehicle = damage = boxes = None
            if validation.valid:
                image = load_rgb_image(source)
                vehicle = check_vehicle(image, self.vehicle_model)
                damage = check_damage(image, self.classifier, self.transform)
                boxes = detect_for_gate(image, self.damage_yolo)
            decision = decide(validation, vehicle, damage, boxes)

            severity = None
            if decision.outcome == Outcome.CONTINUE_TO_SEVERITY:
                severity = self.assess_severity(image)
        except Exception as e:                                   # a model failure must not crash the service
            logger.exception("Assessment failed for %s", name)
            return {**base, "status": "error", "error": "processing_failed", "message": f"{type(e).__name__}: {str(e)[:80]}"}

        return {
            **base, "status": "ok",
            "input_check": validation.to_dict(),
            "gate": {
                "outcome": decision.outcome, "reason": decision.reason, "manual_review": decision.manual_review,
                "vehicle": asdict(vehicle) if vehicle else None,
                "damage_classifier": asdict(damage) if damage else None,
                "yolo_gate_boxes": len(boxes) if boxes is not None else None,
            },
            "severity_assessment": severity,                     # None unless the policy said continue_to_severity
        }


# Standalone check. Run with: python -m src.pipeline
if __name__ == "__main__":
    import io

    from src.constants import DATA_DIR

    pipeline = ClaimPipeline()
    cardd = sorted((DATA_DIR / "processed" / "cardd_yolo" / "images" / "test").glob("*.jpg"))[:4]
    whole = sorted((DATA_DIR / "raw" / "data1a" / "validation" / "01-whole").glob("*"))[:1]

    for path in cardd + whole:
        out = pipeline.assess(path)
        line = f"{path.name:12} {out['gate']['outcome']}"
        severity = out["severity_assessment"]
        if severity and severity["cost_estimate"]:
            cost = severity["cost_estimate"]["plain"]
            line += f" | {severity['triage_tier']} | {severity['severity_class']} | INR {cost['low']}-{cost['high']}"
        print(line)

    tiny = io.BytesIO()
    Image.new("RGB", (10, 10)).save(tiny, "PNG")
    print(f"{'tiny image':12} {pipeline.assess(tiny)['gate']['outcome']}")