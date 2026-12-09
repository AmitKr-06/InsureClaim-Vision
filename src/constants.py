from pathlib import Path

# Project layout
PROJECT_ROOT = Path(__file__).resolve().parents[1]      # parent of the src/ folder
CONFIGS_DIR = PROJECT_ROOT / "configs"
MODELS_DIR = PROJECT_ROOT / "models"
DATA_DIR = PROJECT_ROOT / "data"
REPORTS_DIR = PROJECT_ROOT / "reports"
LOGS_DIR = PROJECT_ROOT / "logs"

INPUT_GATE_CONTRACT_PATH = CONFIGS_DIR / "input_gate_contract.json"
ENV_CONTRACT_PATH = "INSURECLAIM_CONTRACT"              # optional env var to point to another contract (Docker)

# Images
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}            # compare with suffix.lower()

# Contract section names (keys in configs/input_gate_contract.json)
CONTRACT_VEHICLE_GATE = "vehicle_gate"
CONTRACT_DAMAGE_CLASSIFIER = "damage_classifier"
CONTRACT_DAMAGE_YOLO = "damage_yolo"
CONTRACT_POLICY = "policy"
CONTRACT_SEVERITY_AND_COST = "severity_and_cost"
CONTRACT_ENVIRONMENT = "environment"

# COCO vehicle detector: fixed facts about the COCO label set
COCO_VEHICLE_CLASS_IDS = {"car": 2, "motorcycle": 3, "bus": 5, "truck": 7}

# Damage classifier (ResNet18): fixed by how it was trained in NB04
CLASSIFIER_CLASS_MAP = {0: "Whole", 1: "Damaged"}
CLASSIFIER_RESIZE = 256
CLASSIFIER_CROP = 224
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

# Damage YOLO (CarDD): expected classes, checked against the contract
EXPECTED_DAMAGE_CLASSES = ("dent", "scratch", "crack", "glass shatter", "lamp broken", "tire flat")

# Severity and triage labels (values from NB09 documentation; numeric thresholds go in the contract)
SEVERITY_LABELS = ("minor", "moderate", "severe")
TRIAGE_TIERS = ("low_risk_preliminary", "human_review", "priority_inspection")   # NB10 names
N_SEVERITY_FEATURES = 24                                                          # NB09 feature count

class VehicleState:
    ABSENT = "absent"
    UNCERTAIN = "uncertain"
    PRESENT = "present"


class ClassifierState:
    DAMAGED = "damaged"
    WHOLE = "whole"
    UNCERTAIN = "uncertain"


class Outcome:
    """Decision-policy outcomes (strings are stored in the database and returned by the API)."""
    CONTINUE_TO_SEVERITY = "continue_to_severity"
    REQUEST_SUITABLE_VEHICLE_IMAGE = "request_suitable_vehicle_image"
    INVALID_IMAGE_REQUEST_NEW_UPLOAD = "invalid_image_request_new_upload"
    NO_DAMAGE_SUSPECTED = "no_damage_suspected"                                   # only if autoclear is enabled
    NO_DAMAGE_DETECTED_MANUAL_REVIEW = "no_damage_detected_manual_review"
    MANUAL_REVIEW = "manual_review"
    MANUAL_REVIEW_NO_VEHICLE_BUT_DAMAGE_SIGNAL = "manual_review_no_vehicle_but_damage_signal"
    MODEL_DISAGREEMENT_MANUAL_REVIEW = "model_disagreement_manual_review"
    DETECTION_UNCERTAINTY_MANUAL_REVIEW = "detection_uncertainty_manual_review"
    CLASSIFIER_UNCERTAIN_MANUAL_REVIEW = "classifier_uncertain_manual_review"


ALL_OUTCOMES = frozenset(v for k, v in vars(Outcome).items() if k.isupper())


class FraudStatus:
    """Rule-based screening only: these are investigation signals, not proof of fraud."""
    NO_RULE_TRIGGERED = "no_rule_triggered"
    REVIEW_REQUIRED = "review_required"
    INSUFFICIENT_INFORMATION = "insufficient_information"


# Preprocessing constants (frozen from NB03 / NB10 / NB11) 

# ImageNet normalization used for ResNet18 (EXP-03). Must match NB03 train_transforms.
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

# ResNet18 damage classifier expects 224x224 after Resize(256) + CenterCrop(224).
RESNET_RESIZE = 256
RESNET_INPUT_SIZE = 224

# YOLO detector input size (frozen from NB08).
YOLO_IMGSZ = 640