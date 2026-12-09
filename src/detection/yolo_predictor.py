"""
Damage YOLO (CarDD, YOLOv8s): finds damage boxes in one image (NB10 Cell 10, NB11 Cell 25).

Two settings are used in this project, both frozen in the notebooks:
  gate profile      conf 0.25, iou 0.45      NB11 policy only needs to know if a strong box exists
  severity profile  conf 0.30, default iou   NB10: the severity features were built from these boxes

Never mix them: the severity features depend on the exact boxes, so the severity stage must use
the severity profile. For that profile iou is NOT passed to predict(), exactly like NB10,
so Ultralytics uses its own default.

Boxes are returned in the NB10 format (normalised, centre-based), which features.py expects:
  {"cls": 0-5, "conf": float, "x": cx, "y": cy, "w": w, "h": h}

Run standalone:
    python -m src.detection.yolo_predictor
"""
from typing import Dict, List, Optional

from PIL import Image
from ultralytics import YOLO

from src.config import get_config
from src.exception import ConfigError
from src.logger import get_logger

logger = get_logger(__name__)


# Loads the CarDD YOLOv8s from the contract path (get_config already checked the hash).
def load_damage_model() -> YOLO:
    cfg = get_config().damage_yolo
    return YOLO(str(cfg.weights_path))


# Runs the detector on one RGB image. iou=None keeps the Ultralytics default (as NB10 did).
def detect_damage(image: Image.Image, model: YOLO, conf: float, iou: Optional[float] = None) -> List[Dict]:
    settings = {"conf": conf, "verbose": False}
    if iou is not None:
        settings["iou"] = iou
    result = model.predict(image, **settings)[0]

    width, height = image.size
    boxes = []
    for b in result.boxes:
        x1, y1, x2, y2 = b.xyxy[0].tolist()
        boxes.append({"cls": int(b.cls[0]), "conf": float(b.conf[0]),
                      "x": ((x1 + x2) / 2) / width, "y": ((y1 + y2) / 2) / height,
                      "w": (x2 - x1) / width, "h": (y2 - y1) / height})
    return boxes


# Gate profile: used by the input-gate policy (contract: damage_yolo.conf and damage_yolo.iou).
def detect_for_gate(image: Image.Image, model: YOLO) -> List[Dict]:
    cfg = get_config().damage_yolo
    return detect_damage(image, model, conf=cfg.conf, iou=cfg.iou)


# Severity profile: used for the 24 features (contract: severity_and_cost.yolo.conf, default iou).
def detect_for_severity(image: Image.Image, model: YOLO) -> List[Dict]:
    severity = get_config().severity_and_cost
    if severity is None:
        raise ConfigError("Contract has no severity_and_cost section: cannot run the severity YOLO profile")
    return detect_damage(image, model, conf=severity.yolo_conf)


# Standalone check. Run with: python -m src.detection.yolo_predictor
if __name__ == "__main__":
    from src.constants import DATA_DIR
    from src.data_ingestion.image_validator import load_rgb_image

    model = load_damage_model()
    has_severity = get_config().severity_and_cost is not None

    for path in sorted((DATA_DIR / "processed" / "cardd_yolo" / "images" / "val").glob("*.jpg"))[:3]:
        image = load_rgb_image(path)
        line = f"{path.name}: gate profile {len(detect_for_gate(image, model))} boxes"
        if has_severity:
            line += f" | severity profile {len(detect_for_severity(image, model))} boxes"
        print(line)