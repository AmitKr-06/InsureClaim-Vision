"""
Damage classifier (ResNet18, EXP-03): is there visible damage in the full image? (NB11, Cells 18-21c)

Returns the probability of "Damaged" and a state:
  damaged    prob_damaged above the uncertain band
  whole      prob_damaged below the uncertain band
  uncertain  prob_damaged inside the band [uncertain_low, uncertain_high] (contract: 0.20 to 0.80)

Important (NB11): a "whole" call never clears an image; the policy still sends it to review.
The band edges and the class map come from the contract (damage_classifier section).

Run standalone:
    python -m src.classification.damage_classifier
"""
from dataclasses import dataclass

import torch
import torch.nn as nn
from PIL import Image
from torchvision import models

from src.config import get_config
from src.constants import ClassifierState
from src.logger import get_logger
from src.preprocessing.transforms import build_classifier_transform

logger = get_logger(__name__)


# What the classifier returns for one image.
@dataclass(frozen=True)
class DamageClassifierResult:
    state: str               # "damaged" | "whole" | "uncertain"
    prob_damaged: float      # softmax probability of the "Damaged" class


# Builds ResNet18 with a 2-class head and loads the contract weights (get_config already checked the hash).
def load_damage_classifier(device: torch.device) -> nn.Module:
    cfg = get_config().damage_classifier
    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, 2)
    model.load_state_dict(torch.load(cfg.weights_path, map_location=device, weights_only=True))
    model = model.to(device)
    model.eval()                                     # inference only, this code never trains
    return model


# Turns the probability into a state (NB11 Cell 21c + gate_policy).
def damage_state(prob_damaged: float, uncertain_low: float, uncertain_high: float) -> str:
    if uncertain_low <= prob_damaged <= uncertain_high:
        return ClassifierState.UNCERTAIN
    return ClassifierState.DAMAGED if prob_damaged > 0.5 else ClassifierState.WHOLE


# Runs the classifier on one RGB image (full image, no crop: the crop version was worse in NB11).
def check_damage(image: Image.Image, model: nn.Module, transform) -> DamageClassifierResult:
    cfg = get_config().damage_classifier
    device = next(model.parameters()).device
    x = transform(image).unsqueeze(0).to(device)
    with torch.no_grad():
        probs = torch.softmax(model(x), dim=1)[0]
    prob_damaged = float(probs[1])                   # class 1 = "Damaged" (config checks it against CLASSIFIER_CLASS_MAP)
    return DamageClassifierResult(damage_state(prob_damaged, cfg.uncertain_low, cfg.uncertain_high), prob_damaged)


# Standalone check. Run with: python -m src.classification.damage_classifier
if __name__ == "__main__":
    from src.constants import DATA_DIR
    from src.data_ingestion.image_validator import load_rgb_image

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_damage_classifier(device)
    transform = build_classifier_transform()
    print("device:", device)

    # one damaged and one whole image from the Kaggle validation folders
    for folder in ("00-damage", "01-whole"):
        path = sorted((DATA_DIR / "raw" / "data1a" / "validation" / folder).glob("*"))[0]
        print(f"{folder:10}{path.name:12}:", check_damage(load_rgb_image(path), model, transform))