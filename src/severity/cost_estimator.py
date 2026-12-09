"""
Box validation, same-class box merging, and the ILLUSTRATIVE repair cost range in INR (NB10 Cells 11-13).

The prices, severity multipliers and the +-20% band are assumptions, not invoice-validated numbers.
They come from the contract (severity_and_cost.cost) and are passed in by the caller.
Cost = sum of the unit price of every box x the expected multiplier. Boxes on the same part are not
de-duplicated, so repeated boxes can overstate the cost (the pipeline adds a warning for that).
"""
from typing import Dict, List, Sequence, Tuple

import numpy as np

from src.constants import EXPECTED_DAMAGE_CLASSES

# Same-class boxes with IoU above this count as duplicates in the "merged" cost (NB10).
MERGE_IOU = 0.7


# Keeps valid boxes, clips boxes that leave the image, drops the rest. Returns (boxes, warnings).
def validate_boxes(dets: Sequence[Dict]) -> Tuple[List[Dict], List[str]]:
    kept, warns = [], []
    for i, d in enumerate(dets):
        try:
            c = int(d["cls"])
            v = [float(d[k]) for k in ("conf", "x", "y", "w", "h")]
        except Exception:
            warns.append(f"box_{i}_malformed_dropped")
            continue
        if not np.all(np.isfinite(v)) or not (0 <= c < len(EXPECTED_DAMAGE_CLASSES)) or not (0 <= v[0] <= 1):
            warns.append(f"box_{i}_invalid_values_dropped")
            continue
        conf, x, y, w, h = v
        if w <= 0 or h <= 0:
            warns.append(f"box_{i}_zero_size_dropped")
            continue
        x1, y1, x2, y2 = x - w / 2, y - h / 2, x + w / 2, y + h / 2
        cx1, cy1, cx2, cy2 = max(0.0, x1), max(0.0, y1), min(1.0, x2), min(1.0, y2)
        if x1 < -1e-6 or y1 < -1e-6 or x2 > 1 + 1e-6 or y2 > 1 + 1e-6:
            warns.append(f"box_{i}_out_of_bounds_clipped")
        if cx2 - cx1 <= 1e-6 or cy2 - cy1 <= 1e-6:
            warns.append(f"box_{i}_outside_image_dropped")
            continue
        kept.append({"cls": c, "conf": conf, "x": (cx1 + cx2) / 2, "y": (cy1 + cy2) / 2,
                     "w": cx2 - cx1, "h": cy2 - cy1})
    return kept, warns


# Intersection over union of two boxes (normalised, centre-based).
def box_iou(a: Dict, b: Dict) -> float:
    x1 = max(a["x"] - a["w"] / 2, b["x"] - b["w"] / 2)
    y1 = max(a["y"] - a["h"] / 2, b["y"] - b["h"] / 2)
    x2 = min(a["x"] + a["w"] / 2, b["x"] + b["w"] / 2)
    y2 = min(a["y"] + a["h"] / 2, b["y"] + b["h"] / 2)
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    union = a["w"] * a["h"] + b["w"] * b["h"] - inter
    return inter / union if union > 0 else 0


# Keeps the highest-confidence box among same-class boxes that overlap by more than thr.
def merge_boxes(dets: Sequence[Dict], thr: float = MERGE_IOU) -> List[Dict]:
    kept: List[Dict] = []
    for d in sorted(dets, key=lambda d: -d["conf"]):
        if not any(k["cls"] == d["cls"] and box_iou(k, d) > thr for k in kept):
            kept.append(dict(d))
    return kept


# Cost range in INR: sum of unit prices x multiplier, then -band / +band. cost_table is keyed by class name.
def cost_range(dets: Sequence[Dict], multiplier: float, cost_table: Dict[str, float], band: float) -> Dict[str, int]:
    base = sum(cost_table[EXPECTED_DAMAGE_CLASSES[d["cls"]]] for d in dets) * multiplier
    return {"low": int(round(base * (1 - band))), "high": int(round(base * (1 + band)))}


# P(minor) x 1.0 + P(moderate) x 1.6 + P(severe) x 2.5 (multipliers from the contract). Not the argmax class.
def expected_multiplier(class_probs: Sequence[float], multipliers: Sequence[float]) -> float:
    return float(np.dot(np.asarray(class_probs, dtype=float), np.asarray(multipliers, dtype=float)))