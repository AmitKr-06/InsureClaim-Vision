import os
from dataclasses import dataclass, field
from functools import lru_cache
from importlib import metadata
from pathlib import Path
from typing import Any, Dict, FrozenSet, Optional, Tuple

from src.constants import (
    ALL_OUTCOMES,
    CLASSIFIER_CLASS_MAP,
    COCO_VEHICLE_CLASS_IDS,
    CONTRACT_DAMAGE_CLASSIFIER,
    CONTRACT_DAMAGE_YOLO,
    CONTRACT_ENVIRONMENT,
    CONTRACT_POLICY,
    CONTRACT_SEVERITY_AND_COST,
    CONTRACT_VEHICLE_GATE,
    ENV_CONTRACT_PATH,
    EXPECTED_DAMAGE_CLASSES,
    INPUT_GATE_CONTRACT_PATH,
    N_SEVERITY_FEATURES,
    SEVERITY_LABELS,
)
from src.exception import (
    ArtifactNotFoundError,
    ConfigError,
    ContractViolationError,
    InsureClaimError,
)
from src.logger import get_logger
from src.utils import read_json_file, resolve_path, verify_checksum

logger = get_logger(__name__)


# Typed, read-only config objects 

@dataclass(frozen=True)
class VehicleGateConfig:
    weights_path: Path
    sha256: str
    confidence_threshold: float          # below this the COCO detector reports "no vehicle"
    uncertain_below: float               # detections under this confidence count as "uncertain"
    class_ids: Dict[str, int]            # {"car": 2, ...}

    def id_to_name(self) -> Dict[int, str]:
        return {v: k for k, v in self.class_ids.items()}


@dataclass(frozen=True)
class DamageClassifierConfig:
    weights_path: Path
    sha256: str
    class_map: Dict[int, str]
    uncertain_low: float
    uncertain_high: float                # scores inside [low, high] go to manual review


@dataclass(frozen=True)
class DamageYoloConfig:
    weights_path: Path
    sha256: str
    conf: float
    iou: float
    class_names: Dict[int, str]


@dataclass(frozen=True)
class PolicyConfig:
    allow_no_damage_autoclear: bool
    min_side: int
    min_gray_std: float
    absent_dc_prob: float
    absent_box_conf: float
    outcomes_without_review: FrozenSet[str]
    max_bytes: int = 25 * 1024 * 1024
    max_pixels: int = 60_000_000
    allowed_formats: Tuple[str, ...] = ("JPEG", "MPO", "PNG", "WEBP", "BMP")


@dataclass(frozen=True)
class SeverityAndCostConfig:
    risk_weights_path: Path
    risk_sha256: str
    severity_weights_path: Path
    severity_sha256: str
    class_order: Tuple[str, ...]
    features: Tuple[str, ...]            # the features, in the order the models were trained on
    low_below: float
    high_at_or_above: float
    yolo_conf: float                     # severity-stage YOLO profile (separate from the gate profile)
    yolo_iou: float
    yolo_imgsz: int
    yolo_max_det: int
    yolo_agnostic_nms: bool
    cost_table_inr: Dict[str, float]
    severity_multipliers: Tuple[float, ...]
    cost_band: float
    currency: str
    cost_status: str
    output_status: str
    disclaimer: str


@dataclass(frozen=True)
class PipelineConfig:
    contract_path: Path
    created: str
    vehicle_gate: VehicleGateConfig
    damage_classifier: DamageClassifierConfig
    damage_yolo: DamageYoloConfig
    policy: PolicyConfig
    severity_and_cost: Optional[SeverityAndCostConfig] = None
    environment: Dict[str, str] = field(default_factory=dict)


# Helpers 

def _section(contract: dict, name: str) -> dict:
    section = contract.get(name)
    if not isinstance(section, dict):
        raise ConfigError(f"Contract section '{name}' is missing or not an object")
    return section


def _get(section: dict, key: str, section_name: str):
    if key not in section or section[key] is None:
        raise ConfigError(f"Contract key '{section_name}.{key}' is missing")
    return section[key]


def _number(value, name: str, lo: float, hi: float) -> float:
    try:
        v = float(value)
    except (TypeError, ValueError):
        raise ConfigError(f"Contract value '{name}' is not a number: {value!r}")
    if not lo <= v <= hi:
        raise ConfigError(f"Contract value '{name}'={v} is outside [{lo}, {hi}]")
    return v


def _artifact(section: dict, section_name: str, verify_hashes: bool) -> Tuple[Path, str]:
    weights = resolve_path(_get(section, "weights", section_name))
    if not weights.exists():
        raise ArtifactNotFoundError(f"{section_name}: weights file not found: {weights}")
    sha = str(_get(section, "sha256", section_name))
    if verify_hashes:
        verify_checksum(str(weights), sha)       # raises ChecksumMismatchError
    return weights, sha


def _normalise(name: str) -> str:
    return name.lower().replace("_", " ").strip()


# Section parsers 

def _parse_vehicle_gate(sec: dict, verify_hashes: bool) -> VehicleGateConfig:
    name = CONTRACT_VEHICLE_GATE
    weights, sha = _artifact(sec, name, verify_hashes)
    conf = _number(_get(sec, "confidence_threshold", name), f"{name}.confidence_threshold", 0.0, 1.0)
    unc = _number(_get(sec, "uncertain_below", name), f"{name}.uncertain_below", 0.0, 1.0)
    if unc < conf:
        raise ConfigError(f"{name}.uncertain_below ({unc}) must be >= confidence_threshold ({conf})")
    class_ids = {str(k): int(v) for k, v in _get(sec, "coco_class_ids", name).items()}
    if class_ids != COCO_VEHICLE_CLASS_IDS:
        raise ContractViolationError(
            f"{name}.coco_class_ids {class_ids} differs from COCO_VEHICLE_CLASS_IDS {COCO_VEHICLE_CLASS_IDS}")
    return VehicleGateConfig(weights, sha, conf, unc, class_ids)


def _parse_damage_classifier(sec: dict, verify_hashes: bool) -> DamageClassifierConfig:
    name = CONTRACT_DAMAGE_CLASSIFIER
    weights, sha = _artifact(sec, name, verify_hashes)
    class_map = {int(k): str(v) for k, v in _get(sec, "class_map", name).items()}
    if class_map != CLASSIFIER_CLASS_MAP:
        raise ContractViolationError(
            f"{name}.class_map {class_map} differs from CLASSIFIER_CLASS_MAP {CLASSIFIER_CLASS_MAP}")
    band = _get(sec, "uncertain_band", name)
    if not isinstance(band, (list, tuple)) or len(band) != 2:
        raise ConfigError(f"{name}.uncertain_band must be [low, high]")
    low = _number(band[0], f"{name}.uncertain_band[0]", 0.0, 1.0)
    high = _number(band[1], f"{name}.uncertain_band[1]", 0.0, 1.0)
    if not low < high:
        raise ConfigError(f"{name}.uncertain_band low ({low}) must be below high ({high})")
    return DamageClassifierConfig(weights, sha, class_map, low, high)


def _parse_damage_yolo(sec: dict, verify_hashes: bool) -> DamageYoloConfig:
    name = CONTRACT_DAMAGE_YOLO
    weights, sha = _artifact(sec, name, verify_hashes)
    conf = _number(_get(sec, "conf", name), f"{name}.conf", 0.0, 1.0)
    iou = _number(_get(sec, "iou", name), f"{name}.iou", 0.0, 1.0)
    class_names = {int(k): str(v) for k, v in _get(sec, "class_names", name).items()}
    if len(class_names) != len(EXPECTED_DAMAGE_CLASSES):
        raise ContractViolationError(
            f"{name}.class_names has {len(class_names)} classes, expected {len(EXPECTED_DAMAGE_CLASSES)}")
    if {_normalise(n) for n in class_names.values()} != set(EXPECTED_DAMAGE_CLASSES):
        logger.warning("Damage YOLO class names %s differ from EXPECTED_DAMAGE_CLASSES %s",
                       sorted(class_names.values()), sorted(EXPECTED_DAMAGE_CLASSES))
    return DamageYoloConfig(weights, sha, conf, iou, class_names)


def _parse_policy(sec: dict) -> PolicyConfig:
    name = CONTRACT_POLICY
    outcomes = frozenset(_get(sec, "outcomes_without_review", name))
    unknown = outcomes - ALL_OUTCOMES
    if unknown:
        raise ContractViolationError(f"{name}.outcomes_without_review has unknown outcomes: {sorted(unknown)}")
    min_side = int(_number(_get(sec, "MIN_SIDE", name), f"{name}.MIN_SIDE", 1, 100000))
    
    # New optional limits
    limits = {}
    if "MAX_BYTES" in sec:
        limits["max_bytes"] = int(_number(sec["MAX_BYTES"], f"{name}.MAX_BYTES", 1, 2**40))
    if "MAX_PIXELS" in sec:
        limits["max_pixels"] = int(_number(sec["MAX_PIXELS"], f"{name}.MAX_PIXELS", 1, 10**10))
    if "ALLOWED_FORMATS" in sec:
        limits["allowed_formats"] = tuple(str(f).upper() for f in sec["ALLOWED_FORMATS"])

    return PolicyConfig(
        allow_no_damage_autoclear=bool(_get(sec, "ALLOW_NO_DAMAGE_AUTOCLEAR", name)),
        min_side=min_side,
        min_gray_std=_number(_get(sec, "MIN_GRAY_STD", name), f"{name}.MIN_GRAY_STD", 0.0, 255.0),
        absent_dc_prob=_number(_get(sec, "ABSENT_DC_PROB", name), f"{name}.ABSENT_DC_PROB", 0.0, 1.01),
        absent_box_conf=_number(_get(sec, "ABSENT_BOX_CONF", name), f"{name}.ABSENT_BOX_CONF", 0.0, 1.01),
        outcomes_without_review=outcomes,
        **limits,
    )


def _parse_severity_and_cost(sec: dict, verify_hashes: bool) -> SeverityAndCostConfig:
    name = CONTRACT_SEVERITY_AND_COST
    risk = _section(sec, "risk_model")
    sev = _section(sec, "severity_model")
    risk_path, risk_sha = _artifact(risk, f"{name}.risk_model", verify_hashes)
    sev_path, sev_sha = _artifact(sev, f"{name}.severity_model", verify_hashes)

    features = tuple(str(f) for f in _get(sec, "features", name))
    if len(features) != N_SEVERITY_FEATURES or len(set(features)) != len(features):
        raise ContractViolationError(f"{name}.features must be {N_SEVERITY_FEATURES} unique names, got {len(features)}")

    class_order = tuple(_get(sev, "class_order", f"{name}.severity_model"))
    if class_order != tuple(SEVERITY_LABELS):
        raise ContractViolationError(f"{name}.severity_model.class_order {class_order} differs from {SEVERITY_LABELS}")

    cuts = _section(sec, "triage_cuts")
    low = _number(_get(cuts, "low_below", f"{name}.triage_cuts"), f"{name}.triage_cuts.low_below", 0.0, 1.0)
    high = _number(_get(cuts, "high_at_or_above", f"{name}.triage_cuts"), f"{name}.triage_cuts.high_at_or_above", 0.0, 1.0)
    if not low < high:
        raise ConfigError(f"{name}.triage_cuts: low_below ({low}) must be below high_at_or_above ({high})")
    thr = _number(_get(risk, "threshold", f"{name}.risk_model"), f"{name}.risk_model.threshold", 0.0, 1.0)
    if abs(thr - low) > 1e-9:
        raise ContractViolationError(f"{name}: risk threshold {thr} differs from triage low_below {low}")

    y = _section(sec, "yolo")
    cost = _section(sec, "cost")
    
    table = {_normalise(k): float(v) for k, v in _get(cost, "cost_table_inr", f"{name}.cost").items()}
    missing = set(EXPECTED_DAMAGE_CLASSES) - set(table)
    if missing:
        raise ContractViolationError(f"{name}.cost.cost_table_inr is missing classes: {sorted(missing)}")
    
    mult = tuple(float(m) for m in _get(cost, "severity_multipliers", f"{name}.cost"))
    if len(mult) != len(SEVERITY_LABELS):
        raise ContractViolationError(f"{name}.cost.severity_multipliers must have {len(SEVERITY_LABELS)} values")

    return SeverityAndCostConfig(
        risk_weights_path=risk_path, risk_sha256=risk_sha,
        severity_weights_path=sev_path, severity_sha256=sev_sha,
        class_order=class_order, features=features, low_below=low, high_at_or_above=high,
        yolo_conf=_number(_get(y, "conf", f"{name}.yolo"), f"{name}.yolo.conf", 0.0, 1.0),
        yolo_iou=_number(_get(y, "iou", f"{name}.yolo"), f"{name}.yolo.iou", 0.0, 1.0),
        yolo_imgsz=int(_number(_get(y, "imgsz", f"{name}.yolo"), f"{name}.yolo.imgsz", 32, 10000)),
        yolo_max_det=int(_number(_get(y, "max_det", f"{name}.yolo"), f"{name}.yolo.max_det", 1, 100000)),
        yolo_agnostic_nms=bool(_get(y, "agnostic_nms", f"{name}.yolo")),
        cost_table_inr=table, severity_multipliers=mult,
        cost_band=_number(_get(cost, "cost_band", f"{name}.cost"), f"{name}.cost.cost_band", 0.0, 1.0),
        currency=str(_get(cost, "currency", f"{name}.cost")),
        cost_status=str(_get(cost, "status", f"{name}.cost")),
        output_status=str(_get(sec, "output_status", name)),
        disclaimer=str(_get(sec, "disclaimer", name)),
    )


def _check_environment(env: dict) -> None:
    """Library versions are not enforced, but a difference is logged because it can change outputs."""
    for pkg in ("torch", "torchvision", "ultralytics"):
        expected = env.get(pkg)
        if not expected:
            continue
        try:
            actual = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            logger.warning("Package %s from the contract is not installed", pkg)
            continue
        if actual != expected:
            logger.warning("%s version differs from contract: installed %s, contract %s", pkg, actual, expected)


# Public API 

def load_config(contract_path: Optional[str] = None, verify_hashes: bool = True) -> PipelineConfig:
    """
    Loads and validates the frozen contract. Raises:
      ConfigError            missing key, bad value
      ArtifactNotFoundError  weights file missing
      ChecksumMismatchError  weights differ from the contract
      ContractViolationError contract disagrees with a fixed fact (class ids, class map, outcome names)
    """
    try:
        path = Path(contract_path or os.environ.get(ENV_CONTRACT_PATH) or INPUT_GATE_CONTRACT_PATH)
        logger.info("Loading contract: %s", path)
        contract = read_json_file(str(path))

        env = contract.get(CONTRACT_ENVIRONMENT) or {}
        _check_environment(env)

        # In load_config, parse severity if present 
        severity_raw = contract.get(CONTRACT_SEVERITY_AND_COST)
        if isinstance(severity_raw, dict):
            severity = _parse_severity_and_cost(severity_raw, verify_hashes)
        else:
            logger.warning("Contract has no severity_and_cost section yet (value: %r)", severity_raw)
            severity = None

        cfg = PipelineConfig(
            contract_path=path,
            created=str(contract.get("created", "")),
            vehicle_gate=_parse_vehicle_gate(_section(contract, CONTRACT_VEHICLE_GATE), verify_hashes),
            damage_classifier=_parse_damage_classifier(_section(contract, CONTRACT_DAMAGE_CLASSIFIER), verify_hashes),
            damage_yolo=_parse_damage_yolo(_section(contract, CONTRACT_DAMAGE_YOLO), verify_hashes),
            policy=_parse_policy(_section(contract, CONTRACT_POLICY)),
            severity_and_cost=severity,
            environment=env,
        )
        logger.info("Contract OK (hashes verified: %s)", verify_hashes)
        return cfg

    except InsureClaimError:
        raise
    except Exception as e:
        raise ConfigError(f"Could not load contract: {e}") from e


@lru_cache(maxsize=1)
def get_config() -> PipelineConfig:
    """Loads the contract once per process. Use get_config.cache_clear() in tests."""
    return load_config()