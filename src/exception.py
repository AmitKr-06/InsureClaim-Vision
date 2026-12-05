"""
Custom exceptions for InsureClaim-Vision pipeline.

Provides structured error types with context for debugging pipeline stages.
"""

from typing import Any, Dict, Optional


class InsureClaimError(Exception):
    """Base exception for all InsureClaim-Vision errors."""

    def __init__(self, message: str, context: Optional[Dict[str, Any]] = None):
        super().__init__(message)
        self.message = message
        self.context = context or {}

    def __str__(self) -> str:
        if self.context:
            ctx_str = ", ".join(f"{k}={v}" for k, v in self.context.items())
            return f"{self.message} [{ctx_str}]"
        return self.message


# ─── Configuration / Artifact Errors ────────────────────────────────────────

class ConfigError(InsureClaimError):
    """Raised when configuration is missing, invalid, or inconsistent."""
    pass


class ArtifactNotFoundError(InsureClaimError):
    """Raised when a required model weight, config file, or data artifact is missing."""
    pass


class ChecksumMismatchError(InsureClaimError):
    """Raised when an artifact's checksum doesn't match expected value."""
    pass


# ─── Data / Input Errors ────────────────────────────────────────────────────

class DataError(InsureClaimError):
    """Base class for data-related errors."""
    pass


class DatasetNotFoundError(DataError):
    """Raised when a required dataset split or folder is missing."""
    pass


class InvalidImageError(DataError):
    """Raised when an image cannot be read, is corrupt, or fails validation."""
    pass


class LabelError(DataError):
    """Raised when labels are missing, malformed, or inconsistent."""
    pass


# ─── Model / Inference Errors ──────────────────────────────────────────────

class ModelError(InsureClaimError):
    """Base class for model-related errors."""
    pass


class ModelLoadError(ModelError):
    """Raised when model weights fail to load (architecture mismatch, corrupt file, etc.)."""
    pass


class InferenceError(ModelError):
    """Raised when model inference fails unexpectedly."""
    pass


class EmptyPredictionError(ModelError):
    """Raised when model returns no predictions but at least one was expected."""
    pass


# ─── Pipeline Stage Errors ─────────────────────────────────────────────────

class PipelineError(InsureClaimError):
    """Base class for pipeline stage errors."""
    pass


class VehicleGateError(PipelineError):
    """Raised when vehicle detection gate fails or returns unexpected results."""
    pass


class DamageClassifierError(PipelineError):
    """Raised when damage classification fails or returns unexpected results."""
    pass


class DamageDetectionError(PipelineError):
    """Raised when damage YOLO detection fails or returns unexpected results."""
    pass


class SeverityEstimationError(PipelineError):
    """Raised when severity model inference fails."""
    pass


class CostEstimationError(PipelineError):
    """Raised when cost calculation fails."""
    pass


# ─── Validation / Contract Errors ──────────────────────────────────────────

class ValidationError(InsureClaimError):
    """Raised when pipeline output validation fails."""
    pass


class ContractViolationError(ValidationError):
    """Raised when an input/output contract (e.g., input_gate_contract.json) is violated."""
    pass


class ParityCheckError(ValidationError):
    """Raised when frozen pipeline parity check fails."""
    pass


# ─── Utility ────────────────────────────────────────────────────────────────

def wrap_error(
    error: Exception,
    stage: str,
    context: Optional[Dict[str, Any]] = None,
) -> InsureClaimError:
    """
    Wrap a generic exception into an InsureClaimError with stage context.

    Usage:
        try:
            model.predict(image)
        except Exception as e:
            raise wrap_error(e, "damage_detection", {"image": image_path})
    """
    ctx = {"stage": stage}
    if context:
        ctx.update(context)
    return InsureClaimError(f"{stage}: {error}", ctx)


__all__ = [
    # Base
    "InsureClaimError",
    # Config/Artifacts
    "ConfigError",
    "ArtifactNotFoundError",
    "ChecksumMismatchError",
    # Data
    "DataError",
    "DatasetNotFoundError",
    "InvalidImageError",
    "LabelError",
    # Model
    "ModelError",
    "ModelLoadError",
    "InferenceError",
    "EmptyPredictionError",
    # Pipeline
    "PipelineError",
    "VehicleGateError",
    "DamageClassifierError",
    "DamageDetectionError",
    "SeverityEstimationError",
    "CostEstimationError",
    # Validation
    "ValidationError",
    "ContractViolationError",
    "ParityCheckError",
    # Util
    "wrap_error",
]