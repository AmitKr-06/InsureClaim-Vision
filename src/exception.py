import sys
from src.logger import get_logger


logger = get_logger(__name__)

def error_message_detail(error: Exception, error_detail: sys) -> str:
    """
    Extracts detailed error information including file name, line number, and the error message.

    :param error: The exception (or message) that occurred.
    :param error_detail: The sys module to access traceback details.
    :return: A formatted error message string.
    """
    exc_tb = error_detail.exc_info()[2] if error_detail is not None else None

    if exc_tb is None:            # raised outside an except block: no traceback available
        error_message = f"Error occurred: {str(error)}"
    else:
        while exc_tb.tb_next is not None:              # go to the innermost frame, where the error originated
            exc_tb = exc_tb.tb_next
        file_name = exc_tb.tb_frame.f_code.co_filename
        line_number = exc_tb.tb_lineno
        error_message = (f"Error occurred in python script: [{file_name}] "
                         f"at line number [{line_number}]: {str(error)}")

        logger.error(error_message)
        return error_message


class InsureClaimError(Exception):
    """Base exception for the InsureClaim-Vision application."""
    def __init__(self, error_message: str, error_detail: sys = sys):
        super().__init__(error_message)
        self.error_message = error_message_detail(error_message, error_detail)

    def __str__(self) -> str:
        return self.error_message


# Config / artifacts
class ConfigError(InsureClaimError): """Invalid or missing configuration."""
class ArtifactNotFoundError(ConfigError): """A model, config or data artifact does not exist."""
class ChecksumMismatchError(ConfigError): """An artifact's hash differs from the frozen contract."""

# Data
class DataError(InsureClaimError): """Problem with input data."""
class DatasetNotFoundError(DataError): """A dataset folder or file is missing."""
class InvalidImageError(DataError): """Unreadable, too small or near-uniform image."""
class LabelError(DataError): """Missing or inconsistent labels."""

# Model
class ModelError(InsureClaimError): """Problem with a model."""
class ModelLoadError(ModelError): """A model could not be loaded."""
class InferenceError(ModelError): """A model failed during prediction."""
class EmptyPredictionError(InferenceError): """A model returned no usable output."""

# Pipeline stages
class PipelineError(InsureClaimError): """Failure in a pipeline stage."""
class VehicleGateError(PipelineError): """Vehicle-presence gate failed."""
class DamageClassifierError(PipelineError): """Damaged/whole classifier stage failed."""
class DamageDetectionError(PipelineError): """Damage YOLO stage failed."""
class SeverityEstimationError(PipelineError): """Severity or risk stage failed."""
class CostEstimationError(PipelineError): """Cost estimate stage failed."""

# Validation
class ValidationError(InsureClaimError): """A validation check failed."""
class ContractViolationError(ValidationError): """Runtime config differs from the frozen contract."""
class ParityCheckError(ValidationError): """Production output differs from the notebook reference."""


def wrap_error(error: Exception, exc_class=InsureClaimError, message: str = None,
               error_detail: sys = sys) -> InsureClaimError:
    """
    Wraps a low-level exception in a project exception, keeping the original as the cause.
    Usage:  raise wrap_error(e, ModelLoadError, "Could not load damage YOLO") from e
    """
    new_error = exc_class(message or str(error), error_detail)
    new_error.__cause__ = error
    return new_error