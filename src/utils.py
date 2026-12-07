import hashlib, json, os, sys, dill, yaml
from pathlib import Path
import numpy as np
from pandas import DataFrame

from src.exception import (ArtifactNotFoundError, ChecksumMismatchError, DatasetNotFoundError, InsureClaimError)
from src.constants import IMAGE_EXTENSIONS, PROJECT_ROOT
from src.logger import  get_logger

logger = get_logger(__name__)

def _ensure_parent_dir(file_path) -> None:
    """Creates the parent folder of a file path (safe when the path has no folder part)."""
    parent = os.path.dirname(os.fspath(file_path))
    if parent:
        os.makedirs(parent, exist_ok= True)

def resolve_path(path) -> Path:
    """
    Resolves a project-relative path (as stored in configs/input_gate_contract.json)
    against the project root, so it works from any working directory.
    """
    p = Path(path)
    return p if p.is_absolute() else (PROJECT_ROOT / p).resolve()

def read_yaml_file(file_path: str) -> dict:
    try:
        if not os.path.exists(file_path):
            raise ArtifactNotFoundError(f"YAML file not found: {file_path}", sys)
        with open(file_path, "rb") as yaml_file:
            return yaml.safe_load(yaml_file)
    except InsureClaimError:
        raise
    except Exception as e:
        raise InsureClaimError(e, sys) from e


def write_yaml_file(file_path: str, content: object, replace: bool = False) -> None:
    """Writes content to a YAML file. With replace= False an existing file is not overwritten."""
    try:
        if os.path.exists(file_path):
            if not replace:
                raise FileExistsError(f"{file_path} already exists (use replace=True)")
            os.remove(file_path)
        _ensure_parent_dir(file_path)
        with open(file_path, "w", encoding="utf-8") as file:
            yaml.dump(content, file)

    except Exception as e:
        raise InsureClaimError(e, sys) from e


def read_json_file(file_path: str) -> dict:
    """Reads a JSON file (used for the frozen configs in configs/*.json)."""
    try:
        if not os.path.exists(file_path):
            raise ArtifactNotFoundError(f"JSON file not found: {file_path}", sys)
        with open(file_path, "r", encoding="utf-8") as json_file:
            return json.load(json_file)
    except InsureClaimError:
        raise
    except Exception as e:
        raise InsureClaimError(e, sys) from e


def write_json_file(file_path: str, content: object, replace: bool = True) -> None:
    try:
        if os.path.exists(file_path) and not replace:
            raise FileExistsError(f"{file_path} already exists (use replace = True)")
        _ensure_parent_dir(file_path)
        with open(file_path, "w", encoding="utf-8") as json_file:
            json.dump(content, json_file, indent=2, default=str)
    except Exception as e:
        raise InsureClaimError(e, sys) from e


def load_object(file_path: str) -> object:
    """
    Returns a model/object from the project directory.
    file_path: str location of file to load
    return: Model/Obj
    Only load files you created yourself: dill/pickle can execute code when loading.
    """
    try:
        if not os.path.exists(file_path):
            raise ArtifactNotFoundError(f"Object file not found: {file_path}", sys)
        with open(file_path, "rb") as file_obj:
            obj = dill.load(file_obj)
        return obj

    except InsureClaimError:
        raise
    except Exception as e:
        raise InsureClaimError(e, sys) from e


def save_object(file_path: str, obj: object) -> None:
    logger.info("Entered the save_object method of utils")

    try:
        _ensure_parent_dir(file_path)
        with open(file_path, "wb") as file_obj:
            dill.dump(obj, file_obj)
        logger.info("Exited the save_object method of utils")

    except Exception as e:
        raise InsureClaimError(e, sys) from e


def save_numpy_array_data(file_path: str, array: np.ndarray) -> None:
    """
    Save numpy array data to file
    file_path: str location of file to save
    array: np.ndarray data to save
    """
    try:
        _ensure_parent_dir(file_path)
        with open(file_path, "wb") as file_obj:
            np.save(file_obj, array)

    except Exception as e:
        raise InsureClaimError(e, sys) from e


def load_numpy_array_data(file_path: str) -> np.ndarray:
    """
    load numpy array data from file
    file_path: str location of file to load
    return: np.ndarray data loaded
    """
    try:
        if not os.path.exists(file_path):
            raise ArtifactNotFoundError(f"Array file not found: {file_path}", sys)
        with open(file_path, "rb") as file_obj:
            return np.load(file_obj)

    except InsureClaimError:
        raise
    except Exception as e:
        raise InsureClaimError(e, sys) from e


def sha256_file(file_path: str) -> str:
    """SHA-256 of a file, read in 1 MB chunks (the same method used to write the contract)."""
    try:
        if not os.path.exists(file_path):
            raise ArtifactNotFoundError(f"File not found: {file_path}", sys)
        h = hashlib.sha256()
        with open(file_path, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        return h.hexdigest()

    except InsureClaimError:
        raise
    except Exception as e:
        raise InsureClaimError(e, sys) from e


def verify_checksum(file_path: str, expected_sha256: str) -> None:
    """Raises ChecksumMismatchError if a weights file differs from the frozen contract."""
    actual = sha256_file(file_path)
    if actual.lower() != str(expected_sha256).lower():
        raise ChecksumMismatchError(
            f"Checksum mismatch for {file_path}: expected {str(expected_sha256)[:12]}..., got {actual[:12]}...", sys
        )
    logger.debug("Checksum OK: %s", file_path)


def list_images(folder: str) -> list:
    """Sorted list of image files (jpg/jpeg/png, any case) under a folder, searched recursively."""
    try:
        if not os.path.isdir(folder):
            raise DatasetNotFoundError(f"Image folder not found: {folder}", sys)
        return sorted(p for p in Path(folder).rglob("*") if p.suffix.lower() in IMAGE_EXTENSIONS)

    except InsureClaimError:
        raise
    except Exception as e:
        raise InsureClaimError(e, sys) from e


def drop_columns(df: DataFrame, cols: list) -> DataFrame:
    """
    drop the columns from a pandas DataFrame
    df: pandas DataFrame
    cols: list of columns to be dropped
    """
    logger.info("Entered drop_columns method of utils")

    try:
        df = df.drop(columns=cols)

        logger.info("Exited the drop_columns method of utils")

        return df
    except Exception as e:
        raise InsureClaimError(e, sys) from e