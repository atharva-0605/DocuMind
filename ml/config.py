"""Minimal Stage 1 configuration and canonical document class definitions."""

from __future__ import annotations

import os
import shutil
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent

# Load environment variables from .env in the project root if present.
load_dotenv(PROJECT_ROOT / ".env")

# Single canonical definition of the five supervised document classes.
# "Unknown" is a rejection outcome for unsupported/uncertain documents,
# never a supervised training class.
DOCUMENT_CLASSES: tuple[str, ...] = (
    "Invoice",
    "Receipt",
    "Resume",
    "Letter",
    "Form",
)
UNKNOWN_CLASS: str = "Unknown"


def resolve_data_dir() -> Path:
    """Return the configured dataset root directory, defaulting to ./data."""
    raw_value = os.getenv("DATA_DIR", "").strip()
    if raw_value:
        return Path(raw_value).expanduser().resolve()
    return PROJECT_ROOT / "data"


def resolve_models_dir() -> Path:
    """Return the configured model artifact directory, defaulting to ./models."""
    raw_value = os.getenv("MODELS_DIR", "").strip()
    if raw_value:
        return Path(raw_value).expanduser().resolve()
    return PROJECT_ROOT / "models"


def resolve_tesseract_cmd() -> str | None:
    """Return the Tesseract OCR executable path from env, PATH, or standard location."""
    env_cmd = os.getenv("TESSERACT_CMD", "").strip()
    if env_cmd:
        return env_cmd

    path_cmd = shutil.which("tesseract")
    if path_cmd:
        return path_cmd

    windows_default = Path(r"C:\Program Files\Tesseract-OCR\tesseract.exe")
    if windows_default.exists():
        return str(windows_default)

    return None


DATA_DIR: Path = resolve_data_dir()
RAW_DATA_DIR: Path = DATA_DIR / "raw"
PROCESSED_DATA_DIR: Path = DATA_DIR / "processed"
MODELS_DIR: Path = resolve_models_dir()
TESSERACT_CMD: str | None = resolve_tesseract_cmd()


def resolve_v3_data_dir(v2_data_dir: Path = DATA_DIR) -> Path:
    """Return the separate Version 3 dataset workspace directory without mutating V2."""
    raw_value = os.getenv("DATA_DIR_V3", "").strip()
    if raw_value:
        return Path(raw_value).expanduser().resolve()
    return v2_data_dir.parent / "DocuSafe_Data_V3"


V3_DATA_DIR: Path = resolve_v3_data_dir()
