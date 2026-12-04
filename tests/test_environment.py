"""Environment smoke tests for DocuSafe AI Stage 1, Phase 1.1."""

from __future__ import annotations

import importlib
import subprocess
import sys
from pathlib import Path

from ml.config import (
    DATA_DIR,
    DOCUMENT_CLASSES,
    MODELS_DIR,
    PROCESSED_DATA_DIR,
    PROJECT_ROOT,
    RAW_DATA_DIR,
    TESSERACT_CMD,
    UNKNOWN_CLASS,
    resolve_data_dir,
)


def test_required_packages_importable() -> None:
    """Verify all Stage 1 dependencies can be imported."""
    modules = (
        "numpy",
        "pandas",
        "sklearn",
        "pymupdf",
        "pytesseract",
        "PIL",
        "joblib",
        "matplotlib",
        "dotenv",
        "pytest",
    )
    for mod in modules:
        assert importlib.import_module(mod) is not None


def test_running_in_project_venv() -> None:
    """Verify pytest runs inside the project's .venv interpreter."""
    exe_path = Path(sys.executable).resolve()
    assert ".venv" in exe_path.parts


def test_project_directories_exist() -> None:
    """Verify essential Stage 1 directories exist."""
    for directory in (
        PROJECT_ROOT / "ml",
        PROJECT_ROOT / "data",
        PROJECT_ROOT / "data" / "raw",
        PROJECT_ROOT / "data" / "processed",
        PROJECT_ROOT / "models",
        PROJECT_ROOT / "tests",
    ):
        assert directory.is_dir(), f"Missing directory: {directory}"


def test_canonical_document_classes() -> None:
    """Verify the five supervised classes and exclusion of Unknown."""
    expected = ("Invoice", "Receipt", "Resume", "Letter", "Form")
    assert DOCUMENT_CLASSES == expected
    assert len(DOCUMENT_CLASSES) == 5
    assert UNKNOWN_CLASS == "Unknown"
    assert UNKNOWN_CLASS not in DOCUMENT_CLASSES


def test_data_dir_configuration(monkeypatch, tmp_path) -> None:
    """Verify DATA_DIR defaults inside the project and supports overrides."""
    assert RAW_DATA_DIR == DATA_DIR / "raw"
    assert PROCESSED_DATA_DIR == DATA_DIR / "processed"
    assert MODELS_DIR == PROJECT_ROOT / "models"

    monkeypatch.delenv("DATA_DIR", raising=False)
    assert resolve_data_dir() == PROJECT_ROOT / "data"

    custom_dir = tmp_path / "external_data"
    monkeypatch.setenv("DATA_DIR", str(custom_dir))
    assert resolve_data_dir() == custom_dir.resolve()


def test_tesseract_ocr_available() -> None:
    """Verify Tesseract OCR executable is detected and supports English."""
    assert TESSERACT_CMD is not None, "Tesseract OCR executable was not detected."
    assert Path(TESSERACT_CMD).is_file(), f"Tesseract path does not exist: {TESSERACT_CMD}"

    result = subprocess.run(
        [TESSERACT_CMD, "--list-langs"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "eng" in result.stdout.splitlines()


def test_gitignore_protects_datasets_and_sensitive_files() -> None:
    """Verify .gitignore excludes venv, env, datasets, models, and sensitive documents."""
    protected_paths = [
        ".venv/",
        ".env",
        "data/raw/sample.pdf",
        "data/processed/clean.csv",
        "models/classifier.joblib",
        "sensitive.pdf",
        "scan.png",
        "receipt.jpg",
    ]
    for rel_path in protected_paths:
        res = subprocess.run(
            ["git", "check-ignore", "-q", rel_path],
            cwd=PROJECT_ROOT,
            check=False,
        )
        assert res.returncode == 0, f"Expected Git to ignore {rel_path}"

    tracked_placeholders = [
        "data/raw/.gitkeep",
        "data/processed/.gitkeep",
        "models/.gitkeep",
        ".env.example",
        "requirements.txt",
    ]
    for rel_path in tracked_placeholders:
        res = subprocess.run(
            ["git", "check-ignore", "-q", rel_path],
            cwd=PROJECT_ROOT,
            check=False,
        )
        assert res.returncode != 0, f"Expected Git NOT to ignore {rel_path}"
