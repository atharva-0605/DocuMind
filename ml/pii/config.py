"""Stage 2 configuration and isolated PII workspace path resolution.

Reuses Stage 1 PROJECT_ROOT, DATA_DIR, and MODELS_DIR conventions from ml.config without
modifying any Stage 1 settings or downloading deep learning weights/datasets.
"""

from __future__ import annotations

import os
from pathlib import Path

from ml.config import DATA_DIR, MODELS_DIR

# Proposed primary Stage 2 backbone checkpoint (evaluated in Phase 2.1; not downloaded here).
PROPOSED_BASE_CHECKPOINT: str = "distilbert/distilbert-base-cased"
ALTERNATIVE_UNCASED_CHECKPOINT: str = "distilbert/distilbert-base-uncased"

# Planned bounded sliding-window sequence parameters for Phase 2.3/2.4.
DEFAULT_PII_MAX_SEQ_LENGTH: int = 384
DEFAULT_PII_STRIDE_TOKENS: int = 64

PII_WORKSPACE_SUBDIRS: tuple[str, ...] = (
    "raw",
    "interim",
    "processed",
    "external",
    "reports",
)


def resolve_pii_data_dir(stage1_data_dir: Path = DATA_DIR) -> Path:
    """Resolve Stage 2 external PII dataset workspace (defaults to sibling DocuSafe_PII_Data)."""
    raw_value = os.getenv("DOCUSAFE_PII_DATA_DIR", "").strip()
    if raw_value:
        return Path(raw_value).expanduser().resolve()
    return (stage1_data_dir.parent / "DocuSafe_PII_Data").resolve()


def resolve_pii_models_dir(stage1_models_dir: Path = MODELS_DIR) -> Path:
    """Resolve Stage 2 PII model artifacts directory (defaults to models/pii)."""
    raw_value = os.getenv("DOCUSAFE_PII_MODELS_DIR", "").strip()
    if raw_value:
        return Path(raw_value).expanduser().resolve()
    return (stage1_models_dir / "pii").resolve()


def get_pii_workspace_subdirs(pii_data_dir: Path | None = None) -> dict[str, Path]:
    """Return paths to planned Stage 2 dataset subdirectories."""
    root = (pii_data_dir or resolve_pii_data_dir()).resolve()
    return {name: root / name for name in PII_WORKSPACE_SUBDIRS}


def ensure_pii_workspace_dirs(pii_data_dir: Path | None = None) -> dict[str, Path]:
    """Create empty external PII workspace folders safely without downloading datasets."""
    dirs = get_pii_workspace_subdirs(pii_data_dir)
    for path in dirs.values():
        path.mkdir(parents=True, exist_ok=True)
    return dirs


PII_DATA_DIR: Path = resolve_pii_data_dir()
PII_MODELS_DIR: Path = resolve_pii_models_dir()
