"""Focused Stage 2, Phase 2.1 initialization, configuration, and schema consistency tests."""

from __future__ import annotations

from pathlib import Path

from ml.config import DATA_DIR, MODELS_DIR, PROJECT_ROOT
from ml.pii import (
    BIO_LABELS,
    DEFERRED_ENTITY_TYPES,
    ID_TO_LABEL,
    INDIAN_IDENTIFIER_NOTES,
    LABEL_TO_ID,
    PII_ENTITY_TYPES,
    PROPOSED_BASE_CHECKPOINT,
    resolve_pii_data_dir,
    resolve_pii_models_dir,
)
from ml.pii.config import PII_WORKSPACE_SUBDIRS, get_pii_workspace_subdirs
from ml.pii.schema import is_valid_bio_transition


def test_pii_path_resolution_defaults_and_env_overrides(monkeypatch, tmp_path: Path) -> None:
    """Verify DOCUSAFE_PII_DATA_DIR and DOCUSAFE_PII_MODELS_DIR resolve cleanly without disturbing Stage 1."""
    monkeypatch.delenv("DOCUSAFE_PII_DATA_DIR", raising=False)
    monkeypatch.delenv("DOCUSAFE_PII_MODELS_DIR", raising=False)

    default_data = resolve_pii_data_dir()
    default_models = resolve_pii_models_dir()
    assert default_data == (DATA_DIR.parent / "DocuSafe_PII_Data").resolve()
    assert default_models == (MODELS_DIR / "pii").resolve()

    subdirs = get_pii_workspace_subdirs(default_data)
    assert tuple(subdirs.keys()) == PII_WORKSPACE_SUBDIRS

    custom_data = tmp_path / "pii_data"
    custom_models = tmp_path / "pii_models"
    monkeypatch.setenv("DOCUSAFE_PII_DATA_DIR", str(custom_data))
    monkeypatch.setenv("DOCUSAFE_PII_MODELS_DIR", str(custom_models))
    assert resolve_pii_data_dir() == custom_data.resolve()
    assert resolve_pii_models_dir() == custom_models.resolve()


def test_canonical_pii_schema_and_bio_mappings() -> None:
    """Verify 9 canonical PII classes, stable 19-tag BIO bijection, and transition rules."""
    assert len(PII_ENTITY_TYPES) == 9
    assert len(set(PII_ENTITY_TYPES)) == 9
    assert set(PII_ENTITY_TYPES).isdisjoint(set(DEFERRED_ENTITY_TYPES))
    for ind_cat in ("AADHAAR", "PAN", "UPI_ID"):
        assert ind_cat in DEFERRED_ENTITY_TYPES
        assert ind_cat in INDIAN_IDENTIFIER_NOTES

    assert BIO_LABELS[0] == "O"
    assert len(BIO_LABELS) == 1 + 2 * len(PII_ENTITY_TYPES) == 19
    assert len(LABEL_TO_ID) == len(ID_TO_LABEL) == len(BIO_LABELS)
    for idx, label in enumerate(BIO_LABELS):
        assert LABEL_TO_ID[label] == idx
        assert ID_TO_LABEL[idx] == label

    assert is_valid_bio_transition("O", "B-PERSON") is True
    assert is_valid_bio_transition("B-PERSON", "I-PERSON") is True
    assert is_valid_bio_transition("O", "I-PERSON") is False
    assert is_valid_bio_transition("B-EMAIL", "I-PERSON") is False
    assert PROPOSED_BASE_CHECKPOINT == "distilbert/distilbert-base-cased"


def test_gitignore_protects_stage2_models_and_weights() -> None:
    """Verify Stage 2 model weights and PII workspace markers are protected in .gitignore."""
    gi = (PROJECT_ROOT / ".gitignore").read_text(encoding="utf-8")
    for required in ("models/pii/*", "!models/pii/.gitkeep", "*.safetensors", "*.bin", "*.pt"):
        assert required in gi
