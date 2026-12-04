"""Dataset and manifest verification tests for DocuSafe AI Stage 1, Phase 1.2."""

from __future__ import annotations

import csv
import subprocess
from pathlib import Path

from ml.config import DATA_DIR, DOCUMENT_CLASSES, PROJECT_ROOT, RAW_DATA_DIR, UNKNOWN_CLASS
from ml.download_data import MANIFEST_COLUMNS

ALLOWED_LABELS = set(DOCUMENT_CLASSES) | {UNKNOWN_CLASS}
ALLOWED_FORMATS = {"pdf", "jpg", "png"}


def _load_manifest_rows() -> list[dict[str, str]]:
    manifest_path = DATA_DIR / "manifest.csv"
    assert manifest_path.is_file(), f"Missing manifest.csv at {manifest_path}"
    with manifest_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        assert tuple(reader.fieldnames or ()) == MANIFEST_COLUMNS
        rows = list(reader)
    assert len(rows) > 0, "manifest.csv must not be empty"
    return rows


def test_canonical_labels_and_unknown_separation() -> None:
    """Verify manifest labels match canonical classes and Unknown stays separate."""
    rows = _load_manifest_rows()
    labels_present = {r["label"] for r in rows}
    assert labels_present.issubset(ALLOWED_LABELS)
    for cls in DOCUMENT_CLASSES:
        assert cls in labels_present, f"Missing known class in manifest: {cls}"
    assert UNKNOWN_CLASS in labels_present, "Missing Unknown evaluation samples"
    assert UNKNOWN_CLASS not in DOCUMENT_CLASSES

    for row in rows:
        rel = Path(row["file_path"])
        if row["label"] == UNKNOWN_CLASS:
            assert rel.parts[:2] == ("raw", "unknown")
        else:
            assert rel.parts[:2] == ("raw", row["label"].lower())
            assert rel.parts[1] != "unknown"


def test_manifest_files_exist_and_formats_valid() -> None:
    """Verify every manifest row points to an existing non-empty supported file."""
    rows = _load_manifest_rows()
    for row in rows:
        assert row["file_format"] in ALLOWED_FORMATS
        assert row["usage_status"].strip() != ""
        assert row["license"].strip() != ""
        rel = Path(row["file_path"])
        assert not rel.is_absolute(), f"file_path must be relative to DATA_DIR: {rel}"
        full_path = DATA_DIR / rel
        assert full_path.is_file(), f"Missing dataset file: {full_path}"
        assert full_path.stat().st_size > 0, f"Empty dataset file: {full_path}"


def test_no_exact_sha256_duplicates() -> None:
    """Verify exact SHA-256 duplicates are excluded across the dataset."""
    rows = _load_manifest_rows()
    hashes = [r["sha256"] for r in rows]
    assert all(len(h) == 64 for h in hashes)
    assert len(hashes) == len(set(hashes)), "Duplicate SHA-256 hashes detected in manifest"

    doc_ids = [r["document_id"] for r in rows]
    assert len(doc_ids) == len(set(doc_ids)), "Duplicate document_id entries in manifest"


def test_data_dir_and_git_exclusions() -> None:
    """Verify DATA_DIR resolves externally and dataset/manifest paths are excluded from Git."""
    assert DATA_DIR.is_dir()
    assert RAW_DATA_DIR.is_dir()
    assert DATA_DIR != PROJECT_ROOT / "data"

    for ignored in (".env", "data/raw/sample.pdf", "data/processed/split.csv"):
        res = subprocess.run(
            ["git", "check-ignore", "-q", ignored],
            cwd=PROJECT_ROOT,
            check=False,
        )
        assert res.returncode == 0, f"Expected Git to ignore {ignored}"

    # Verify no files from DATA_DIR are tracked inside the Git repository.
    tracked = subprocess.run(
        ["git", "ls-files"],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    tracked_lines = tracked.stdout.splitlines()
    assert "manifest.csv" not in tracked_lines
    assert ".env" not in tracked_lines
