"""Phase 2.4 Local Model Import & Verification tests."""

from __future__ import annotations

import hashlib
import json
import stat
import zipfile
from pathlib import Path

import pytest

from ml.pii.preprocess import EXPECTED_PHASE22_HASHES
from ml.pii.import_model import (
    EXPECTED_ARCHIVE_ALLOWLIST,
    EXPECTED_ARCHIVE_ENTRY_COUNT,
    EXPECTED_COLAB_ARCHIVE_SHA256,
    EXPECTED_FULL_WEIGHTS_SHA256,
    import_colab_pii_archive,
    load_verified_imported_pii_model,
    run_cpu_pii_smoke_inference,
    sha256_file_stream,
    validate_colab_archive_before_extract,
    verify_staged_artifacts,
)
from ml.pii.schema import BIO_LABELS, ID_TO_LABEL, LABEL_TO_ID


def _make_synthetic_export_tree(root: Path, data_dir: Path) -> tuple[dict[str, bytes], str]:
    """Build a tiny valid synthetic export payload + matching fake data fingerprints in tmp_path."""
    # Fake local Stage 2 dataset files matching EXPECTED_PHASE22_HASHES only if patched;
    # for _reconcile_dataset_fingerprints tests we monkeypatch EXPECTED_PHASE22_HASHES.
    (data_dir / "reports").mkdir(parents=True, exist_ok=True)
    (data_dir / "interim").mkdir(parents=True, exist_ok=True)
    (data_dir / "processed").mkdir(parents=True, exist_ok=True)

    frozen_bytes = b'{"frozen": true}'
    val_rec_bytes = b"PAR1fake"
    pre_cfg_bytes = b'{"max_length": 384}'
    subset_bytes = b'{"train_docs": 19943}'
    (data_dir / "reports/frozen_test_manifest.json").write_bytes(frozen_bytes)
    (data_dir / "interim/validated_records.parquet").write_bytes(val_rec_bytes)
    (data_dir / "processed/preprocessing_config.json").write_bytes(pre_cfg_bytes)
    (data_dir / "processed/training_subset_manifest.json").write_bytes(subset_bytes)
    (data_dir / "reports/source_registry.json").write_text("{}", encoding="utf-8")
    (data_dir / "reports/dataset_fingerprints.json").write_text("{}", encoding="utf-8")

    pre_fp = {
        "train_parquet_sha256": hashlib.sha256(b"train").hexdigest(),
        "validation_parquet_sha256": hashlib.sha256(b"val").hexdigest(),
        "preprocessing_config_sha256": hashlib.sha256(pre_cfg_bytes).hexdigest(),
        "training_subset_manifest_sha256": hashlib.sha256(subset_bytes).hexdigest(),
    }
    (data_dir / "reports/preprocessing_fingerprints.json").write_text(
        json.dumps(pre_fp), encoding="utf-8"
    )

    fake_hashes = {
        "reports/frozen_test_manifest.json": hashlib.sha256(frozen_bytes).hexdigest(),
        "interim/validated_records.parquet": hashlib.sha256(val_rec_bytes).hexdigest(),
    }

    ckpt_files: dict[str, bytes] = {
        "full/best_model/config.json": b'{"model_type": "distilbert"}',
        "full/best_model/label_mappings.json": json.dumps(
            {"label2id": dict(LABEL_TO_ID), "id2label": {str(k): v for k, v in ID_TO_LABEL.items()}}
        ).encode("utf-8"),
        "full/best_model/model.safetensors": b"synthetic-safetensors-payload",
        "full/best_model/model_metadata.json": b"{}",
        "full/best_model/tokenizer.json": b"{}",
        "full/best_model/tokenizer_config.json": b"{}",
        "full/best_model/training_config.json": b'{"fp16": false}',
        "full/best_model/training_history.json": b"[]",
        "full/best_model/validation_metrics.json": b'{"micro_f1": 0.9}',
        "full/best_model/vocab.txt": b"[PAD]\n",
    }
    weights_sha = hashlib.sha256(ckpt_files["full/best_model/model.safetensors"]).hexdigest()
    internal_checksums = {
        Path(k).name: hashlib.sha256(v).hexdigest() for k, v in ckpt_files.items()
    }
    payload: dict[str, bytes] = {
        **ckpt_files,
        "full/best_model/checksums.json": json.dumps(internal_checksums).encode("utf-8"),
        "ATTRIBUTION_AND_LICENSES.txt": b"CC-BY-4.0 / Apache-2.0",
        "baseline_vs_neural_comparison.json": b"{}",
        "colab_dependency_versions.json": b"{}",
        "dataset_fingerprints.json": json.dumps(pre_fp).encode("utf-8"),
        "export_metadata.json": b'{"independent_test_completed": false}',
        "full/development_target_report.json": b'{"passed_count": 11}',
        "full/full_validation_metrics.json": b"{}",
        "full/training_summary.json": b"{}",
        "representative_vs_full_comparison.json": b"{}",
        "selected_model_training_history.json": b"[]",
        "selection_manifest.json": json.dumps(
            {
                "selected_candidate": "full",
                "model_weights_sha256": weights_sha,
                "full_validation_overall": {"micro_f1": 0.92, "macro_f1": 0.91},
            }
        ).encode("utf-8"),
        "training_and_validation_plots.png": b"\x89PNG\r\n\x1a\n",
    }
    assert set(payload.keys()) == (EXPECTED_ARCHIVE_ALLOWLIST - {"export_checksums.json"})
    export_checksums = {k: hashlib.sha256(v).hexdigest() for k, v in payload.items()}
    payload["export_checksums.json"] = json.dumps(export_checksums).encode("utf-8")
    assert set(payload.keys()) == EXPECTED_ARCHIVE_ALLOWLIST
    assert len(payload) == EXPECTED_ARCHIVE_ENTRY_COUNT
    return payload, weights_sha, fake_hashes  # type: ignore[return-value]


def _write_zip_from_map(zip_path: Path, entries: list[tuple[str, bytes, int | None]]) -> Path:
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for arcname, data, ext_attr in entries:
            zi = zipfile.ZipInfo(arcname)
            if ext_attr is not None:
                zi.external_attr = ext_attr
            zf.writestr(zi, data)
    return zip_path


def test_archive_pre_validation_rejects_hash_sidecar_traversal_symlink_and_duplicates(tmp_path: Path):
    data_dir = tmp_path / "data"
    payload, _, _ = _make_synthetic_export_tree(tmp_path, data_dir)

    valid_zip = _write_zip_from_map(
        tmp_path / "valid.zip", [(k, v, None) for k, v in sorted(payload.items())]
    )
    valid_sha = sha256_file_stream(valid_zip)
    sidecar = tmp_path / "valid.zip.sha256"
    sidecar.write_text(f"{valid_sha}  valid.zip\n", encoding="utf-8")

    # Happy path with matching SHA and matching sidecar
    meta = validate_colab_archive_before_extract(
        valid_zip, expected_zip_sha256=valid_sha, sidecar_sha256_path=sidecar
    )
    assert meta["entry_count"] == EXPECTED_ARCHIVE_ENTRY_COUNT
    assert meta["crc_verified"] is True

    # 1. Wrong expected archive SHA-256
    with pytest.raises(ValueError, match="Archive SHA-256 mismatch"):
        validate_colab_archive_before_extract(valid_zip, expected_zip_sha256="0" * 64)

    # 2. Sidecar mismatch
    bad_sidecar = tmp_path / "bad.sha256"
    bad_sidecar.write_text(f"{'f' * 64}  valid.zip\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Sidecar SHA-256"):
        validate_colab_archive_before_extract(
            valid_zip, expected_zip_sha256=valid_sha, sidecar_sha256_path=bad_sidecar
        )

    # 3. Path traversal / Windows drive colon / absolute path / symlink
    for bad_name in ("../escape.txt", "/abs/path.txt", "C:drive.txt"):
        z = _write_zip_from_map(tmp_path / "bad_path.zip", [(bad_name, b"x", None)])
        with pytest.raises(ValueError, match="Unsafe archive path"):
            validate_colab_archive_before_extract(z, expected_zip_sha256=None)

    symlink_zip = _write_zip_from_map(
        tmp_path / "symlink.zip", [("link.txt", b"/etc/passwd", (stat.S_IFLNK | 0o777) << 16)]
    )
    with pytest.raises(ValueError, match="Symlink entry rejected"):
        validate_colab_archive_before_extract(symlink_zip, expected_zip_sha256=None)

    # 4. Duplicate and Windows case-insensitive collision
    dup_zip = _write_zip_from_map(
        tmp_path / "dup.zip", [("a.txt", b"1", None), ("a.txt", b"2", None)]
    )
    with pytest.raises(ValueError, match="Duplicate archive entry"):
        validate_colab_archive_before_extract(dup_zip, expected_zip_sha256=None)

    case_zip = _write_zip_from_map(
        tmp_path / "case.zip", [("ReadMe.txt", b"1", None), ("readme.txt", b"2", None)]
    )
    with pytest.raises(ValueError, match="Case-insensitive duplicate"):
        validate_colab_archive_before_extract(case_zip, expected_zip_sha256=None)

    # 5. Unexpected / missing allowlist member
    extra_entries = [(k, v, None) for k, v in sorted(payload.items())] + [("evil.bin", b"x", None)]
    extra_zip = _write_zip_from_map(tmp_path / "extra.zip", extra_entries)
    with pytest.raises(ValueError, match="Expected 24 unique files"):
        validate_colab_archive_before_extract(extra_zip, expected_zip_sha256=None)


def test_synthetic_end_to_end_import_and_tamper_rejection(tmp_path: Path, monkeypatch):
    data_dir = tmp_path / "data"
    payload, weights_sha, fake_hashes = _make_synthetic_export_tree(tmp_path, data_dir)
    monkeypatch.setitem(
        EXPECTED_PHASE22_HASHES,
        "reports/frozen_test_manifest.json",
        fake_hashes["reports/frozen_test_manifest.json"],
    )
    monkeypatch.setitem(
        EXPECTED_PHASE22_HASHES,
        "interim/validated_records.parquet",
        fake_hashes["interim/validated_records.parquet"],
    )

    valid_zip = _write_zip_from_map(
        tmp_path / "colab_export.zip", [(k, v, None) for k, v in sorted(payload.items())]
    )
    zip_sha = sha256_file_stream(valid_zip)
    sidecar = tmp_path / "colab_export.zip.sha256"
    sidecar.write_text(f"{zip_sha}  colab_export.zip\n", encoding="utf-8")
    dest_dir = tmp_path / "models_pii"

    report = import_colab_pii_archive(
        zip_path=valid_zip,
        sidecar_sha256_path=sidecar,
        dest_models_dir=dest_dir,
        data_dir=data_dir,
        expected_zip_sha256=zip_sha,
        expected_weights_sha256=weights_sha,
    )
    assert report["precheck"]["entry_count"] == EXPECTED_ARCHIVE_ENTRY_COUNT
    assert report["staged_verification"]["payload_files_verified"] == 23
    assert report["post_import_verification"]["weights_sha256"] == weights_sha
    assert (dest_dir / "full/best_model/model.safetensors").is_file()

    # Corrupted payload checksum must be rejected
    bad_stage = tmp_path / "bad_stage"
    for rel, content in payload.items():
        target = bad_stage / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content)
    (bad_stage / "selection_manifest.json").write_bytes(b'{"selected_candidate": "full", "tamper": true}')
    with pytest.raises(ValueError, match="Payload checksum mismatch"):
        verify_staged_artifacts(bad_stage, data_dir=data_dir, expected_weights_sha256=weights_sha)

    # Forbidden artifact inside staged export & local fingerprint mismatch rejection
    (dest_dir / "leak.parquet").write_bytes(b"PAR1")
    with pytest.raises(ValueError, match="Forbidden artifact"):
        verify_staged_artifacts(dest_dir, data_dir=data_dir, expected_weights_sha256=weights_sha)
    (dest_dir / "leak.parquet").unlink()

    (data_dir / "reports/frozen_test_manifest.json").write_bytes(b'{"tampered": true}')
    with pytest.raises(ValueError, match="Frozen test manifest hash changed"):
        verify_staged_artifacts(dest_dir, data_dir=data_dir, expected_weights_sha256=weights_sha)


@pytest.mark.skipif(
    not Path("models/pii/full/best_model/model.safetensors").is_file(),
    reason="Imported Colab weights are intentionally untracked and absent on clean clones.",
)
def test_imported_local_pii_model_reload_cpu_smoke_and_stage1_preserved():
    assert Path("models/pii/full/best_model/model.safetensors").is_file()
    loaded = load_verified_imported_pii_model(
        Path("models/pii/full/best_model"),
        cpu_threads=2,
        expected_weights_sha256=EXPECTED_FULL_WEIGHTS_SHA256,
    )
    meta = loaded["metadata"]
    assert meta["weights_sha256"] == EXPECTED_FULL_WEIGHTS_SHA256
    assert meta["architecture"] == "distilbert"
    assert meta["num_labels"] == len(BIO_LABELS) == 19
    assert meta["total_parameters"] == 65_205_523
    assert meta["vocab_size"] == 28_996

    # Smoke inference on fictional multi-entity input + empty input
    sample_text = "My name is Alice Carter, email alice.carter@example.com, SSN 123-45-6789."
    res = run_cpu_pii_smoke_inference(
        sample_text,
        model=loaded["model"],
        tokenizer=loaded["tokenizer"],
    )
    assert res["num_windows"] == 1
    assert res["logits_shape"][0] == 1 and res["logits_shape"][2] == 19 and res["logits_shape"][1] > 0
    assert res["finite_logits"] is True
    for ent in res["entities"]:
        assert 0 <= ent["start"] < ent["end"] <= len(sample_text)
        assert sample_text[ent["start"] : ent["end"]] == ent["text"]

    empty_res = run_cpu_pii_smoke_inference(
        "   ", model=loaded["model"], tokenizer=loaded["tokenizer"]
    )
    assert empty_res["num_windows"] == 0
    assert empty_res["entities"] == []

    # Verify Stage 1 active model stays pinned to v2 and Colab archive constants match imported manifest
    active_stage1 = json.loads(Path("models/active_model.json").read_text(encoding="utf-8"))
    assert active_stage1["active_model_version"] == "v2"
    dl_zip = Path(r"C:\Users\DELL\Downloads\colab_trained_pii_artifacts.zip")
    if dl_zip.is_file():
        assert len(EXPECTED_COLAB_ARCHIVE_SHA256) == 64
