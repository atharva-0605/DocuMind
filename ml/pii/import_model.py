"""Safe verification, staging extraction, fingerprint reconciliation, and local import for Colab PII artifacts.

Designed for Subphases 2.4.2-2.4.5: validates archive checksums, ZIP safety/CRC, all 23
payload SHA-256 entries, checkpoint internal checksums, selection manifest consistency,
and Stage 2 dataset fingerprints before importing into models/pii/.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import stat
import tempfile
import time
import zipfile
from pathlib import Path
from typing import Any, Mapping

from tokenizers import Tokenizer
import torch
from transformers import AutoConfig, AutoModelForTokenClassification, AutoTokenizer

from ml.pii.config import (
    DEFAULT_PII_MAX_SEQ_LENGTH,
    DEFAULT_PII_STRIDE_TOKENS,
    PII_DATA_DIR,
    PII_MODELS_DIR,
)
from ml.pii.metrics import aggregate_window_predictions_to_document
from ml.pii.preprocess import EXPECTED_PHASE22_HASHES
from ml.pii.schema import BIO_LABELS, ID_TO_LABEL, LABEL_TO_ID, PII_ENTITY_TYPES
from ml.pii.tokenization import tokenize_document_windows

EXPECTED_COLAB_ARCHIVE_SHA256: str = (
    "d14322c48afd9e453e2d7b6fb7de2c1b1fe0e3868647faa7898a78ebbfc51766"
)
EXPECTED_FULL_WEIGHTS_SHA256: str = (
    "a350ac38db14ccb5e942b3dc0b14e9bf63482742c9c54149804b1d052146e3d1"
)
EXPECTED_ARCHIVE_ENTRY_COUNT: int = 24
EXPECTED_ARCHIVE_ALLOWLIST: frozenset[str] = frozenset(
    {
        "ATTRIBUTION_AND_LICENSES.txt",
        "baseline_vs_neural_comparison.json",
        "colab_dependency_versions.json",
        "dataset_fingerprints.json",
        "export_checksums.json",
        "export_metadata.json",
        "full/best_model/checksums.json",
        "full/best_model/config.json",
        "full/best_model/label_mappings.json",
        "full/best_model/model.safetensors",
        "full/best_model/model_metadata.json",
        "full/best_model/tokenizer.json",
        "full/best_model/tokenizer_config.json",
        "full/best_model/training_config.json",
        "full/best_model/training_history.json",
        "full/best_model/validation_metrics.json",
        "full/best_model/vocab.txt",
        "full/development_target_report.json",
        "full/full_validation_metrics.json",
        "full/training_summary.json",
        "representative_vs_full_comparison.json",
        "selected_model_training_history.json",
        "selection_manifest.json",
        "training_and_validation_plots.png",
    }
)


def sha256_file_stream(path: Path) -> str:
    """Compute SHA-256 checksum of a file via buffered 64 KiB streaming reads."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def validate_colab_archive_before_extract(
    zip_path: Path,
    *,
    expected_zip_sha256: str | None = EXPECTED_COLAB_ARCHIVE_SHA256,
    expected_allowlist: frozenset[str] = EXPECTED_ARCHIVE_ALLOWLIST,
    sidecar_sha256_path: Path | None = None,
) -> dict[str, Any]:
    """Perform strict pre-extraction integrity, SHA-256, ZIP CRC, and path safety checks."""
    zp = zip_path.resolve()
    if not zp.exists() or not zp.is_file():
        raise FileNotFoundError(f"Missing Colab export archive: {zp}")

    actual_zip_sha = sha256_file_stream(zp)
    if expected_zip_sha256 and actual_zip_sha != expected_zip_sha256:
        raise ValueError(
            f"Archive SHA-256 mismatch for {zp}: {actual_zip_sha} != {expected_zip_sha256}"
        )

    if sidecar_sha256_path is not None and sidecar_sha256_path.exists():
        sidecar_tok = sidecar_sha256_path.read_text(encoding="utf-8").strip().split()[0].lower()
        if sidecar_tok != actual_zip_sha:
            raise ValueError(
                f"Sidecar SHA-256 {sidecar_tok} disagrees with archive SHA-256 {actual_zip_sha}"
            )

    with zipfile.ZipFile(zp, "r") as zf:
        bad_crc = zf.testzip()
        if bad_crc is not None:
            raise ValueError(f"Corrupt ZIP CRC detected on member {bad_crc!r}")

        infos = zf.infolist()
        raw_names: list[str] = []
        casefold_names: set[str] = set()
        total_uncompressed = 0

        for info in infos:
            name = info.filename
            if name.endswith("/"):
                raise ValueError(f"Unexpected directory entry in archive allowlist: {name!r}")
            mode = info.external_attr >> 16
            if stat.S_ISLNK(mode):
                raise ValueError(f"Symlink entry rejected in archive: {name!r}")
            pm = Path(name)
            if (
                name.startswith("/")
                or name.startswith("\\")
                or pm.is_absolute()
                or ".." in pm.parts
                or ":" in name
            ):
                raise ValueError(f"Unsafe archive path rejected: {name!r}")
            if name in raw_names:
                raise ValueError(f"Duplicate archive entry rejected: {name!r}")
            if name.lower() in casefold_names:
                raise ValueError(f"Case-insensitive duplicate archive entry on Windows: {name!r}")
            raw_names.append(name)
            casefold_names.add(name.lower())
            total_uncompressed += int(info.file_size)

        if len(raw_names) != len(expected_allowlist):
            raise ValueError(
                f"Expected {len(expected_allowlist)} unique files in archive, got {len(raw_names)}"
            )
        entry_set = set(raw_names)
        if entry_set != expected_allowlist:
            unexpected = sorted(entry_set - expected_allowlist)
            missing = sorted(expected_allowlist - entry_set)
            raise ValueError(
                f"Archive allowlist mismatch (unexpected={unexpected}, missing={missing})"
            )

    return {
        "archive_path": str(zp),
        "archive_bytes": zp.stat().st_size,
        "archive_sha256": actual_zip_sha,
        "entry_count": len(raw_names),
        "total_uncompressed_bytes": total_uncompressed,
        "crc_verified": True,
    }


def _reconcile_dataset_fingerprints(
    exported_fp: Mapping[str, Any],
    data_dir: Path,
) -> dict[str, Any]:
    """Reconcile exported dataset_fingerprints.json with local Stage 2 preprocessing & frozen test reports."""
    local_pre_fp_path = data_dir / "reports/preprocessing_fingerprints.json"
    local_ds_fp_path = data_dir / "reports/dataset_fingerprints.json"
    frozen_manifest_path = data_dir / "reports/frozen_test_manifest.json"
    val_parquet_path = data_dir / "interim/validated_records.parquet"

    if not local_pre_fp_path.exists():
        raise FileNotFoundError(f"Missing local preprocessing fingerprints: {local_pre_fp_path}")
    local_pre_fp = json.loads(local_pre_fp_path.read_text(encoding="utf-8"))
    if dict(exported_fp) != dict(local_pre_fp):
        raise ValueError(
            "Exported dataset_fingerprints.json differs from local preprocessing_fingerprints.json!"
        )

    actual_frozen_sha = sha256_file_stream(frozen_manifest_path)
    actual_val_rec_sha = sha256_file_stream(val_parquet_path)
    expected_frozen_sha = EXPECTED_PHASE22_HASHES["reports/frozen_test_manifest.json"]
    if actual_frozen_sha != expected_frozen_sha:
        raise ValueError(
            f"Frozen test manifest hash changed! {actual_frozen_sha} != {expected_frozen_sha}"
        )
    if actual_val_rec_sha != EXPECTED_PHASE22_HASHES["interim/validated_records.parquet"]:
        raise ValueError("validated_records.parquet hash changed!")

    # Verify preprocessing_config.json, training_subset_manifest.json, and source_registry.json checksums
    extra_checks = {
        "preprocessing_config_sha256": sha256_file_stream(data_dir / "processed/preprocessing_config.json"),
        "training_subset_manifest_sha256": sha256_file_stream(data_dir / "processed/training_subset_manifest.json"),
        "source_registry_exists": (data_dir / "reports/source_registry.json").exists(),
        "dataset_fingerprints_report_exists": local_ds_fp_path.exists(),
    }
    if extra_checks["preprocessing_config_sha256"] != local_pre_fp["preprocessing_config_sha256"]:
        raise ValueError("Local preprocessing_config.json SHA-256 mismatch!")
    if extra_checks["training_subset_manifest_sha256"] != local_pre_fp["training_subset_manifest_sha256"]:
        raise ValueError("Local training_subset_manifest.json SHA-256 mismatch!")

    return {
        "exact_match_preprocessing_fingerprints": True,
        "train_parquet_sha256": local_pre_fp["train_parquet_sha256"],
        "validation_parquet_sha256": local_pre_fp["validation_parquet_sha256"],
        "frozen_test_manifest_sha256": actual_frozen_sha,
        "validated_records_parquet_sha256": actual_val_rec_sha,
        **extra_checks,
    }


def verify_staged_artifacts(
    staging_dir: Path,
    *,
    data_dir: Path | None = None,
    expected_weights_sha256: str | None = EXPECTED_FULL_WEIGHTS_SHA256,
) -> dict[str, Any]:
    """Verify all extracted checksums, candidate selection, metadata validity, and dataset fingerprints."""
    root_data = (data_dir or PII_DATA_DIR).resolve()
    export_checksums_path = staging_dir / "export_checksums.json"
    if not export_checksums_path.exists():
        raise FileNotFoundError(f"Missing export_checksums.json in {staging_dir}")
    export_checksums = json.loads(export_checksums_path.read_text(encoding="utf-8"))

    # 1. Verify all 23 payload files listed in export_checksums.json
    if len(export_checksums) != (EXPECTED_ARCHIVE_ENTRY_COUNT - 1):
        raise ValueError(
            f"Expected {EXPECTED_ARCHIVE_ENTRY_COUNT - 1} entries in export_checksums.json, "
            f"got {len(export_checksums)}"
        )
    for rel, exp_sha in export_checksums.items():
        fp = staging_dir / rel
        if not fp.exists():
            raise FileNotFoundError(f"Missing payload listed in export_checksums.json: {rel}")
        actual = sha256_file_stream(fp)
        if actual != exp_sha:
            raise ValueError(f"Payload checksum mismatch for {rel}: {actual} != {exp_sha}")

    # 2. Verify selected model weights & internal checkpoint checksums.json
    weights_path = staging_dir / "full/best_model/model.safetensors"
    weights_sha = sha256_file_stream(weights_path)
    if expected_weights_sha256 and weights_sha != expected_weights_sha256:
        raise ValueError(
            f"Model weights SHA-256 mismatch: {weights_sha} != {expected_weights_sha256}"
        )

    ckpt_dir = staging_dir / "full/best_model"
    internal_cksums = json.loads((ckpt_dir / "checksums.json").read_text(encoding="utf-8"))
    for fname, exp_sha in internal_cksums.items():
        fp = ckpt_dir / fname
        if not fp.exists():
            raise FileNotFoundError(f"Missing checkpoint file from checksums.json: {fname}")
        actual = sha256_file_stream(fp)
        if actual != exp_sha:
            raise ValueError(f"Internal checkpoint checksum mismatch for {fname}: {actual} != {exp_sha}")

    # 3. Verify selection_manifest & forbidden exclusions
    sel = json.loads((staging_dir / "selection_manifest.json").read_text(encoding="utf-8"))
    if sel.get("selected_candidate") != "full":
        raise ValueError(f"Expected selected_candidate='full', got {sel.get('selected_candidate')!r}")
    if sel.get("model_weights_sha256") != weights_sha:
        raise ValueError(
            f"selection_manifest weights hash {sel.get('model_weights_sha256')} != {weights_sha}"
        )

    for rel_f in staging_dir.rglob("*"):
        if rel_f.is_file():
            rel_s = str(rel_f.relative_to(staging_dir)).replace("\\", "/")
            if any(bad in rel_s.lower() for bad in ("optimizer", "trainer_state", ".parquet", ".csv", ".env", "representative/best_model")):
                raise ValueError(f"Forbidden artifact detected inside staged archive: {rel_s}")

    # 4. Validate dataset fingerprints against local workspace
    exported_fp = json.loads((staging_dir / "dataset_fingerprints.json").read_text(encoding="utf-8"))
    fp_reconcile = _reconcile_dataset_fingerprints(exported_fp, root_data)

    return {
        "payload_files_verified": len(export_checksums),
        "internal_checkpoint_files_verified": len(internal_cksums),
        "weights_sha256": weights_sha,
        "selected_candidate": sel["selected_candidate"],
        "validation_micro_f1": sel["full_validation_overall"]["micro_f1"],
        "validation_macro_f1": sel["full_validation_overall"]["macro_f1"],
        "fingerprint_reconciliation": fp_reconcile,
    }


def import_colab_pii_archive(
    *,
    zip_path: Path,
    sidecar_sha256_path: Path | None = None,
    dest_models_dir: Path | None = None,
    data_dir: Path | None = None,
    expected_zip_sha256: str | None = EXPECTED_COLAB_ARCHIVE_SHA256,
    expected_weights_sha256: str | None = EXPECTED_FULL_WEIGHTS_SHA256,
) -> dict[str, Any]:
    """End-to-end verified extraction into temp staging and permanent import under models/pii/."""
    target_root = (dest_models_dir or PII_MODELS_DIR).resolve()
    target_root.mkdir(parents=True, exist_ok=True)
    root_data = (data_dir or PII_DATA_DIR).resolve()

    precheck = validate_colab_archive_before_extract(
        zip_path,
        expected_zip_sha256=expected_zip_sha256,
        sidecar_sha256_path=sidecar_sha256_path,
    )

    with tempfile.TemporaryDirectory(prefix="docusafe_pii_stage_") as tmp_str:
        staging_dir = Path(tmp_str) / "extracted"
        staging_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(staging_dir)

        staged_verify = verify_staged_artifacts(
            staging_dir,
            data_dir=root_data,
            expected_weights_sha256=expected_weights_sha256,
        )

        # Avoid overwriting existing full model silently if present
        full_dest = target_root / "full"
        if full_dest.exists():
            backup_dir = target_root / f"backup_full_{precheck['archive_sha256'][:8]}"
            if backup_dir.exists():
                shutil.rmtree(backup_dir)
            shutil.move(str(full_dest), str(backup_dir))

        shutil.copytree(staging_dir / "full", full_dest)
        for root_file in staging_dir.iterdir():
            if root_file.is_file():
                shutil.copy2(root_file, target_root / root_file.name)

    # Re-verify all checksums at final destination after import!
    dest_verify = verify_staged_artifacts(
        target_root,
        data_dir=root_data,
        expected_weights_sha256=expected_weights_sha256,
    )

    return {
        "precheck": precheck,
        "staged_verification": staged_verify,
        "post_import_verification": dest_verify,
        "imported_dir": str(target_root),
        "best_model_dir": str(target_root / "full/best_model"),
    }


def load_verified_imported_pii_model(
    model_dir: Path | None = None,
    *,
    cpu_threads: int = 2,
    expected_weights_sha256: str | None = EXPECTED_FULL_WEIGHTS_SHA256,
) -> dict[str, Any]:
    """Load the imported Colab model & fast tokenizer cleanly on CPU (local_files_only=True)."""
    ckpt_dir = (model_dir or (PII_MODELS_DIR / "full/best_model")).resolve()
    if not (ckpt_dir / "model.safetensors").exists():
        raise FileNotFoundError(f"Missing model.safetensors in {ckpt_dir}")

    torch.set_num_threads(max(1, min(cpu_threads, os.cpu_count() or 2)))

    weights_sha = sha256_file_stream(ckpt_dir / "model.safetensors")
    if expected_weights_sha256 and weights_sha != expected_weights_sha256:
        raise ValueError(
            f"Imported weights SHA-256 mismatch: {weights_sha} != {expected_weights_sha256}"
        )

    t_tok0 = time.perf_counter()
    hf_fast_tok = AutoTokenizer.from_pretrained(
        str(ckpt_dir), use_fast=True, local_files_only=True, trust_remote_code=False
    )
    if not getattr(hf_fast_tok, "is_fast", False):
        raise RuntimeError("Loaded Transformers tokenizer is not a fast tokenizer.")
    fast_tok = Tokenizer.from_file(str(ckpt_dir / "tokenizer.json"))
    fast_tok.no_truncation()
    fast_tok.no_padding()
    tok_load_ms = round((time.perf_counter() - t_tok0) * 1000.0, 2)

    t_mod0 = time.perf_counter()
    cfg = AutoConfig.from_pretrained(str(ckpt_dir), local_files_only=True, trust_remote_code=False)
    model = AutoModelForTokenClassification.from_pretrained(
        str(ckpt_dir),
        config=cfg,
        use_safetensors=True,
        torch_dtype=torch.float32,
        local_files_only=True,
        trust_remote_code=False,
    )
    model.to(torch.device("cpu"))
    model.eval()
    model_load_ms = round((time.perf_counter() - t_mod0) * 1000.0, 2)

    # Exhaustive compatibility checks (Subphase 2.4.7)
    actual_l2i = {str(k): int(v) for k, v in model.config.label2id.items()}
    actual_i2l = {int(k): str(v) for k, v in model.config.id2label.items()}
    expected_l2i = dict(LABEL_TO_ID)
    expected_i2l = dict(ID_TO_LABEL)
    if actual_l2i != expected_l2i or actual_i2l != expected_i2l:
        raise ValueError("Reloaded model label mappings do not match canonical Stage 2 schema.")
    if {v: k for k, v in actual_l2i.items()} != actual_i2l:
        raise ValueError("label2id and id2label are not exact inverses.")
    if int(model.config.num_labels) != len(BIO_LABELS):
        raise ValueError(f"Expected {len(BIO_LABELS)} labels, got {model.config.num_labels}")

    total_params = sum(p.numel() for p in model.parameters())
    if total_params != 65205523:
        raise ValueError(f"Unexpected DistilBERT parameter count: {total_params}")
    for p in model.parameters():
        if not bool(torch.isfinite(p).all()):
            raise FloatingPointError("Non-finite parameter encountered in imported model.")

    if int(fast_tok.get_vocab_size()) != int(cfg.vocab_size) or int(cfg.vocab_size) != 28996:
        raise ValueError("Tokenizer vocabulary size mismatch with DistilBERT config (expected 28996).")
    special_ids = {
        "PAD": fast_tok.token_to_id("[PAD]"),
        "CLS": fast_tok.token_to_id("[CLS]"),
        "SEP": fast_tok.token_to_id("[SEP]"),
        "UNK": fast_tok.token_to_id("[UNK]"),
    }
    if special_ids != {"PAD": 0, "CLS": 101, "SEP": 102, "UNK": 100}:
        raise ValueError(f"Unexpected special token IDs: {special_ids}")

    return {
        "model": model,
        "tokenizer": fast_tok,
        "hf_fast_tokenizer": hf_fast_tok,
        "metadata": {
            "checkpoint_dir": str(ckpt_dir),
            "weights_sha256": weights_sha,
            "weights_bytes": (ckpt_dir / "model.safetensors").stat().st_size,
            "architecture": str(getattr(cfg, "model_type", "distilbert")),
            "total_parameters": total_params,
            "num_labels": int(cfg.num_labels),
            "vocab_size": int(cfg.vocab_size),
            "special_token_ids": special_ids,
            "hf_is_fast": bool(hf_fast_tok.is_fast),
            "hf_vocab_size": int(len(hf_fast_tok)),
            "cpu_threads": torch.get_num_threads(),
            "dtype": str(next(model.parameters()).dtype),
            "tokenizer_load_ms": tok_load_ms,
            "model_load_ms": model_load_ms,
        },
    }


def run_cpu_pii_smoke_inference(
    text: str,
    *,
    model: torch.nn.Module,
    tokenizer: Tokenizer,
    max_length: int = DEFAULT_PII_MAX_SEQ_LENGTH,
    stride: int = DEFAULT_PII_STRIDE_TOKENS,
) -> dict[str, Any]:
    """Run local CPU FP32 inference safely without logging raw sensitive text."""
    t0 = time.perf_counter()
    if not text or not text.strip():
        return {
            "entities": [],
            "num_windows": 0,
            "logits_shape": [0, 0, len(BIO_LABELS)],
            "finite_logits": True,
            "raw_invalid_bio_transitions": 0,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    tok_res = tokenize_document_windows(text, tokenizer, max_length=max_length, stride=stride)
    windows = tok_res["windows"]
    max_seq = max(w["sequence_length"] for w in windows)
    batch_ids = torch.zeros((len(windows), max_seq), dtype=torch.long)
    batch_attn = torch.zeros((len(windows), max_seq), dtype=torch.long)
    for i, w in enumerate(windows):
        sl = w["sequence_length"]
        batch_ids[i, :sl] = torch.tensor(w["input_ids"], dtype=torch.long)
        batch_attn[i, :sl] = torch.tensor(w["attention_mask"], dtype=torch.long)

    with torch.inference_mode():
        outputs = model(input_ids=batch_ids, attention_mask=batch_attn)
        logits = outputs.logits

    if logits.shape != (len(windows), max_seq, len(BIO_LABELS)):
        raise RuntimeError(f"Unexpected logits shape: {tuple(logits.shape)}")
    finite_logits = bool(torch.isfinite(logits).all())
    if not finite_logits:
        raise FloatingPointError("Non-finite output logits during CPU smoke inference.")

    pred_batch = logits.argmax(dim=-1).cpu().tolist()
    win_preds = []
    for w, p_ids in zip(windows, pred_batch):
        sl = w["sequence_length"]
        win_preds.append(
            {
                "window_index": w["window_index"],
                "num_windows": w["num_windows"],
                "content_start_token": w["content_start_token"],
                "content_end_token": w["content_end_token"],
                "doc_token_indices": w["doc_token_indices"][:sl],
                "offsets": w["offsets"][:sl],
                "pred_label_ids": p_ids[:sl],
            }
        )

    raw_spans, bio_st = aggregate_window_predictions_to_document(win_preds)
    canonical_set = frozenset(PII_ENTITY_TYPES)
    entities = []
    for sp in raw_spans:
        st, en, lbl = int(sp["start"]), int(sp["end"]), str(sp["label"])
        if lbl not in canonical_set:
            raise ValueError(f"Non-canonical predicted label: {lbl}")
        if st < 0 or en > len(text) or st >= en:
            raise ValueError(f"Invalid predicted span bounds ({st}, {en}) for len={len(text)}")
        entities.append({"label": lbl, "start": st, "end": en, "text": text[st:en]})

    return {
        "entities": entities,
        "num_windows": len(windows),
        "logits_shape": list(logits.shape),
        "finite_logits": finite_logits,
        "raw_invalid_bio_transitions": bio_st["raw_invalid_bio_transitions"],
        "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }

