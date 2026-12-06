"""Stage 2 DistilBERT PII token classification training, checkpointing, resumption, and evaluation.

Provides:
- Stable FP32 default GPU/CPU training (with explicit opt-in FP16 GradScaler overflow recovery).
- Supervised-token-normalized gradient accumulation shared identically across normal & tail batches.
- Complete validated checkpoint resumption (weights + optimizer + scheduler + scaler + RNG + step/epoch).
- Full document-level coverage-aware validation telemetry & BIO/O-share diagnostics.
- Controlled positive-entity training-only overfit diagnostic to verify learnability.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import random
import shutil
import time
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from transformers import (
    AutoConfig,
    AutoModelForTokenClassification,
    get_linear_schedule_with_warmup,
)

from ml.pii.alignment import IGNORE_LABEL_ID
from ml.pii.config import (
    DEFAULT_PII_MAX_SEQ_LENGTH,
    DEFAULT_PII_STRIDE_TOKENS,
    PII_DATA_DIR,
    PII_MODELS_DIR,
    PROPOSED_BASE_CHECKPOINT,
)
from ml.pii.dataset import PIIDynamicCollator, load_pii_window_dataset
from ml.pii.losses import compute_partial_label_loss
from ml.pii.metrics import (
    aggregate_window_predictions_to_document,
    evaluate_corpus_predictions,
)
from ml.pii.schema import BIO_LABELS, ID_TO_LABEL, LABEL_TO_ID, PII_ENTITY_TYPES
from ml.pii.tokenization import (
    PINNED_TOKENIZER_FILES,
    PINNED_TOKENIZER_REVISION,
    resolve_tokenizer_cache_dir,
    verify_tokenizer_cache,
)


@dataclass
class PIITrainingConfig:
    model_name_or_path: str = PROPOSED_BASE_CHECKPOINT
    revision: str = PINNED_TOKENIZER_REVISION
    train_subset: str = "representative"
    val_subset: str = "representative"
    seed: int = 42
    learning_rate: float = 2e-5
    weight_decay: float = 0.01
    warmup_ratio: float = 0.10
    max_grad_norm: float = 1.0
    train_batch_size: int = 8
    eval_batch_size: int = 16
    gradient_accumulation_steps: int = 2
    num_epochs: float = 3.0
    max_steps: int | None = None
    max_train_docs: int | None = None
    max_val_docs: int | None = None
    eval_every_n_steps: int | None = None
    early_stopping_patience: int = 2
    min_delta_f1: float = 1e-4
    device: str = "auto"
    fp16: bool = False  # Stable FP32 default; FP16 requires explicit opt-in
    max_consecutive_overflows: int = 8
    pad_to_multiple_of: int | None = 8
    cpu_threads: int = 2
    max_length: int = DEFAULT_PII_MAX_SEQ_LENGTH
    stride: int = DEFAULT_PII_STRIDE_TOKENS
    output_dir: str = str(PII_MODELS_DIR / "representative")
    data_dir: str = str(PII_DATA_DIR)
    resume_from_checkpoint: str | None = None
    save_optimizer_state: bool = True


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def _sync_device(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def set_deterministic_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_execution_device(requested_device: str = "auto") -> torch.device:
    """Resolve CPU/CUDA device strictly without silently falling back from requested CUDA to CPU."""
    req = str(requested_device).strip().lower()
    if req == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError(
                "GPU training was explicitly requested (device='cuda'), but CUDA is unavailable. "
                "Refusing to fall back silently to expensive CPU training."
            )
        return torch.device("cuda")
    if req == "cpu":
        return torch.device("cpu")
    if req == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    raise ValueError(f"Unsupported device setting {requested_device!r}; expected 'auto', 'cpu', or 'cuda'.")


def initialize_distilbert_token_classifier(
    *,
    model_name_or_path: str = PROPOSED_BASE_CHECKPOINT,
    revision: str = PINNED_TOKENIZER_REVISION,
    local_files_only: bool = False,
) -> tuple[nn.Module, dict[str, Any]]:
    """Initialize pretrained DistilBERT cased encoder + 19-label BIO head using safetensors."""
    id2label = {int(k): str(v) for k, v in ID_TO_LABEL.items()}
    label2id = {str(k): int(v) for k, v in LABEL_TO_ID.items()}

    config = AutoConfig.from_pretrained(
        model_name_or_path,
        revision=revision,
        num_labels=len(BIO_LABELS),
        id2label=id2label,
        label2id=label2id,
        trust_remote_code=False,
        local_files_only=local_files_only,
    )
    model = AutoModelForTokenClassification.from_pretrained(
        model_name_or_path,
        config=config,
        revision=revision,
        use_safetensors=True,
        trust_remote_code=False,
        local_files_only=local_files_only,
    )

    # Verify exact schema and tokenizer alignment
    actual_l2i = {str(k): int(v) for k, v in model.config.label2id.items()}
    actual_i2l = {int(k): str(v) for k, v in model.config.id2label.items()}
    if actual_l2i != label2id or actual_i2l != id2label:
        raise ValueError("Loaded model label2id/id2label mappings do not match canonical schema.")
    if int(model.config.num_labels) != len(BIO_LABELS):
        raise ValueError(f"Expected {len(BIO_LABELS)} output labels, got {model.config.num_labels}")

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    model_info = {
        "model_identifier": model_name_or_path,
        "revision": revision,
        "tokenizer_revision": PINNED_TOKENIZER_REVISION,
        "license": "apache-2.0",
        "vocab_size": int(getattr(config, "vocab_size", 0)),
        "num_labels": int(config.num_labels),
        "num_hidden_layers": int(getattr(config, "n_layers", getattr(config, "num_hidden_layers", 0))),
        "hidden_size": int(getattr(config, "dim", getattr(config, "hidden_size", 0))),
        "num_attention_heads": int(getattr(config, "n_heads", getattr(config, "num_attention_heads", 0))),
        "total_parameters": total_params,
        "trainable_parameters": trainable_params,
        "label2id": actual_l2i,
        "id2label": {str(k): v for k, v in actual_i2l.items()},
    }
    return model, model_info


def load_validation_ground_truth(
    *,
    data_dir: Path,
    document_ids: Sequence[str],
) -> dict[str, dict[str, Any]]:
    """Load ONLY validation ground-truth spans (never test splits or raw text)."""
    doc_set = set(str(d) for d in document_ids)
    bundle_gt = data_dir / "interim/validation_ground_truth.parquet"
    source_path = bundle_gt if bundle_gt.exists() else (data_dir / "interim/validated_records.parquet")
    val_df = pd.read_parquet(
        source_path,
        columns=[
            "document_id",
            "split",
            "source_key",
            "is_negative",
            "canonical_spans_json",
            "unsupported_spans_json",
            "missing_categories_json",
        ],
    )
    val_df = val_df[val_df["split"] == "validation"]
    val_df = val_df[val_df["document_id"].astype(str).isin(doc_set)]

    gt_map: dict[str, dict[str, Any]] = {}
    for row in val_df.to_dict("records"):
        did = str(row["document_id"])
        gt_map[did] = {
            "document_id": did,
            "source_key": str(row["source_key"]),
            "is_negative": bool(row["is_negative"]),
            "canonical_spans": json.loads(row["canonical_spans_json"]),
            "unsupported_spans": json.loads(row["unsupported_spans_json"]),
            "missing_categories": json.loads(row["missing_categories_json"]),
        }

    missing_gt = doc_set - set(gt_map.keys())
    if missing_gt:
        raise ValueError(f"Missing ground-truth metadata for {len(missing_gt)} validation document(s).")
    return gt_map


@torch.no_grad()
def evaluate_model_on_validation(
    *,
    model: nn.Module,
    val_loader: DataLoader,
    val_gt_map: Mapping[str, Mapping[str, Any]],
    device: torch.device,
    use_fp16: bool = False,
) -> dict[str, Any]:
    """Run validation forward passes, partial-label loss, and document-level entity scoring."""
    model.eval()
    total_loss_sum = 0.0
    total_sup_tokens = 0
    per_doc_windows: dict[str, list[dict[str, Any]]] = defaultdict(list)
    gt_bio_counts: Counter[str] = Counter()

    _sync_device(device)
    t0 = time.perf_counter()
    for batch in val_loader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        allowed_masks = batch["allowed_label_masks"].to(device)
        sup_mask = batch["supervision_mask"].to(device)

        with torch.amp.autocast("cuda", enabled=(use_fp16 and device.type == "cuda")):
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            logits = outputs.logits

        if not bool(torch.isfinite(logits).all()):
            raise FloatingPointError("Non-finite logits produced during validation evaluation.")

        loss_sum, sup_cnt = compute_partial_label_loss(
            logits,
            allowed_masks,
            sup_mask,
            reduction="sum",
        )
        total_loss_sum += float(loss_sum.item())
        total_sup_tokens += sup_cnt

        for b_row, s_row in zip(batch["bio_labels"].tolist(), batch["supervision_mask"].tolist()):
            for b_id, s_flag in zip(b_row, s_row):
                if s_flag == 1 and b_id != IGNORE_LABEL_ID:
                    gt_bio_counts[ID_TO_LABEL[b_id]] += 1

        pred_ids_batch = logits.argmax(dim=-1).cpu().tolist()
        for meta, pred_ids in zip(batch["metadata"], pred_ids_batch):
            seq_len = int(meta["sequence_length"])
            did = str(meta["document_id"])
            per_doc_windows[did].append(
                {
                    "window_index": meta["window_index"],
                    "num_windows": meta["num_windows"],
                    "content_start_token": meta["content_start_token"],
                    "content_end_token": meta["content_end_token"],
                    "doc_token_indices": meta["doc_token_indices"][:seq_len],
                    "token_char_starts": meta["token_char_starts"][:seq_len],
                    "token_char_ends": meta["token_char_ends"][:seq_len],
                    "pred_label_ids": pred_ids[:seq_len],
                }
            )

    _sync_device(device)
    eval_seconds = time.perf_counter() - t0
    val_loss = total_loss_sum / total_sup_tokens if total_sup_tokens > 0 else 0.0

    missing_pred_docs = set(val_gt_map.keys()) - set(per_doc_windows.keys())
    if missing_pred_docs:
        raise ValueError(
            f"Validation evaluation missing predictions for {len(missing_pred_docs)} ground-truth document(s)."
        )

    doc_records: list[dict[str, Any]] = []
    agg_tag_counts: Counter[str] = Counter()
    agg_bio = {"total_tokens": 0, "total_non_o_tokens": 0, "raw_invalid_bio_transitions": 0}
    for did, win_preds in per_doc_windows.items():
        gt = val_gt_map[did]
        pred_spans, bio_st = aggregate_window_predictions_to_document(win_preds)
        agg_bio["total_tokens"] += bio_st["total_tokens"]
        agg_bio["total_non_o_tokens"] += bio_st["total_non_o_tokens"]
        agg_bio["raw_invalid_bio_transitions"] += bio_st["raw_invalid_bio_transitions"]
        agg_tag_counts.update(bio_st.get("tag_counts", {}))
        doc_records.append(
            {
                "document_id": did,
                "source_key": gt["source_key"],
                "is_negative": gt["is_negative"],
                "num_windows": int(win_preds[0]["num_windows"]),
                "canonical_spans": gt["canonical_spans"],
                "unsupported_spans": gt["unsupported_spans"],
                "missing_categories": gt["missing_categories"],
                "predicted_spans": pred_spans,
            }
        )

    agg_bio["tag_counts"] = dict(agg_tag_counts)
    metrics = evaluate_corpus_predictions(doc_records, bio_diagnostics=agg_bio)
    metrics["bio_decoding"]["ground_truth_bio_distribution"] = dict(gt_bio_counts)
    metrics["validation_loss"] = round(val_loss, 6)
    metrics["supervised_tokens"] = total_sup_tokens
    metrics["eval_seconds"] = round(eval_seconds, 3)
    metrics["avg_latency_ms_per_doc"] = round(
        (eval_seconds * 1000.0) / max(1, len(doc_records)), 3
    )
    return metrics


def run_microbatch_accumulation_step(
    *,
    model: nn.Module,
    accum_batches: Sequence[Mapping[str, Any]],
    device: torch.device,
    use_fp16: bool = False,
    scaler: Any | None = None,
) -> tuple[float, int, float, float]:
    """Run forward+backward across accumulation microbatches normalized by total supervised tokens.

    If total_sup_tokens == 0 across all microbatches, skips backward safely (zero weight decay trigger).
    Returns (step_mean_loss, total_supervised_tokens, forward_sec, backward_sec).
    """
    total_sup_tokens = sum(int(b["supervision_mask"].sum().item()) for b in accum_batches)
    if total_sup_tokens == 0:
        return 0.0, 0, 0.0, 0.0

    denom = float(total_sup_tokens)
    step_loss_sum = 0.0
    fwd_sec = 0.0
    bwd_sec = 0.0

    for mb in accum_batches:
        input_ids = mb["input_ids"].to(device)
        attention_mask = mb["attention_mask"].to(device)
        allowed_masks = mb["allowed_label_masks"].to(device)
        sup_mask = mb["supervision_mask"].to(device)

        _sync_device(device)
        t_f0 = time.perf_counter()
        with torch.amp.autocast("cuda", enabled=(use_fp16 and device.type == "cuda")):
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            logits = outputs.logits
        loss_sum, mb_sup = compute_partial_label_loss(
            logits,
            allowed_masks,
            sup_mask,
            reduction="sum",
        )
        _sync_device(device)
        fwd_sec += time.perf_counter() - t_f0

        if mb_sup == 0:
            continue

        loss_scalar = float(loss_sum.item())
        if not math.isfinite(loss_scalar):
            raise FloatingPointError(f"Non-finite training loss encounter: {loss_scalar}")
        step_loss_sum += loss_scalar
        scaled_loss = loss_sum / denom

        t_b0 = time.perf_counter()
        if scaler is not None and scaler.is_enabled():
            scaler.scale(scaled_loss).backward()
        else:
            scaled_loss.backward()
        _sync_device(device)
        bwd_sec += time.perf_counter() - t_b0

    mean_loss = step_loss_sum / denom
    return mean_loss, total_sup_tokens, fwd_sec, bwd_sec


def _execute_accumulated_optimizer_step(
    *,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    scaler: Any,
    accum_batches: Sequence[Mapping[str, Any]],
    device: torch.device,
    use_fp16: bool,
    max_grad_norm: float,
    consecutive_overflows: int,
    max_consecutive_overflows: int,
) -> dict[str, Any]:
    """Unified optimizer step across normal & tail accumulation windows with AMP overflow recovery."""
    optimizer.zero_grad(set_to_none=True)
    _sync_device(device)
    t_s0 = time.perf_counter()

    step_loss, sup_toks, f_s, b_s = run_microbatch_accumulation_step(
        model=model,
        accum_batches=accum_batches,
        device=device,
        use_fp16=use_fp16,
        scaler=scaler,
    )
    if sup_toks == 0:
        optimizer.zero_grad(set_to_none=True)
        return {
            "step_succeeded": False,
            "skip_reason": "zero_supervision",
            "step_loss": 0.0,
            "sup_tokens": 0,
            "grad_norm": 0.0,
            "fwd_sec": f_s,
            "bwd_sec": b_s,
            "opt_sec": 0.0,
            "step_sec": round(time.perf_counter() - t_s0, 6),
            "consecutive_overflows": consecutive_overflows,
            "windows_count": sum(int(mb["input_ids"].shape[0]) for mb in accum_batches),
        }

    t_o0 = time.perf_counter()
    if scaler.is_enabled():
        scaler.unscale_(optimizer)
        grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm))
        prev_scale = float(scaler.get_scale())
        scaler.step(optimizer)
        scaler.update()
        _sync_device(device)
        new_scale = float(scaler.get_scale())
        o_s = time.perf_counter() - t_o0

        # GradScaler skips optimizer.step() and shrinks scale on any Inf/NaN gradient cleanly.
        overflow_skipped = (not math.isfinite(grad_norm)) or (new_scale < prev_scale)
        if overflow_skipped:
            optimizer.zero_grad(set_to_none=True)
            new_consec = consecutive_overflows + 1
            if new_consec >= max_consecutive_overflows:
                raise FloatingPointError(
                    f"Persistent FP16 gradient overflow across {new_consec} consecutive optimizer steps "
                    f"(scale dropped to {new_scale}). Aborting unstable training."
                )
            return {
                "step_succeeded": False,
                "skip_reason": "amp_overflow_recovered",
                "step_loss": step_loss,
                "sup_tokens": sup_toks,
                "grad_norm": None if not math.isfinite(grad_norm) else grad_norm,
                "prev_scale": prev_scale,
                "new_scale": new_scale,
                "fwd_sec": f_s,
                "bwd_sec": b_s,
                "opt_sec": o_s,
                "step_sec": round(time.perf_counter() - t_s0, 6),
                "consecutive_overflows": new_consec,
                "windows_count": sum(int(mb["input_ids"].shape[0]) for mb in accum_batches),
            }

        scheduler.step()
        return {
            "step_succeeded": True,
            "skip_reason": None,
            "step_loss": step_loss,
            "sup_tokens": sup_toks,
            "grad_norm": grad_norm,
            "fwd_sec": f_s,
            "bwd_sec": b_s,
            "opt_sec": o_s,
            "step_sec": round(time.perf_counter() - t_s0, 6),
            "consecutive_overflows": 0,
            "windows_count": sum(int(mb["input_ids"].shape[0]) for mb in accum_batches),
        }

    # Strict FP32 path: non-finite gradients must fail loudly
    grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm))
    if not math.isfinite(grad_norm):
        raise FloatingPointError(f"Non-finite gradient norm detected in FP32 training: {grad_norm}")
    optimizer.step()
    scheduler.step()
    _sync_device(device)
    o_s = time.perf_counter() - t_o0
    return {
        "step_succeeded": True,
        "skip_reason": None,
        "step_loss": step_loss,
        "sup_tokens": sup_toks,
        "grad_norm": grad_norm,
        "fwd_sec": f_s,
        "bwd_sec": b_s,
        "opt_sec": o_s,
        "step_sec": round(time.perf_counter() - t_s0, 6),
        "consecutive_overflows": 0,
        "windows_count": sum(int(mb["input_ids"].shape[0]) for mb in accum_batches),
    }


def save_pii_model_bundle(
    *,
    model: nn.Module,
    bundle_dir: Path,
    tokenizer_cache_dir: Path | None,
    config: PIITrainingConfig,
    model_info: Mapping[str, Any],
    metrics: Mapping[str, Any],
    history: Sequence[Mapping[str, Any]],
    dataset_fingerprints: Mapping[str, Any],
    selection_reason: str,
) -> dict[str, str]:
    """Save clean HuggingFace inference bundle (safetensors + tokenizer + metadata, zero optimizer)."""
    bundle_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(bundle_dir), safe_serialization=True)

    if tokenizer_cache_dir is not None and tokenizer_cache_dir.exists():
        for fname in PINNED_TOKENIZER_FILES:
            src = tokenizer_cache_dir / fname
            if src.exists():
                shutil.copy2(src, bundle_dir / fname)

    (bundle_dir / "label_mappings.json").write_text(
        json.dumps(
            {
                "entity_types": list(PII_ENTITY_TYPES),
                "bio_labels": list(BIO_LABELS),
                "label_to_id": dict(LABEL_TO_ID),
                "id_to_label": {str(k): v for k, v in ID_TO_LABEL.items()},
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    (bundle_dir / "training_config.json").write_text(
        json.dumps(asdict(config), indent=2), encoding="utf-8"
    )
    (bundle_dir / "model_metadata.json").write_text(
        json.dumps(
            {
                "model_info": dict(model_info),
                "selection_criterion": "strict_entity_level_micro_f1_under_coverage_policy",
                "selection_reason": selection_reason,
                "dataset_fingerprints": dict(dataset_fingerprints),
                "attribution": (
                    "Base checkpoint distilbert/distilbert-base-cased (Apache-2.0); "
                    "fine-tuned on synthetic PII corpora (nvidia/Nemotron-PII CC-BY-4.0, "
                    "gretelai/synthetic_pii_finance_multilingual Apache-2.0)."
                ),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    (bundle_dir / "validation_metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )
    (bundle_dir / "training_history.json").write_text(
        json.dumps(list(history), indent=2), encoding="utf-8"
    )

    checksums: dict[str, str] = {}
    for p in sorted(bundle_dir.iterdir()):
        if p.is_file() and p.name != "checksums.json":
            checksums[p.name] = _sha256_file(p)
    (bundle_dir / "checksums.json").write_text(json.dumps(checksums, indent=2), encoding="utf-8")
    return checksums


def _save_resume_checkpoint(
    *,
    resume_dir: Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    scaler: Any,
    config: PIITrainingConfig,
    dataset_fingerprints: Mapping[str, Any],
    state_payload: Mapping[str, Any],
) -> None:
    """Persist full resumable training state cleanly outside best_model inference bundle."""
    resume_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(resume_dir), safe_serialization=True)
    full_state = dict(state_payload)
    full_state["optimizer"] = optimizer.state_dict()
    full_state["scheduler"] = scheduler.state_dict()
    full_state["scaler"] = scaler.state_dict()
    full_state["rng_python"] = random.getstate()
    full_state["rng_numpy"] = np.random.get_state()
    full_state["rng_torch_cpu"] = torch.get_rng_state()
    if torch.cuda.is_available():
        full_state["rng_torch_cuda"] = torch.cuda.get_rng_state_all()
    full_state["compat"] = {
        "model_name_or_path": config.model_name_or_path,
        "revision": config.revision,
        "tokenizer_revision": PINNED_TOKENIZER_REVISION,
        "fp16": bool(config.fp16),
        "train_subset": config.train_subset,
        "val_subset": config.val_subset,
        "train_parquet_sha256": dataset_fingerprints.get("train_parquet_sha256"),
        "validation_parquet_sha256": dataset_fingerprints.get("validation_parquet_sha256"),
    }
    torch.save(full_state, resume_dir / "trainer_state.pt")


def estimate_gpu_runtime_range(
    *,
    train_windows_per_sec: float,
    val_eval_seconds: float,
    checkpoint_write_seconds: float,
    smoke_train_windows: int,
    smoke_val_windows: int,
    target_train_windows: int,
    target_val_windows: int,
    num_epochs: float,
    evals_per_epoch: int = 1,
) -> dict[str, Any]:
    """Compute realistic runtime range isolating train compute, validation passes, and checkpoint I/O."""
    train_rate = max(1e-3, train_windows_per_sec)
    train_sec_est = (target_train_windows * num_epochs) / train_rate
    val_sec_per_window = val_eval_seconds / max(1, smoke_val_windows)
    total_evals = max(1, math.ceil(num_epochs * evals_per_epoch))
    val_sec_est = target_val_windows * val_sec_per_window * total_evals
    ckpt_sec_est = checkpoint_write_seconds * total_evals
    nominal_min = (train_sec_est + val_sec_est + ckpt_sec_est) / 60.0
    return {
        "train_compute_minutes": round(train_sec_est / 60.0, 2),
        "validation_minutes": round(val_sec_est / 60.0, 2),
        "checkpoint_io_minutes": round(ckpt_sec_est / 60.0, 2),
        "estimated_min_minutes": round(nominal_min * 0.85, 1),
        "estimated_max_minutes": round(nominal_min * 1.25, 1),
    }


def run_positive_entity_overfit_diagnostic(
    *,
    data_dir: Path | None = None,
    model_name_or_path: str = PROPOSED_BASE_CHECKPOINT,
    revision: str = PINNED_TOKENIZER_REVISION,
    device_str: str = "auto",
    fp16: bool = False,
    max_positive_docs: int = 16,
    epochs: int = 6,
    learning_rate: float = 5e-5,
    seed: int = 42,
    local_files_only: bool = False,
    model: nn.Module | None = None,
) -> dict[str, Any]:
    """Controlled positive-entity training overfit check (training split only; never val/test or promoted)."""
    set_deterministic_seed(seed)
    device = resolve_execution_device(device_str)
    if device.type == "cpu":
        torch.set_num_threads(2)

    root = (data_dir or PII_DATA_DIR).resolve()
    smoke_ds = load_pii_window_dataset(split="train", subset="smoke", data_dir=root)
    val_records = pd.read_parquet(
        root / "interim/validated_records.parquet",
        columns=[
            "document_id",
            "split",
            "source_key",
            "is_negative",
            "canonical_spans_json",
            "unsupported_spans_json",
            "missing_categories_json",
        ],
    )
    smoke_id_set = set(smoke_ds.document_ids)
    train_pos_rows = val_records[
        (val_records["split"] == "train")
        & (val_records["document_id"].astype(str).isin(smoke_id_set))
        & (~val_records["is_negative"])
    ].to_dict("records")

    selected_ids: list[str] = []
    doc_gt: dict[str, dict[str, Any]] = {}
    for row in train_pos_rows:
        cans = json.loads(row["canonical_spans_json"])
        if len(cans) >= 2:
            did = str(row["document_id"])
            selected_ids.append(did)
            doc_gt[did] = {
                "document_id": did,
                "source_key": str(row["source_key"]),
                "is_negative": False,
                "canonical_spans": cans,
                "unsupported_spans": json.loads(row["unsupported_spans_json"]),
                "missing_categories": json.loads(row["missing_categories_json"]),
            }
            if len(selected_ids) >= max_positive_docs:
                break

    if not selected_ids:
        raise ValueError("No positive training documents found in smoke slice for overfit diagnostic.")

    diag_ds = load_pii_window_dataset(
        split="train",
        subset="smoke",
        data_dir=root,
        document_ids=selected_ids,
    )
    collator = PIIDynamicCollator(
        pad_token_id=0,
        max_length=DEFAULT_PII_MAX_SEQ_LENGTH,
        pad_to_multiple_of=8 if device.type == "cuda" else None,
    )
    train_loader = DataLoader(diag_ds, batch_size=4, shuffle=True, collate_fn=collator)
    eval_loader = DataLoader(diag_ds, batch_size=4, shuffle=False, collate_fn=collator)

    if model is None:
        model, _ = initialize_distilbert_token_classifier(
            model_name_or_path=model_name_or_path,
            revision=revision,
            local_files_only=local_files_only,
        )
    model.to(device)
    use_fp16 = bool(fp16 and device.type == "cuda")
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=0.01)
    scaler = torch.amp.GradScaler("cuda", enabled=use_fp16)

    def _eval_subset() -> dict[str, Any]:
        return evaluate_model_on_validation(
            model=model,
            val_loader=eval_loader,
            val_gt_map=doc_gt,
            device=device,
            use_fp16=use_fp16,
        )

    t0 = time.perf_counter()
    initial_metrics = _eval_subset()
    diag_history: list[dict[str, Any]] = []
    consec_ov = 0
    steps = 0
    skipped = 0

    for ep in range(1, epochs + 1):
        model.train()
        ep_losses: list[float] = []
        for batch in train_loader:
            res = _execute_accumulated_optimizer_step(
                model=model,
                optimizer=optimizer,
                scheduler=_NoOpScheduler(),
                scaler=scaler,
                accum_batches=[batch],
                device=device,
                use_fp16=use_fp16,
                max_grad_norm=1.0,
                consecutive_overflows=consec_ov,
                max_consecutive_overflows=8,
            )
            consec_ov = res["consecutive_overflows"]
            if res["step_succeeded"]:
                steps += 1
                ep_losses.append(res["step_loss"])
            else:
                skipped += 1
        cur = _eval_subset()
        diag_history.append(
            {
                "epoch": ep,
                "steps": steps,
                "train_loss": round(sum(ep_losses) / max(1, len(ep_losses)), 6),
                "eval_loss": cur["validation_loss"],
                "micro_f1": cur["overall"]["micro_f1"],
                "predicted_o_pct": cur["bio_decoding"]["predicted_o_pct"],
                "predicted_entity_count": cur["overall"]["predicted_entity_count"],
                "ground_truth_entity_count": cur["overall"]["ground_truth_entity_count"],
                "tp": cur["overall"]["tp"],
                "fp": cur["overall"]["fp"],
                "fn": cur["overall"]["fn"],
            }
        )

    return {
        "diagnostic_docs": len(selected_ids),
        "diagnostic_windows": len(diag_ds),
        "device": str(device),
        "use_fp16": use_fp16,
        "successful_steps": steps,
        "skipped_steps": skipped,
        "initial_loss": initial_metrics["validation_loss"],
        "initial_micro_f1": initial_metrics["overall"]["micro_f1"],
        "final_loss": diag_history[-1]["eval_loss"],
        "final_micro_f1": diag_history[-1]["micro_f1"],
        "final_predicted_o_pct": diag_history[-1]["predicted_o_pct"],
        "final_tp": diag_history[-1]["tp"],
        "final_fp": diag_history[-1]["fp"],
        "final_fn": diag_history[-1]["fn"],
        "runtime_seconds": round(time.perf_counter() - t0, 3),
        "history": diag_history,
        "learning_verified": bool(diag_history[-1]["micro_f1"] >= 0.50),
    }


class _NoOpScheduler:
    def step(self) -> None:
        return


def train_distilbert_pii(
    config: PIITrainingConfig,
    *,
    model: nn.Module | None = None,
    model_info: Mapping[str, Any] | None = None,
    local_files_only: bool = False,
) -> dict[str, Any]:
    """Execute Phase 2.4 DistilBERT fine-tuning with safe precision, complete resumption, and telemetry."""
    t_total_start = time.perf_counter()
    set_deterministic_seed(config.seed)
    device = resolve_execution_device(config.device)
    if device.type == "cpu":
        torch.set_num_threads(max(1, min(config.cpu_threads, os.cpu_count() or 2)))

    use_fp16 = bool(config.fp16) and (device.type == "cuda")
    data_dir = Path(config.data_dir).resolve()
    out_dir = Path(config.output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    tok_cache_dir = resolve_tokenizer_cache_dir(data_dir)
    if (tok_cache_dir / "tokenizer.json").exists():
        verify_tokenizer_cache(tok_cache_dir)

    fp_path = data_dir / "reports/preprocessing_fingerprints.json"
    dataset_fingerprints = (
        json.loads(fp_path.read_text(encoding="utf-8")) if fp_path.exists() else {}
    )

    # 1. Model initialization (or strict resumed weight reload)
    t_load0 = time.perf_counter()
    resume_state: dict[str, Any] | None = None
    if config.resume_from_checkpoint:
        ckpt_dir = Path(config.resume_from_checkpoint).resolve()
        weights_file = ckpt_dir / "model.safetensors"
        state_file = ckpt_dir / "trainer_state.pt"
        if not weights_file.exists() or not state_file.exists():
            raise FileNotFoundError(
                f"Cannot resume from {ckpt_dir}: requires both model.safetensors and trainer_state.pt "
                "(refusing to load optimizer state onto fresh pretrained weights)."
            )
        resume_state = torch.load(state_file, map_location="cpu", weights_only=False)
        compat = resume_state.get("compat", {})
        if compat.get("revision") != config.revision:
            raise ValueError(
                f"Resume revision mismatch: checkpoint {compat.get('revision')} != {config.revision}"
            )
        if bool(compat.get("fp16")) != bool(config.fp16):
            raise ValueError(
                f"Resume precision mismatch: checkpoint fp16={compat.get('fp16')} != {config.fp16}"
            )
        if compat.get("train_subset") != config.train_subset:
            raise ValueError(
                f"Resume subset mismatch: checkpoint {compat.get('train_subset')} != {config.train_subset}"
            )
        if dataset_fingerprints and compat.get("train_parquet_sha256") != dataset_fingerprints.get("train_parquet_sha256"):
            raise ValueError("Resume train.parquet SHA-256 fingerprint mismatch.")

        model, loaded_info = initialize_distilbert_token_classifier(
            model_name_or_path=str(ckpt_dir),
            revision=config.revision,
            local_files_only=True,
        )
    elif model is None:
        model, loaded_info = initialize_distilbert_token_classifier(
            model_name_or_path=config.model_name_or_path,
            revision=config.revision,
            local_files_only=local_files_only,
        )
    else:
        total_p = sum(p.numel() for p in model.parameters())
        train_p = sum(p.numel() for p in model.parameters() if p.requires_grad)
        loaded_info = dict(
            model_info
            or {
                "model_identifier": config.model_name_or_path,
                "revision": config.revision,
                "total_parameters": total_p,
                "trainable_parameters": train_p,
            }
        )
    model.to(device)
    _sync_device(device)
    model_load_seconds = round(time.perf_counter() - t_load0, 3)

    # 2. Datasets and dynamic collation (with strict max_length enforcement)
    train_ds = load_pii_window_dataset(
        split="train",
        subset=config.train_subset,
        data_dir=data_dir,
        max_docs=config.max_train_docs,
        max_length=config.max_length,
        vocab_size=loaded_info.get("vocab_size", 28996),
    )
    val_ds = load_pii_window_dataset(
        split="validation",
        subset=config.val_subset,
        data_dir=data_dir,
        max_docs=config.max_val_docs,
        max_length=config.max_length,
        vocab_size=loaded_info.get("vocab_size", 28996),
    )
    val_gt_map = load_validation_ground_truth(data_dir=data_dir, document_ids=val_ds.document_ids)

    pad_mult = config.pad_to_multiple_of if device.type == "cuda" else None
    collator = PIIDynamicCollator(
        pad_token_id=0,
        max_length=config.max_length,
        pad_to_multiple_of=pad_mult,
        include_metadata=True,
    )
    generator = torch.Generator().manual_seed(config.seed)
    train_loader = DataLoader(
        train_ds,
        batch_size=config.train_batch_size,
        shuffle=True,
        collate_fn=collator,
        generator=generator,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=config.eval_batch_size,
        shuffle=False,
        collate_fn=collator,
    )

    grad_accum = max(1, int(config.gradient_accumulation_steps))
    batches_per_epoch = max(1, len(train_loader))
    steps_per_epoch = max(1, math.ceil(batches_per_epoch / grad_accum))
    total_opt_steps = (
        int(config.max_steps)
        if config.max_steps is not None
        else max(1, math.ceil(config.num_epochs * steps_per_epoch))
    )
    warmup_steps = int(total_opt_steps * config.warmup_ratio)

    no_decay = ("bias", "LayerNorm.weight")
    grouped_params = [
        {
            "params": [p for n, p in model.named_parameters() if p.requires_grad and not any(nd in n for nd in no_decay)],
            "weight_decay": config.weight_decay,
        },
        {
            "params": [p for n, p in model.named_parameters() if p.requires_grad and any(nd in n for nd in no_decay)],
            "weight_decay": 0.0,
        },
    ]
    optimizer = torch.optim.AdamW(grouped_params, lr=config.learning_rate)
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_opt_steps
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_fp16)

    global_step = 0
    start_epoch = 1
    skip_batches_in_start_epoch = 0
    best_micro_f1 = -1.0
    best_val_loss = float("inf")
    no_improve_evals = 0
    history: list[dict[str, Any]] = []
    skipped_overflow_updates = 0
    skipped_zero_sup_updates = 0
    consecutive_overflows = 0

    if resume_state is not None:
        optimizer.load_state_dict(resume_state["optimizer"])
        scheduler.load_state_dict(resume_state["scheduler"])
        scaler.load_state_dict(resume_state["scaler"])
        global_step = int(resume_state["global_step"])
        start_epoch = int(resume_state["epoch"])
        skip_batches_in_start_epoch = int(resume_state.get("batch_in_epoch", 0))
        if skip_batches_in_start_epoch >= len(train_loader):
            start_epoch += 1
            skip_batches_in_start_epoch = 0
        best_micro_f1 = float(resume_state["best_micro_f1"])
        best_val_loss = float(resume_state["best_val_loss"])
        no_improve_evals = int(resume_state["no_improve_evals"])
        history = list(resume_state.get("history", []))
        skipped_overflow_updates = int(resume_state.get("skipped_overflow_updates", 0))
        if "rng_python" in resume_state:
            random.setstate(resume_state["rng_python"])
        if "rng_numpy" in resume_state:
            np.random.set_state(resume_state["rng_numpy"])
        if "rng_torch_cpu" in resume_state:
            torch.set_rng_state(resume_state["rng_torch_cpu"])
        if device.type == "cuda" and "rng_torch_cuda" in resume_state:
            torch.cuda.set_rng_state_all(resume_state["rng_torch_cuda"])

    first_trainable = next((p.detach().clone() for p in model.parameters() if p.requires_grad), None)

    fwd_total_sec = 0.0
    bwd_total_sec = 0.0
    opt_total_sec = 0.0
    val_total_sec = 0.0
    ckpt_write_total_sec = 0.0
    step_times: list[float] = []
    grad_norms: list[float] = []
    tokens_processed = 0
    windows_processed = 0
    best_metrics: dict[str, Any] | None = None
    best_bundle_dir = out_dir / "best_model"
    resume_dir = out_dir / "resume_checkpoint"
    early_stopped = False

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    # Initial step-0 baseline validation loss & metrics cleanly logged before optimization
    initial_metrics = evaluate_model_on_validation(
        model=model, val_loader=val_loader, val_gt_map=val_gt_map, device=device, use_fp16=use_fp16
    )
    val_total_sec += float(initial_metrics["eval_seconds"])

    max_epochs = int(math.ceil(config.num_epochs))
    for epoch in range(start_epoch, max_epochs + 1):
        if global_step >= total_opt_steps or early_stopped:
            break
        model.train()
        epoch_loss_weighted = 0.0
        epoch_sup_tokens = 0
        accum_buf: list[dict[str, Any]] = []

        for b_idx, batch in enumerate(train_loader, 1):
            if epoch == start_epoch and b_idx <= skip_batches_in_start_epoch:
                continue
            if global_step >= total_opt_steps or early_stopped:
                break
            accum_buf.append(batch)
            if len(accum_buf) < grad_accum:
                continue

            res = _execute_accumulated_optimizer_step(
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                scaler=scaler,
                accum_batches=accum_buf,
                device=device,
                use_fp16=use_fp16,
                max_grad_norm=config.max_grad_norm,
                consecutive_overflows=consecutive_overflows,
                max_consecutive_overflows=config.max_consecutive_overflows,
            )
            consecutive_overflows = res["consecutive_overflows"]
            fwd_total_sec += res["fwd_sec"]
            bwd_total_sec += res["bwd_sec"]
            opt_total_sec += res["opt_sec"]
            accum_buf.clear()

            if not res["step_succeeded"]:
                if res["skip_reason"] == "amp_overflow_recovered":
                    skipped_overflow_updates += 1
                elif res["skip_reason"] == "zero_supervision":
                    skipped_zero_sup_updates += 1
                continue

            global_step += 1
            step_times.append(res["step_sec"])
            grad_norms.append(res["grad_norm"])
            windows_processed += res["windows_count"]
            tokens_processed += res["sup_tokens"]
            epoch_loss_weighted += res["step_loss"] * res["sup_tokens"]
            epoch_sup_tokens += res["sup_tokens"]

            if config.eval_every_n_steps and global_step % config.eval_every_n_steps == 0 and global_step < total_opt_steps:
                ev_metrics = evaluate_model_on_validation(
                    model=model, val_loader=val_loader, val_gt_map=val_gt_map, device=device, use_fp16=use_fp16
                )
                val_total_sec += float(ev_metrics["eval_seconds"])
                cur_f1 = float(ev_metrics["overall"]["micro_f1"])
                cur_vloss = float(ev_metrics["validation_loss"])
                history.append(
                    {
                        "epoch": epoch,
                        "step": global_step,
                        "train_loss": round(res["step_loss"], 6),
                        "validation_loss": cur_vloss,
                        "micro_f1": cur_f1,
                        "macro_f1": float(ev_metrics["overall"]["macro_f1"]),
                        "precision": float(ev_metrics["overall"]["precision"]),
                        "recall": float(ev_metrics["overall"]["recall"]),
                        "predicted_o_pct": ev_metrics["bio_decoding"]["predicted_o_pct"],
                        "lr": float(scheduler.get_last_lr()[0]),
                    }
                )
                improved = (best_metrics is None) or (cur_f1 > best_micro_f1 + config.min_delta_f1) or (
                    abs(cur_f1 - best_micro_f1) <= config.min_delta_f1 and cur_vloss < best_val_loss
                )
                if improved:
                    best_micro_f1 = cur_f1
                    best_val_loss = cur_vloss
                    best_metrics = ev_metrics
                    no_improve_evals = 0
                    t_c0 = time.perf_counter()
                    save_pii_model_bundle(
                        model=model,
                        bundle_dir=best_bundle_dir,
                        tokenizer_cache_dir=tok_cache_dir if (tok_cache_dir / "tokenizer.json").exists() else None,
                        config=config,
                        model_info=loaded_info,
                        metrics=ev_metrics,
                        history=history,
                        dataset_fingerprints=dataset_fingerprints,
                        selection_reason=f"Selected at step={global_step}, micro_f1={cur_f1:.6f}, val_loss={cur_vloss:.6f}",
                    )
                    ckpt_write_total_sec += time.perf_counter() - t_c0
                else:
                    no_improve_evals += 1
                    if no_improve_evals >= config.early_stopping_patience:
                        early_stopped = True
                model.train()

        # Trailing incomplete accumulation window uses identical _execute_accumulated_optimizer_step logic!
        if accum_buf and global_step < total_opt_steps and not early_stopped:
            res = _execute_accumulated_optimizer_step(
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                scaler=scaler,
                accum_batches=accum_buf,
                device=device,
                use_fp16=use_fp16,
                max_grad_norm=config.max_grad_norm,
                consecutive_overflows=consecutive_overflows,
                max_consecutive_overflows=config.max_consecutive_overflows,
            )
            consecutive_overflows = res["consecutive_overflows"]
            fwd_total_sec += res["fwd_sec"]
            bwd_total_sec += res["bwd_sec"]
            opt_total_sec += res["opt_sec"]
            accum_buf.clear()
            if res["step_succeeded"]:
                global_step += 1
                step_times.append(res["step_sec"])
                grad_norms.append(res["grad_norm"])
                windows_processed += res["windows_count"]
                tokens_processed += res["sup_tokens"]
                epoch_loss_weighted += res["step_loss"] * res["sup_tokens"]
                epoch_sup_tokens += res["sup_tokens"]
            elif res["skip_reason"] == "amp_overflow_recovered":
                skipped_overflow_updates += 1
            elif res["skip_reason"] == "zero_supervision":
                skipped_zero_sup_updates += 1

        # Epoch-end validation evaluation
        ev_metrics = evaluate_model_on_validation(
            model=model, val_loader=val_loader, val_gt_map=val_gt_map, device=device, use_fp16=use_fp16
        )
        val_total_sec += float(ev_metrics["eval_seconds"])
        ep_train_loss = (epoch_loss_weighted / epoch_sup_tokens) if epoch_sup_tokens > 0 else 0.0
        cur_f1 = float(ev_metrics["overall"]["micro_f1"])
        cur_vloss = float(ev_metrics["validation_loss"])
        history.append(
            {
                "epoch": epoch,
                "step": global_step,
                "train_loss": round(ep_train_loss, 6),
                "validation_loss": cur_vloss,
                "micro_f1": cur_f1,
                "macro_f1": float(ev_metrics["overall"]["macro_f1"]),
                "precision": float(ev_metrics["overall"]["precision"]),
                "recall": float(ev_metrics["overall"]["recall"]),
                "predicted_o_pct": ev_metrics["bio_decoding"]["predicted_o_pct"],
                "lr": float(scheduler.get_last_lr()[0]),
            }
        )
        improved = (best_metrics is None) or (cur_f1 > best_micro_f1 + config.min_delta_f1) or (
            abs(cur_f1 - best_micro_f1) <= config.min_delta_f1 and cur_vloss < best_val_loss
        )
        if improved:
            best_micro_f1 = cur_f1
            best_val_loss = cur_vloss
            best_metrics = ev_metrics
            no_improve_evals = 0
            t_c0 = time.perf_counter()
            save_pii_model_bundle(
                model=model,
                bundle_dir=best_bundle_dir,
                tokenizer_cache_dir=tok_cache_dir if (tok_cache_dir / "tokenizer.json").exists() else None,
                config=config,
                model_info=loaded_info,
                metrics=ev_metrics,
                history=history,
                dataset_fingerprints=dataset_fingerprints,
                selection_reason=f"Selected at epoch={epoch}, step={global_step}, micro_f1={cur_f1:.6f}, val_loss={cur_vloss:.6f}",
            )
            ckpt_write_total_sec += time.perf_counter() - t_c0
        else:
            no_improve_evals += 1
            if no_improve_evals >= config.early_stopping_patience:
                early_stopped = True

        if config.save_optimizer_state:
            t_c0 = time.perf_counter()
            _save_resume_checkpoint(
                resume_dir=resume_dir,
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                scaler=scaler,
                config=config,
                dataset_fingerprints=dataset_fingerprints,
                state_payload={
                    "global_step": global_step,
                    "epoch": epoch,
                    "batch_in_epoch": len(train_loader),
                    "best_micro_f1": best_micro_f1,
                    "best_val_loss": best_val_loss,
                    "no_improve_evals": no_improve_evals,
                    "history": history,
                    "skipped_overflow_updates": skipped_overflow_updates,
                },
            )
            ckpt_write_total_sec += time.perf_counter() - t_c0

    params_changed = False
    if first_trainable is not None:
        current_first = next((p.detach() for p in model.parameters() if p.requires_grad), None)
        if current_first is not None:
            params_changed = not torch.allclose(first_trainable.to(current_first.device), current_first)

    gpu_mem = {}
    if device.type == "cuda":
        gpu_mem = {
            "gpu_name": torch.cuda.get_device_name(device),
            "peak_allocated_mb": round(torch.cuda.max_memory_allocated(device) / (1024 * 1024), 2),
            "peak_reserved_mb": round(torch.cuda.max_memory_reserved(device) / (1024 * 1024), 2),
        }

    total_runtime = round(time.perf_counter() - t_total_start, 3)
    train_compute_sec = fwd_total_sec + bwd_total_sec + opt_total_sec
    grad_norm_stats = {
        "min": round(min(grad_norms), 4) if grad_norms else 0.0,
        "mean": round(sum(grad_norms) / len(grad_norms), 4) if grad_norms else 0.0,
        "max": round(max(grad_norms), 4) if grad_norms else 0.0,
    }
    summary = {
        "device": str(device),
        "use_fp16": use_fp16,
        "precision": "fp16_amp" if use_fp16 else "fp32",
        "model_info": loaded_info,
        "model_load_seconds": model_load_seconds,
        "train_documents": len(train_ds.document_ids),
        "train_windows": len(train_ds),
        "val_documents": len(val_ds.document_ids),
        "val_windows": len(val_ds),
        "planned_steps": total_opt_steps,
        "global_steps": global_step,
        "skipped_overflow_updates": skipped_overflow_updates,
        "skipped_zero_sup_updates": skipped_zero_sup_updates,
        "early_stopped": early_stopped,
        "parameters_updated": params_changed,
        "grad_norm_stats": grad_norm_stats,
        "initial_validation_loss": initial_metrics["validation_loss"],
        "timing": {
            "forward_seconds": round(fwd_total_sec, 3),
            "backward_seconds": round(bwd_total_sec, 3),
            "optimizer_step_seconds": round(opt_total_sec, 3),
            "train_compute_seconds": round(train_compute_sec, 3),
            "validation_seconds": round(val_total_sec, 3),
            "checkpoint_write_seconds": round(ckpt_write_total_sec, 3),
            "avg_step_seconds": round(sum(step_times) / max(1, len(step_times)), 3),
            "windows_per_second": round(windows_processed / max(1e-6, train_compute_sec), 3),
            "supervised_tokens_per_second": round(tokens_processed / max(1e-6, train_compute_sec), 1),
            "total_runtime_seconds": total_runtime,
        },
        "gpu_memory": gpu_mem,
        "best_micro_f1": best_micro_f1,
        "best_val_loss": best_val_loss,
        "best_bundle_dir": str(best_bundle_dir),
        "best_metrics": best_metrics,
        "history": history,
    }
    (out_dir / "training_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
