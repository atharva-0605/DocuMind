"""Stage 2 DistilBERT PII token classification training, checkpointing, and evaluation runner.

Supports local CPU smoke verification and single-GPU Colab fine-tuning using custom 19-bit
partial-label marginal cross-entropy, microbatch supervised-token-normalized gradient
accumulation, and document-level coverage-aware validation selection.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import random
import shutil
import time
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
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
    PINNED_TOKENIZER_REPO_ID,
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
    fp16: bool | None = None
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

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    model_info = {
        "model_identifier": model_name_or_path,
        "revision": revision,
        "tokenizer_revision": PINNED_TOKENIZER_REVISION,
        "license": "apache-2.0",
        "num_labels": int(config.num_labels),
        "num_hidden_layers": int(getattr(config, "n_layers", getattr(config, "num_hidden_layers", 0))),
        "hidden_size": int(getattr(config, "dim", getattr(config, "hidden_size", 0))),
        "num_attention_heads": int(getattr(config, "n_heads", getattr(config, "num_attention_heads", 0))),
        "total_parameters": total_params,
        "trainable_parameters": trainable_params,
        "label2id": dict(config.label2id),
        "id2label": {str(k): v for k, v in config.id2label.items()},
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

    t0 = time.perf_counter()
    for batch in val_loader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        allowed_masks = batch["allowed_label_masks"].to(device)
        sup_mask = batch["supervision_mask"].to(device)

        with torch.amp.autocast("cuda", enabled=(use_fp16 and device.type == "cuda")):
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            logits = outputs.logits

        loss_sum, sup_cnt = compute_partial_label_loss(
            logits,
            allowed_masks,
            sup_mask,
            reduction="sum",
        )
        total_loss_sum += float(loss_sum.item())
        total_sup_tokens += sup_cnt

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

    eval_seconds = time.perf_counter() - t0
    val_loss = total_loss_sum / total_sup_tokens if total_sup_tokens > 0 else 0.0

    doc_records: list[dict[str, Any]] = []
    agg_bio = {"total_tokens": 0, "total_non_o_tokens": 0, "raw_invalid_bio_transitions": 0}
    for did, win_preds in per_doc_windows.items():
        gt = val_gt_map[did]
        pred_spans, bio_st = aggregate_window_predictions_to_document(win_preds)
        for k in agg_bio:
            agg_bio[k] += bio_st[k]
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

    metrics = evaluate_corpus_predictions(doc_records, bio_diagnostics=agg_bio)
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

    Normalizing each microbatch's sum loss by the exact supervised-token total across ALL
    microbatches inside the accumulation window guarantees identical gradient weighting
    regardless of variable window lengths or masked '-100' density per microbatch.
    Returns (step_mean_loss, total_supervised_tokens, forward_sec, backward_sec).
    """
    total_sup_tokens = sum(int(b["supervision_mask"].sum().item()) for b in accum_batches)
    denom = max(1, total_sup_tokens)

    step_loss_sum = 0.0
    fwd_sec = 0.0
    bwd_sec = 0.0

    for mb in accum_batches:
        input_ids = mb["input_ids"].to(device)
        attention_mask = mb["attention_mask"].to(device)
        allowed_masks = mb["allowed_label_masks"].to(device)
        sup_mask = mb["supervision_mask"].to(device)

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
        fwd_sec += time.perf_counter() - t_f0

        step_loss_sum += float(loss_sum.item())
        scaled_loss = loss_sum / float(denom)

        t_b0 = time.perf_counter()
        if scaler is not None and use_fp16 and device.type == "cuda":
            scaler.scale(scaled_loss).backward()
        else:
            scaled_loss.backward()
        bwd_sec += time.perf_counter() - t_b0

    mean_loss = step_loss_sum / total_sup_tokens if total_sup_tokens > 0 else 0.0
    return mean_loss, total_sup_tokens, fwd_sec, bwd_sec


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

    # Copy pinned tokenizer files directly so bundle is completely self-contained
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


def train_distilbert_pii(
    config: PIITrainingConfig,
    *,
    model: nn.Module | None = None,
    model_info: Mapping[str, Any] | None = None,
    local_files_only: bool = False,
) -> dict[str, Any]:
    """Execute complete Phase 2.4 training loop with partial-label loss and early stopping."""
    t_total_start = time.perf_counter()
    set_deterministic_seed(config.seed)
    device = resolve_execution_device(config.device)
    if device.type == "cpu":
        torch.set_num_threads(max(1, min(config.cpu_threads, os.cpu_count() or 2)))

    use_fp16 = bool(config.fp16) if config.fp16 is not None else (device.type == "cuda")
    if device.type == "cpu" and use_fp16:
        use_fp16 = False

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

    # 1. Model initialization
    t_load0 = time.perf_counter()
    if model is None:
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
    model_load_seconds = round(time.perf_counter() - t_load0, 3)

    # 2. Datasets and dynamic collation
    train_ds = load_pii_window_dataset(
        split="train",
        subset=config.train_subset,
        data_dir=data_dir,
        max_docs=config.max_train_docs,
    )
    val_ds = load_pii_window_dataset(
        split="validation",
        subset=config.val_subset,
        data_dir=data_dir,
        max_docs=config.max_val_docs,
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
    scaler = torch.amp.GradScaler("cuda", enabled=(use_fp16 and device.type == "cuda"))

    start_step = 0
    best_micro_f1 = -1.0
    best_val_loss = float("inf")
    no_improve_evals = 0
    history: list[dict[str, Any]] = []

    if config.resume_from_checkpoint:
        ckpt_dir = Path(config.resume_from_checkpoint)
        opt_p = ckpt_dir / "optimizer_state.pt"
        if opt_p.exists():
            state = torch.load(opt_p, map_location=device, weights_only=True)
            optimizer.load_state_dict(state["optimizer"])
            scheduler.load_state_dict(state["scheduler"])
            start_step = int(state.get("global_step", 0))
            best_micro_f1 = float(state.get("best_micro_f1", -1.0))
            best_val_loss = float(state.get("best_val_loss", float("inf")))

    # Track reference parameter snapshot to verify real updates in smoke/unit tests
    first_trainable = next((p.detach().clone() for p in model.parameters() if p.requires_grad), None)

    global_step = start_step
    fwd_total_sec = 0.0
    bwd_total_sec = 0.0
    opt_total_sec = 0.0
    step_times: list[float] = []
    tokens_processed = 0
    windows_processed = 0
    best_metrics: dict[str, Any] | None = None
    best_bundle_dir = out_dir / "best_model"
    resume_dir = out_dir / "resume_checkpoint"
    early_stopped = False

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    max_epochs = int(math.ceil(config.num_epochs))
    for epoch in range(1, max_epochs + 1):
        if global_step >= total_opt_steps or early_stopped:
            break
        model.train()
        epoch_loss_weighted = 0.0
        epoch_sup_tokens = 0
        accum_buf: list[dict[str, Any]] = []

        for batch in train_loader:
            if global_step >= total_opt_steps or early_stopped:
                break
            accum_buf.append(batch)
            if len(accum_buf) < grad_accum and (
                len(accum_buf) + batches_per_epoch * 0 < len(train_loader)
            ):
                # Wait until grad_accum microbatches collected; handle tail below
                if len(accum_buf) < grad_accum:
                    pass
            # Flush when full window or step cap reached
            is_last_batch_of_epoch = False  # handled cleanly post-loop
            if len(accum_buf) < grad_accum:
                continue

            optimizer.zero_grad(set_to_none=True)
            t_s0 = time.perf_counter()
            step_loss, sup_toks, f_s, b_s = run_microbatch_accumulation_step(
                model=model,
                accum_batches=accum_buf,
                device=device,
                use_fp16=use_fp16,
                scaler=scaler,
            )
            t_o0 = time.perf_counter()
            if scaler.is_enabled():
                scaler.unscale_(optimizer)
            grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), config.max_grad_norm))
            if not math.isfinite(grad_norm):
                raise FloatingPointError(f"Non-finite gradient norm detected at step {global_step}: {grad_norm}")
            if scaler.is_enabled():
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()
            scheduler.step()
            o_s = time.perf_counter() - t_o0

            global_step += 1
            fwd_total_sec += f_s
            bwd_total_sec += b_s
            opt_total_sec += o_s
            step_times.append(time.perf_counter() - t_s0)
            windows_processed += sum(int(mb["input_ids"].shape[0]) for mb in accum_buf)
            tokens_processed += sup_toks
            epoch_loss_weighted += step_loss * sup_toks
            epoch_sup_tokens += sup_toks
            accum_buf.clear()

            if config.eval_every_n_steps and global_step % config.eval_every_n_steps == 0 and global_step < total_opt_steps:
                ev_metrics = evaluate_model_on_validation(
                    model=model, val_loader=val_loader, val_gt_map=val_gt_map, device=device, use_fp16=use_fp16
                )
                cur_f1 = float(ev_metrics["overall"]["micro_f1"])
                cur_vloss = float(ev_metrics["validation_loss"])
                history.append(
                    {
                        "epoch": epoch,
                        "step": global_step,
                        "train_loss": round(step_loss, 6),
                        "validation_loss": cur_vloss,
                        "micro_f1": cur_f1,
                        "macro_f1": float(ev_metrics["overall"]["macro_f1"]),
                        "lr": float(scheduler.get_last_lr()[0]),
                    }
                )
                improved = (cur_f1 > best_micro_f1 + config.min_delta_f1) or (
                    abs(cur_f1 - best_micro_f1) <= config.min_delta_f1 and cur_vloss < best_val_loss
                )
                if improved:
                    best_micro_f1 = cur_f1
                    best_val_loss = cur_vloss
                    best_metrics = ev_metrics
                    no_improve_evals = 0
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
                else:
                    no_improve_evals += 1
                    if no_improve_evals >= config.early_stopping_patience:
                        early_stopped = True
                model.train()

        # Flush remaining tail microbatches in epoch if step budget remains
        if accum_buf and global_step < total_opt_steps and not early_stopped:
            optimizer.zero_grad(set_to_none=True)
            t_s0 = time.perf_counter()
            step_loss, sup_toks, f_s, b_s = run_microbatch_accumulation_step(
                model=model,
                accum_batches=accum_buf,
                device=device,
                use_fp16=use_fp16,
                scaler=scaler,
            )
            t_o0 = time.perf_counter()
            if scaler.is_enabled():
                scaler.unscale_(optimizer)
            grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), config.max_grad_norm))
            if not math.isfinite(grad_norm):
                raise FloatingPointError(f"Non-finite gradient norm detected at tail step {global_step}")
            if scaler.is_enabled():
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()
            scheduler.step()
            o_s = time.perf_counter() - t_o0
            global_step += 1
            fwd_total_sec += f_s
            bwd_total_sec += b_s
            opt_total_sec += o_s
            step_times.append(time.perf_counter() - t_s0)
            windows_processed += sum(int(mb["input_ids"].shape[0]) for mb in accum_buf)
            tokens_processed += sup_toks
            epoch_loss_weighted += step_loss * sup_toks
            epoch_sup_tokens += sup_toks
            accum_buf.clear()

        # Epoch-end validation evaluation
        ev_metrics = evaluate_model_on_validation(
            model=model, val_loader=val_loader, val_gt_map=val_gt_map, device=device, use_fp16=use_fp16
        )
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
        else:
            no_improve_evals += 1
            if no_improve_evals >= config.early_stopping_patience:
                early_stopped = True

        if config.save_optimizer_state:
            resume_dir.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(str(resume_dir), safe_serialization=True)
            torch.save(
                {
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "global_step": global_step,
                    "epoch": epoch,
                    "best_micro_f1": best_micro_f1,
                    "best_val_loss": best_val_loss,
                },
                resume_dir / "optimizer_state.pt",
            )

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
    summary = {
        "device": str(device),
        "use_fp16": use_fp16,
        "model_info": loaded_info,
        "model_load_seconds": model_load_seconds,
        "train_documents": len(train_ds.document_ids),
        "train_windows": len(train_ds),
        "val_documents": len(val_ds.document_ids),
        "val_windows": len(val_ds),
        "global_steps": global_step,
        "early_stopped": early_stopped,
        "parameters_updated": params_changed,
        "timing": {
            "forward_seconds": round(fwd_total_sec, 3),
            "backward_seconds": round(bwd_total_sec, 3),
            "optimizer_step_seconds": round(opt_total_sec, 3),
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
