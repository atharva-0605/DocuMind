"""Stage 1, Phase 1.5: Unknown detection, rejection logic, and configuration persistence."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from ml.config import DOCUMENT_CLASSES, UNKNOWN_CLASS

CONFIG_VERSION = "1.5.0"

DEFAULT_TEXT_QUALITY_REQUIREMENTS: dict[str, Any] = {
    "min_non_whitespace_chars": 15,
    "min_alnum_tokens": 3,
    "min_alpha_words": 2,
    "min_ascii_alpha_ratio": 0.75,
    "min_alpha_chars_for_script_check": 15,
    "tfidf_min_nonzero_features": 1,
}


@dataclass(frozen=True)
class RejectionConfig:
    """Frozen configuration defining Unknown rejection thresholds and verification hashes."""

    config_version: str
    canonical_classes: list[str]
    unknown_label: str
    selected_probability_method: str
    pipeline_artifact: str
    pipeline_sha256: str
    dataset_fingerprint: str
    max_prob_threshold: float
    margin_threshold: float
    margin_rejection_enabled: bool
    text_quality_requirements: dict[str, Any]
    rejection_rules: list[str]
    frozen_at_utc: str
    config_sha256: str = ""


def compute_config_sha256(cfg: RejectionConfig) -> str:
    """Return a deterministic SHA-256 hash over the frozen behavioral rejection settings."""
    payload = asdict(cfg)
    payload.pop("config_sha256", None)
    payload.pop("frozen_at_utc", None)
    encoded = json.dumps(payload, sort_keys=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def build_frozen_rejection_config(
    *,
    selected_probability_method: str,
    pipeline_artifact: str,
    pipeline_sha256: str,
    dataset_fingerprint: str,
    max_prob_threshold: float,
    margin_threshold: float,
    margin_rejection_enabled: bool,
) -> RejectionConfig:
    """Construct a frozen RejectionConfig with populated verification hash."""
    rules = [
        "1. Reject empty or minimum-quality-failing text (non-ws < 15, < 3 alnum tokens, < 2 alpha words, or non-English script).",
        "2. Reject when TF-IDF transformation contains zero usable vocabulary features.",
        f"3. Reject as Unknown when max class probability < {max_prob_threshold:.2f}.",
    ]
    if margin_rejection_enabled:
        rules.append(
            f"4. Reject as Unknown when top-2 probability margin < {margin_threshold:.2f}."
        )
    else:
        rules.append("4. Margin-based rejection disabled (simpler max-probability rule selected).")

    base = RejectionConfig(
        config_version=CONFIG_VERSION,
        canonical_classes=list(DOCUMENT_CLASSES),
        unknown_label=UNKNOWN_CLASS,
        selected_probability_method=selected_probability_method,
        pipeline_artifact=pipeline_artifact,
        pipeline_sha256=pipeline_sha256,
        dataset_fingerprint=dataset_fingerprint,
        max_prob_threshold=round(float(max_prob_threshold), 4),
        margin_threshold=round(float(margin_threshold), 4),
        margin_rejection_enabled=bool(margin_rejection_enabled),
        text_quality_requirements=dict(DEFAULT_TEXT_QUALITY_REQUIREMENTS),
        rejection_rules=rules,
        frozen_at_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"),
    )
    return RejectionConfig(**{**asdict(base), "config_sha256": compute_config_sha256(base)})


def save_rejection_config(cfg: RejectionConfig, path: Path) -> None:
    """Serialize frozen RejectionConfig cleanly to JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(asdict(cfg), indent=2), encoding="utf-8")


def load_rejection_config(path: Path) -> RejectionConfig:
    """Load RejectionConfig from JSON and verify canonical labels and config hash."""
    data = json.loads(path.read_text(encoding="utf-8"))
    cfg = RejectionConfig(**data)
    if tuple(cfg.canonical_classes) != DOCUMENT_CLASSES:
        raise ValueError(f"Canonical class mismatch in {path}: {cfg.canonical_classes}")
    if cfg.unknown_label != UNKNOWN_CLASS:
        raise ValueError(f"Unexpected unknown_label in {path}: {cfg.unknown_label}")
    expected_hash = compute_config_sha256(cfg)
    if cfg.config_sha256 != expected_hash:
        raise ValueError(
            f"RejectionConfig integrity check failed: expected {expected_hash}, got {cfg.config_sha256}"
        )
    return cfg


def check_inference_text_quality(
    text: str,
    reqs: dict[str, Any] = DEFAULT_TEXT_QUALITY_REQUIREMENTS,
) -> str | None:
    """Verify minimum text quality before classification, returning an explicit reason or None."""
    if not text or not text.strip():
        return "empty_text"
    non_ws = sum(1 for ch in text if not ch.isspace())
    alnum_tokens = re.findall(r"[A-Za-z0-9]{2,}", text)
    alpha_words = re.findall(r"[A-Za-z]{2,}", text)
    if (
        non_ws < reqs["min_non_whitespace_chars"]
        or len(alnum_tokens) < reqs["min_alnum_tokens"]
        or len(alpha_words) < reqs["min_alpha_words"]
    ):
        return "insufficient_text"

    all_alpha = [ch for ch in text if ch.isalpha()]
    ascii_alpha = [ch for ch in all_alpha if "a" <= ch.lower() <= "z"]
    if len(all_alpha) >= reqs["min_alpha_chars_for_script_check"]:
        if (len(ascii_alpha) / len(all_alpha)) < reqs["min_ascii_alpha_ratio"]:
            return "non_english_script"
    return None


def predict_with_rejection(
    model: Any,
    texts: list[str],
    cfg: RejectionConfig,
) -> list[dict[str, Any]]:
    """Classify documents with Unknown rejection based on text quality, TF-IDF features, and thresholds."""
    if not texts:
        return []

    classes = [str(c) for c in getattr(model, "classes_", cfg.canonical_classes)]
    if set(classes) != set(DOCUMENT_CLASSES):
        raise ValueError(f"Model class set mismatch: {classes}")

    quality_reasons = [
        check_inference_text_quality(t, cfg.text_quality_requirements) for t in texts
    ]

    # Run TF-IDF + probabilities once in batch for documents passing quality checks
    valid_indices = [idx for idx, reason in enumerate(quality_reasons) if reason is None]
    probs_map: dict[int, np.ndarray] = {}
    nnz_map: dict[int, int] = {}

    if valid_indices:
        valid_texts = [texts[idx] for idx in valid_indices]
        tfidf_step = model.named_steps["tfidf"]
        sparse_feats = tfidf_step.transform(valid_texts)
        valid_probs = np.asarray(model.predict_proba(valid_texts), dtype=np.float64)
        for pos, orig_idx in enumerate(valid_indices):
            nnz_map[orig_idx] = int(sparse_feats[pos].nnz)
            probs_map[orig_idx] = valid_probs[pos]

    results: list[dict[str, Any]] = []
    min_nnz = int(cfg.text_quality_requirements.get("tfidf_min_nonzero_features", 1))

    for idx, text in enumerate(texts):
        q_reason = quality_reasons[idx]
        if q_reason is not None:
            results.append(
                {
                    "final_label": cfg.unknown_label,
                    "predicted_known_class": None,
                    "max_probability": 0.0,
                    "second_probability": 0.0,
                    "margin": 0.0,
                    "has_usable_tfidf_features": False,
                    "tfidf_nnz": 0,
                    "rejected": True,
                    "rejection_reason": q_reason,
                    "probabilities": {cls: 0.0 for cls in cfg.canonical_classes},
                }
            )
            continue

        nnz = nnz_map[idx]
        has_features = nnz >= min_nnz
        if not has_features:
            results.append(
                {
                    "final_label": cfg.unknown_label,
                    "predicted_known_class": None,
                    "max_probability": 0.0,
                    "second_probability": 0.0,
                    "margin": 0.0,
                    "has_usable_tfidf_features": False,
                    "tfidf_nnz": nnz,
                    "rejected": True,
                    "rejection_reason": "no_usable_tfidf_features",
                    "probabilities": {cls: 0.0 for cls in cfg.canonical_classes},
                }
            )
            continue

        prob_vec = probs_map[idx]
        sorted_order = np.argsort(prob_vec)[::-1]
        top_idx = int(sorted_order[0])
        second_idx = int(sorted_order[1]) if len(sorted_order) > 1 else top_idx
        max_p = float(prob_vec[top_idx])
        second_p = float(prob_vec[second_idx]) if len(sorted_order) > 1 else 0.0
        margin = max_p - second_p
        pred_cls = classes[top_idx]

        below_conf = max_p < cfg.max_prob_threshold
        below_margin = cfg.margin_rejection_enabled and (margin < cfg.margin_threshold)

        if below_conf and below_margin:
            reason: str | None = "below_confidence_and_margin_thresholds"
        elif below_conf:
            reason = "below_confidence_threshold"
        elif below_margin:
            reason = "below_margin_threshold"
        else:
            reason = None

        rejected = reason is not None
        results.append(
            {
                "final_label": cfg.unknown_label if rejected else pred_cls,
                "predicted_known_class": pred_cls,
                "max_probability": round(max_p, 6),
                "second_probability": round(second_p, 6),
                "margin": round(margin, 6),
                "has_usable_tfidf_features": True,
                "tfidf_nnz": nnz,
                "rejected": rejected,
                "rejection_reason": reason,
                "probabilities": {
                    cls: round(float(prob_vec[classes.index(cls)]), 6)
                    for cls in cfg.canonical_classes
                },
            }
        )

    return results
