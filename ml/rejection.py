"""Stage 1, Phase 1.5 & 1.5.1: Unknown detection, multi-signal rejection, and safe local predictor."""

from __future__ import annotations

import hashlib
import json
import re
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from scipy.sparse import csr_matrix
from sklearn.preprocessing import normalize

from ml.config import DOCUMENT_CLASSES, UNKNOWN_CLASS
from ml.structural import analyze_document_structure, evaluate_structural_conflict

CONFIG_VERSION = "1.5.0"
CONFIG_VERSION_V2 = "1.5.1"

DEFAULT_TEXT_QUALITY_REQUIREMENTS: dict[str, Any] = {
    "min_non_whitespace_chars": 15,
    "min_alnum_tokens": 3,
    "min_alpha_words": 2,
    "min_ascii_alpha_ratio": 0.75,
    "min_alpha_chars_for_script_check": 15,
    "tfidf_min_nonzero_features": 1,
}

_MASK_AND_PLACEHOLDER_TOKENS: frozenset[str] = frozenset(
    {"email", "phone", "ssn", "iban", "card", "pan"}
)

_V1_HASH_KEYS: tuple[str, ...] = (
    "config_version",
    "canonical_classes",
    "unknown_label",
    "selected_probability_method",
    "pipeline_artifact",
    "pipeline_sha256",
    "dataset_fingerprint",
    "max_prob_threshold",
    "margin_threshold",
    "margin_rejection_enabled",
    "text_quality_requirements",
    "rejection_rules",
)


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
    # Phase 1.5.1 optional multi-signal fields (default values preserve V1 backward compatibility)
    model_version: str = "v1"
    strategy_name: str = "confidence_and_margin"
    soft_prob_threshold: float = 0.0
    soft_margin_threshold: float = 0.0
    similarity_mode: str = "none"
    min_max_train_similarity: float = 0.0
    similarity_reference_artifact: str = ""
    similarity_reference_sha256: str = ""
    vocab_coverage_enabled: bool = False
    min_vocab_coverage: float = 0.0
    soft_vocab_coverage_threshold: float = 0.0
    review_confidence_threshold: float = 0.85


@dataclass
class TrainingSimilarityIndex:
    """Compact sparse TF-IDF training reference for OOD document familiarity and vocab checks."""

    classes: list[str]
    train_matrix: csr_matrix
    class_row_indices: dict[str, np.ndarray]
    centroids: np.ndarray
    word_vocabulary: frozenset[str]


def _extract_normalized_features(model: Any, texts: list[str]) -> csr_matrix:
    tfidf_step = model.named_steps["tfidf"]
    raw_mat = tfidf_step.transform(texts)
    return csr_matrix(normalize(raw_mat, norm="l2", copy=True))


def extract_word_vocabulary(model: Any) -> frozenset[str]:
    """Extract lowercase word vocabulary from either TfidfVectorizer or FeatureUnion pipeline."""
    tfidf_step = model.named_steps["tfidf"]
    if hasattr(tfidf_step, "vocabulary_"):
        return frozenset(tfidf_step.vocabulary_.keys())
    if hasattr(tfidf_step, "transformer_list"):
        for name, sub in tfidf_step.transformer_list:
            if name == "word" and hasattr(sub, "vocabulary_"):
                return frozenset(sub.vocabulary_.keys())
    return frozenset()


def build_training_similarity_index(
    model: Any,
    train_records: list[dict[str, str]],
) -> TrainingSimilarityIndex:
    """Build sparse L2-normalized training similarity references from training data only."""
    texts = [r["cleaned_text"] for r in train_records]
    labels = [r["label"] for r in train_records]
    classes = [str(c) for c in getattr(model, "classes_", DOCUMENT_CLASSES)]
    train_mat = _extract_normalized_features(model, texts)

    cls_rows: dict[str, np.ndarray] = {}
    centroids_list: list[np.ndarray] = []
    for cls in classes:
        idx = np.array([i for i, y in enumerate(labels) if y == cls], dtype=int)
        cls_rows[cls] = idx
        if len(idx) > 0:
            cent = np.asarray(train_mat[idx].mean(axis=0)).ravel()
            norm = float(np.linalg.norm(cent))
            centroids_list.append(cent / norm if norm > 0.0 else cent)
        else:  # pragma: no cover - verified all 5 classes present
            centroids_list.append(np.zeros(train_mat.shape[1], dtype=np.float64))

    centroids = np.vstack(centroids_list)
    word_vocab = extract_word_vocabulary(model)
    return TrainingSimilarityIndex(
        classes=classes,
        train_matrix=train_mat,
        class_row_indices=cls_rows,
        centroids=centroids,
        word_vocabulary=word_vocab,
    )


def compute_vocabulary_coverage(text: str, word_vocab: frozenset[str]) -> float:
    """Compute share of meaningful alphanumeric input tokens present in training word vocabulary.

    Conservative PII mask tags (`email`, `phone`, `ssn`, `iban`, `card`, `pan`) are excluded
    so privacy masking never penalizes unfamiliarity coverage.
    """
    if not text or not word_vocab:
        return 0.0
    tokens = [
        tok
        for tok in re.findall(r"[a-z0-9]{2,}", text.lower())
        if tok not in _MASK_AND_PLACEHOLDER_TOKENS
    ]
    if not tokens:
        return 0.0
    hits = sum(1 for tok in tokens if tok in word_vocab)
    return round(hits / len(tokens), 6)


def compute_familiarity_scores(
    model: Any,
    texts: list[str],
    pred_classes: list[str],
    sim_index: TrainingSimilarityIndex,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute sparse cosine similarity to predicted class centroid and max training neighbor."""
    if not texts:
        return np.empty((0,), dtype=np.float64), np.empty((0,), dtype=np.float64)
    q_mat = _extract_normalized_features(model, texts)
    cent_sims_all = np.asarray(q_mat @ sim_index.centroids.T, dtype=np.float64)
    cls_to_cent_idx = {cls: i for i, cls in enumerate(sim_index.classes)}

    cent_out = np.zeros(len(texts), dtype=np.float64)
    max_out = np.zeros(len(texts), dtype=np.float64)

    # Sparse matrix multiply against full training matrix once, then slice by predicted class
    tr_sims_all = np.asarray((q_mat @ sim_index.train_matrix.T).toarray(), dtype=np.float64)
    for i, cls in enumerate(pred_classes):
        cent_out[i] = float(cent_sims_all[i, cls_to_cent_idx[cls]])
        rows = sim_index.class_row_indices.get(cls)
        if rows is not None and len(rows) > 0:
            max_out[i] = float(np.max(tr_sims_all[i, rows]))
    return cent_out, max_out


def compute_config_sha256(cfg: RejectionConfig) -> str:
    """Return a deterministic SHA-256 hash over frozen rejection configuration settings."""
    payload = asdict(cfg)
    if payload.get("model_version", "v1") == "v1":
        hashed_payload = {k: payload[k] for k in _V1_HASH_KEYS}
    else:
        hashed_payload = dict(payload)
        hashed_payload.pop("config_sha256", None)
        hashed_payload.pop("frozen_at_utc", None)
    encoded = json.dumps(hashed_payload, sort_keys=True).encode("utf-8")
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
    model_version: str = "v1",
    strategy_name: str = "confidence_and_margin",
    soft_prob_threshold: float = 0.0,
    soft_margin_threshold: float = 0.0,
    similarity_mode: str = "none",
    min_max_train_similarity: float = 0.0,
    similarity_reference_artifact: str = "",
    similarity_reference_sha256: str = "",
    vocab_coverage_enabled: bool = False,
    min_vocab_coverage: float = 0.0,
    soft_vocab_coverage_threshold: float = 0.0,
    review_confidence_threshold: float = 0.85,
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

    if similarity_mode == "consensus_with_prob":
        rules.append(
            f"5. Multi-signal familiarity consensus: reject as Unknown when max class probability < {soft_prob_threshold:.2f} "
            f"AND max training cosine similarity < {min_max_train_similarity:.2f} (does not reject confident docs on similarity alone)."
        )
    elif similarity_mode == "four_signal_consensus":
        rules.append(
            f"5. Four-signal consensus: reject when >=2 weak signals among [prob<{soft_prob_threshold:.2f}, "
            f"margin<{soft_margin_threshold:.2f}, max_sim<{min_max_train_similarity:.2f}, vocab_cov<{soft_vocab_coverage_threshold:.2f}]."
        )
    if vocab_coverage_enabled and min_vocab_coverage > 0.0:
        rules.append(
            f"6. Reject as Unknown when training vocabulary coverage < {min_vocab_coverage:.2f}."
        )

    base = RejectionConfig(
        config_version=CONFIG_VERSION if model_version == "v1" else CONFIG_VERSION_V2,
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
        model_version=model_version,
        strategy_name=strategy_name,
        soft_prob_threshold=round(float(soft_prob_threshold), 4),
        soft_margin_threshold=round(float(soft_margin_threshold), 4),
        similarity_mode=similarity_mode,
        min_max_train_similarity=round(float(min_max_train_similarity), 4),
        similarity_reference_artifact=similarity_reference_artifact,
        similarity_reference_sha256=similarity_reference_sha256,
        vocab_coverage_enabled=bool(vocab_coverage_enabled),
        min_vocab_coverage=round(float(min_vocab_coverage), 4),
        soft_vocab_coverage_threshold=round(float(soft_vocab_coverage_threshold), 4),
        review_confidence_threshold=round(float(review_confidence_threshold), 4),
    )
    return RejectionConfig(**{**asdict(base), "config_sha256": compute_config_sha256(base)})


def save_rejection_config(cfg: RejectionConfig, path: Path) -> None:
    """Serialize frozen RejectionConfig cleanly to JSON (writing V1 schema if model_version == 'v1')."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = asdict(cfg)
    if cfg.model_version == "v1":
        allowed = set(_V1_HASH_KEYS) | {"frozen_at_utc", "config_sha256"}
        payload = {k: payload[k] for k in payload if k in allowed}
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def load_rejection_config(path: Path) -> RejectionConfig:
    """Load RejectionConfig from JSON and verify canonical labels and config hash."""
    if not path.is_file():
        raise FileNotFoundError(f"Missing rejection configuration file: {path}")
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
    if not isinstance(text, str):
        return "invalid_input_type"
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
    sim_index: TrainingSimilarityIndex | None = None,
) -> list[dict[str, Any]]:
    """Classify documents with Unknown rejection based on quality, TF-IDF features, confidence, and V2 signals."""
    if not isinstance(texts, list):
        raise TypeError("Expected `texts` to be a list of document strings.")
    if not texts:
        return []

    classes = [str(c) for c in getattr(model, "classes_", cfg.canonical_classes)]
    if set(classes) != set(DOCUMENT_CLASSES):
        raise ValueError(f"Model class set mismatch: {classes}")
    if cfg.similarity_mode != "none" and sim_index is None:
        raise ValueError("Similarity reference index is required for configured similarity rejection mode.")

    quality_reasons = [
        check_inference_text_quality(t, cfg.text_quality_requirements) for t in texts
    ]

    valid_indices = [idx for idx, reason in enumerate(quality_reasons) if reason is None]
    probs_map: dict[int, np.ndarray] = {}
    nnz_map: dict[int, int] = {}
    cent_sim_map: dict[int, float] = {}
    max_sim_map: dict[int, float] = {}
    vocab_cov_map: dict[int, float] = {}

    word_vocab = (
        sim_index.word_vocabulary
        if sim_index is not None
        else extract_word_vocabulary(model)
    )

    if valid_indices:
        valid_texts = [texts[idx] for idx in valid_indices]
        tfidf_step = model.named_steps["tfidf"]
        sparse_feats = tfidf_step.transform(valid_texts)
        valid_probs = np.asarray(model.predict_proba(valid_texts), dtype=np.float64)
        valid_preds = [classes[int(np.argmax(valid_probs[p]))] for p in range(len(valid_texts))]

        if sim_index is not None:
            cent_sims, max_sims = compute_familiarity_scores(
                model, valid_texts, valid_preds, sim_index
            )
        else:
            cent_sims = np.zeros(len(valid_texts), dtype=np.float64)
            max_sims = np.zeros(len(valid_texts), dtype=np.float64)

        for pos, orig_idx in enumerate(valid_indices):
            nnz_map[orig_idx] = int(sparse_feats[pos].nnz)
            probs_map[orig_idx] = valid_probs[pos]
            cent_sim_map[orig_idx] = float(cent_sims[pos])
            max_sim_map[orig_idx] = float(max_sims[pos])
            vocab_cov_map[orig_idx] = compute_vocabulary_coverage(valid_texts[pos], word_vocab)

    results: list[dict[str, Any]] = []
    min_nnz = int(cfg.text_quality_requirements.get("tfidf_min_nonzero_features", 1))

    for idx in range(len(texts)):
        q_reason = quality_reasons[idx]
        if q_reason is not None:
            results.append(
                {
                    "final_label": cfg.unknown_label,
                    "predicted_known_class": None,
                    "max_probability": 0.0,
                    "second_probability": 0.0,
                    "margin": 0.0,
                    "centroid_similarity": 0.0,
                    "max_train_similarity": 0.0,
                    "vocabulary_coverage": 0.0,
                    "has_usable_tfidf_features": False,
                    "tfidf_nnz": 0,
                    "rejected": True,
                    "rejection_reason": q_reason,
                    "rejection_reasons": [q_reason],
                    "probabilities": {cls: 0.0 for cls in cfg.canonical_classes},
                }
            )
            continue

        nnz = nnz_map[idx]
        vocab_cov = vocab_cov_map[idx]
        if nnz < min_nnz:
            results.append(
                {
                    "final_label": cfg.unknown_label,
                    "predicted_known_class": None,
                    "max_probability": 0.0,
                    "second_probability": 0.0,
                    "margin": 0.0,
                    "centroid_similarity": 0.0,
                    "max_train_similarity": 0.0,
                    "vocabulary_coverage": round(vocab_cov, 6),
                    "has_usable_tfidf_features": False,
                    "tfidf_nnz": nnz,
                    "rejected": True,
                    "rejection_reason": "no_usable_tfidf_features",
                    "rejection_reasons": ["no_usable_tfidf_features"],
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
        cent_s = cent_sim_map[idx]
        max_s = max_sim_map[idx]

        below_conf = max_p < cfg.max_prob_threshold
        below_margin = cfg.margin_rejection_enabled and (margin < cfg.margin_threshold)

        reasons: list[str] = []
        if below_conf and below_margin and cfg.model_version == "v1":
            reasons.append("below_confidence_and_margin_thresholds")
        else:
            if below_conf:
                reasons.append("below_confidence_threshold")
            if below_margin:
                reasons.append("below_margin_threshold")

        if cfg.vocab_coverage_enabled and cfg.min_vocab_coverage > 0.0 and vocab_cov < cfg.min_vocab_coverage:
            reasons.append("below_vocabulary_coverage_floor")

        if cfg.similarity_mode == "consensus_with_prob":
            if max_p < cfg.soft_prob_threshold and max_s < cfg.min_max_train_similarity:
                reasons.append("low_confidence_and_low_training_similarity")
        elif cfg.similarity_mode == "four_signal_consensus":
            weak_flags = [
                max_p < cfg.soft_prob_threshold,
                margin < cfg.soft_margin_threshold,
                max_s < cfg.min_max_train_similarity,
                vocab_cov < cfg.soft_vocab_coverage_threshold,
            ]
            if sum(1 for f in weak_flags if f) >= 2:
                reasons.append("multi_signal_consensus_rejection")

        rejected = len(reasons) > 0
        primary_reason = reasons[0] if reasons else None
        results.append(
            {
                "final_label": cfg.unknown_label if rejected else pred_cls,
                "predicted_known_class": pred_cls,
                "max_probability": round(max_p, 6),
                "second_probability": round(second_p, 6),
                "margin": round(margin, 6),
                "centroid_similarity": round(cent_s, 6),
                "max_train_similarity": round(max_s, 6),
                "vocabulary_coverage": round(vocab_cov, 6),
                "has_usable_tfidf_features": True,
                "tfidf_nnz": nnz,
                "rejected": rejected,
                "rejection_reason": primary_reason,
                "rejection_reasons": reasons,
                "probabilities": {
                    cls: round(float(prob_vec[classes.index(cls)]), 6)
                    for cls in cfg.canonical_classes
                },
            }
        )

    return results


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_verified_predictor(
    artifact_dir: Path,
    config_filename: str = "rejection_config.json",
) -> dict[str, Any]:
    """Load and SHA-256-verify locally saved model, config, and optional similarity reference."""
    cfg_path = artifact_dir / config_filename
    cfg = load_rejection_config(cfg_path)

    pipe_path = artifact_dir / cfg.pipeline_artifact
    if not pipe_path.is_file():
        raise FileNotFoundError(f"Missing frozen model artifact: {pipe_path}")
    actual_pipe_sha = _sha256_file(pipe_path)
    if actual_pipe_sha != cfg.pipeline_sha256:
        raise ValueError(
            f"Pipeline SHA-256 mismatch for {pipe_path}: expected {cfg.pipeline_sha256}, got {actual_pipe_sha}"
        )
    model = joblib.load(pipe_path)

    sim_index: TrainingSimilarityIndex | None = None
    if cfg.similarity_reference_artifact:
        sim_path = artifact_dir / cfg.similarity_reference_artifact
        if not sim_path.is_file():
            raise FileNotFoundError(f"Missing similarity reference artifact: {sim_path}")
        actual_sim_sha = _sha256_file(sim_path)
        if actual_sim_sha != cfg.similarity_reference_sha256:
            raise ValueError(
                f"Similarity reference SHA-256 mismatch: expected {cfg.similarity_reference_sha256}, got {actual_sim_sha}"
            )
        sim_index = joblib.load(sim_path)

    return {
        "config": cfg,
        "model": model,
        "similarity_index": sim_index,
        "artifact_dir": artifact_dir,
    }


def predict_documents(
    predictor_bundle: dict[str, Any],
    texts: list[str],
    *,
    logger: Any = None,
    structural_checks_enabled: bool = True,
) -> list[dict[str, Any]]:
    """Deployment-ready inference interface returning structured labels, caveats, and review guidance.

    Never logs raw document text or personal information.
    """
    t0 = time.perf_counter()
    cfg: RejectionConfig = predictor_bundle["config"]
    model = predictor_bundle["model"]
    sim_index: TrainingSimilarityIndex | None = predictor_bundle.get("similarity_index")

    raw_outputs = predict_with_rejection(model, texts, cfg, sim_index=sim_index)
    is_calibrated = "temperature_scaled" in cfg.selected_probability_method or "sigmoid" in cfg.selected_probability_method
    sim_enabled = cfg.similarity_mode != "none"

    structured: list[dict[str, Any]] = []
    for text, out in zip(texts, raw_outputs):
        final_label = out["final_label"]
        rejected = bool(out["rejected"])
        rejection_reasons = list(out["rejection_reasons"])

        structural_assessment = analyze_document_structure(text) if structural_checks_enabled else None
        conflict_info = (
            evaluate_structural_conflict(
                candidate_class=out["predicted_known_class"],
                accepted=not rejected,
                assessment=structural_assessment,
            )
            if structural_assessment is not None
            else {
                "conflict_detected": False,
                "reject_to_unknown": False,
                "recommend_manual_review": False,
                "conflict_reasons": [],
                "advisory_note": None,
            }
        )

        if conflict_info["reject_to_unknown"] and not rejected:
            final_label = UNKNOWN_CLASS
            rejected = True
            rejection_reasons.extend(conflict_info["conflict_reasons"])

        manual_review = bool(
            rejected
            or out["max_probability"] < cfg.review_confidence_threshold
            or conflict_info["recommend_manual_review"]
        )
        if conflict_info["advisory_note"]:
            review_reason = conflict_info["advisory_note"]
        elif rejected:
            review_reason = "Rejected as Unknown; manual verification required."
        elif manual_review:
            review_reason = (
                f"Accepted below advisory review confidence ({cfg.review_confidence_threshold:.2f}); manual spot-check recommended."
            )
        else:
            review_reason = "High estimated confidence."

        structured.append(
            {
                "final_label": final_label,
                "candidate_known_class": out["predicted_known_class"],
                "estimated_confidence": out["max_probability"],
                "confidence_is_calibrated": is_calibrated,
                "confidence_disclaimer": (
                    "Estimated model score on CPU baseline; does not guarantee document category correctness."
                ),
                "probability_margin": out["margin"],
                "document_familiarity": (
                    {
                        "centroid_similarity": out["centroid_similarity"],
                        "max_train_similarity": out["max_train_similarity"],
                    }
                    if sim_enabled
                    else None
                ),
                "vocabulary_coverage": out["vocabulary_coverage"],
                "accepted": not rejected,
                "rejected": rejected,
                "rejection_reasons": rejection_reasons,
                "manual_review_recommended": manual_review,
                "review_recommendation_reason": review_reason,
                "structural_assessment": structural_assessment.to_dict() if structural_assessment is not None else None,
                "structural_conflict_detected": bool(conflict_info["conflict_detected"]),
                "conflicting_evidence": list(conflict_info["conflict_reasons"]),
                "structural_advisory_note": conflict_info["advisory_note"],
                "model_version": cfg.model_version,
                "probabilities": out["probabilities"],
            }
        )

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    if logger is not None:
        accepted_cnt = sum(1 for r in structured if r["accepted"])
        logger.info(
            "predict_documents completed: count=%d accepted=%d rejected=%d model_version=%s elapsed_ms=%.2f",
            len(structured),
            accepted_cnt,
            len(structured) - accepted_cnt,
            cfg.model_version,
            elapsed_ms,
        )
    return structured
