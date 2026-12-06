"""Isolated Version 3 prediction and Unknown rejection interface (Phase 1.7.3).

Keeps Version 2 (ml/rejection.py + backend FastAPI) completely unmodified while supporting
V3 sparse multi-feature pipelines, normalized text-space familiarity estimation, SHA-256
verification, bounded batching, and safe structured outputs.
"""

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
from scipy.sparse import csr_matrix, hstack
from sklearn.preprocessing import normalize

from ml.config import DOCUMENT_CLASSES, MODELS_DIR, UNKNOWN_CLASS
from ml.rejection import DEFAULT_TEXT_QUALITY_REQUIREMENTS, check_inference_text_quality

V3_CONFIG_VERSION = "1.7.3"
_MASK_TOKENS: frozenset[str] = frozenset({"email", "phone", "ssn", "iban", "card", "pan"})


@dataclass
class V3TextSimilarityIndex:
    """Training-only L2-normalized sparse text-feature index (excludes heterogeneous numeric scalars)."""

    classes: list[str]
    train_matrix: csr_matrix
    class_row_indices: dict[str, np.ndarray]
    centroids: np.ndarray
    word_vocabulary: frozenset[str]
    text_transformer_names: tuple[str, ...]


@dataclass(frozen=True)
class V3RejectionConfig:
    """Frozen SHA-256-verified rejection policy for Version 3 candidate predictor."""

    config_version: str
    model_version: str
    canonical_classes: list[str]
    unknown_label: str
    selected_candidate: str
    selected_probability_method: str
    pipeline_artifact: str
    pipeline_sha256: str
    similarity_reference_artifact: str
    similarity_reference_sha256: str
    dataset_fingerprint: str
    train_partition_fingerprint: str
    dev_partition_fingerprint: str
    fresh_eval_manifest_fingerprint: str
    strategy_name: str
    max_prob_threshold: float
    margin_threshold: float
    margin_rejection_enabled: bool
    soft_prob_threshold: float
    soft_margin_threshold: float
    similarity_mode: str
    min_max_train_similarity: float
    min_centroid_similarity: float
    min_vocab_coverage: float
    soft_vocab_coverage_threshold: float
    review_confidence_threshold: float
    text_quality_requirements: dict[str, Any]
    rejection_rules: list[str]
    frozen_at_utc: str
    config_sha256: str = ""


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def compute_v3_config_sha256(cfg: V3RejectionConfig) -> str:
    payload = asdict(cfg)
    payload.pop("config_sha256", None)
    payload.pop("frozen_at_utc", None)
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()


def _unwrap_base_pipeline(model: Any) -> Any:
    return getattr(model, "base_pipeline", model)


def _extract_word_vocab_from_model(model: Any) -> frozenset[str]:
    base = _unwrap_base_pipeline(model)
    feat = base.named_steps["tfidf"]
    if hasattr(feat, "vocabulary_"):
        return frozenset(feat.vocabulary_.keys())
    if hasattr(feat, "transformer_list"):
        for name, sub in feat.transformer_list:
            if name == "word" and hasattr(sub, "vocabulary_"):
                return frozenset(sub.vocabulary_.keys())
    return frozenset()


def extract_normalized_text_matrix(
    model: Any,
    texts: list[str],
    text_subtransformers: tuple[str, ...] = ("word", "char"),
) -> csr_matrix:
    """Project texts strictly onto documented sparse text sub-transformers (never raw/scaled scalars)."""
    base = _unwrap_base_pipeline(model)
    feat = base.named_steps["tfidf"]

    if not hasattr(feat, "transformer_list"):
        return csr_matrix(normalize(feat.transform(texts), norm="l2", copy=True))

    blocks: list[csr_matrix] = []
    weights = getattr(feat, "transformer_weights", None) or {}
    for name, sub in feat.transformer_list:
        if name in text_subtransformers:
            mat = csr_matrix(sub.transform(texts))
            w = float(weights.get(name, 1.0))
            if w != 1.0:
                mat = mat * w
            blocks.append(mat)
    if not blocks:
        # Fallback to word/first block cleanly
        first = feat.transformer_list[0][1]
        return csr_matrix(normalize(first.transform(texts), norm="l2", copy=True))

    combined = blocks[0] if len(blocks) == 1 else csr_matrix(hstack(blocks, format="csr"))
    return csr_matrix(normalize(combined, norm="l2", copy=True))


def compute_v3_vocab_coverage(text: str, word_vocab: frozenset[str]) -> float:
    if not text or not word_vocab:
        return 0.0
    tokens = [
        tok
        for tok in re.findall(r"[a-z0-9]{2,}", text.lower())
        if tok not in _MASK_TOKENS
    ]
    if not tokens:
        return 0.0
    hits = sum(1 for tok in tokens if tok in word_vocab)
    return round(hits / len(tokens), 6)


def build_v3_similarity_index(
    model: Any,
    train_records: list[dict[str, str]],
    text_transformer_names: tuple[str, ...] = ("word", "char"),
) -> V3TextSimilarityIndex:
    """Build normalized text-space familiarity index strictly from supervised training records."""
    texts = [r["cleaned_text"] for r in train_records]
    labels = [r["label"] for r in train_records]
    base = _unwrap_base_pipeline(model)
    classes = [str(c) for c in getattr(model, "classes_", getattr(base.named_steps["clf"], "classes_", DOCUMENT_CLASSES))]

    train_mat = extract_normalized_text_matrix(model, texts, text_subtransformers=text_transformer_names)
    cls_rows: dict[str, np.ndarray] = {}
    centroids_list: list[np.ndarray] = []

    for cls in classes:
        idx = np.array([i for i, y in enumerate(labels) if y == cls], dtype=int)
        cls_rows[cls] = idx
        if len(idx) > 0:
            cent = np.asarray(train_mat[idx].mean(axis=0)).ravel()
            norm = float(np.linalg.norm(cent))
            centroids_list.append(cent / norm if norm > 0.0 else cent)
        else:
            centroids_list.append(np.zeros(train_mat.shape[1], dtype=np.float64))

    return V3TextSimilarityIndex(
        classes=classes,
        train_matrix=train_mat,
        class_row_indices=cls_rows,
        centroids=np.vstack(centroids_list),
        word_vocabulary=_extract_word_vocab_from_model(model),
        text_transformer_names=text_transformer_names,
    )


def compute_v3_familiarity_scores(
    model: Any,
    texts: list[str],
    pred_classes: list[str],
    sim_index: V3TextSimilarityIndex,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (pred_centroid_sim, pred_max_train_sim, global_max_train_sim) in normalized text space."""
    if not texts:
        empty = np.empty((0,), dtype=np.float64)
        return empty, empty, empty

    q_mat = extract_normalized_text_matrix(model, texts, text_subtransformers=sim_index.text_transformer_names)
    cent_sims_all = np.asarray(q_mat @ sim_index.centroids.T, dtype=np.float64)
    cls_to_idx = {c: i for i, c in enumerate(sim_index.classes)}
    tr_sims_all = np.asarray((q_mat @ sim_index.train_matrix.T).toarray(), dtype=np.float64)

    cent_out = np.zeros(len(texts), dtype=np.float64)
    pred_max_out = np.zeros(len(texts), dtype=np.float64)
    global_max_out = np.max(tr_sims_all, axis=1) if tr_sims_all.shape[1] > 0 else np.zeros(len(texts))

    for i, cls in enumerate(pred_classes):
        cent_out[i] = float(cent_sims_all[i, cls_to_idx[cls]])
        rows = sim_index.class_row_indices.get(cls)
        if rows is not None and len(rows) > 0:
            pred_max_out[i] = float(np.max(tr_sims_all[i, rows]))
    return cent_out, pred_max_out, global_max_out


def build_frozen_v3_rejection_config(**kwargs: Any) -> V3RejectionConfig:
    base = V3RejectionConfig(
        config_version=V3_CONFIG_VERSION,
        model_version="v3",
        canonical_classes=list(DOCUMENT_CLASSES),
        unknown_label=UNKNOWN_CLASS,
        frozen_at_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        text_quality_requirements=dict(DEFAULT_TEXT_QUALITY_REQUIREMENTS),
        **kwargs,
    )
    return V3RejectionConfig(**{**asdict(base), "config_sha256": compute_v3_config_sha256(base)})


def save_v3_rejection_config(cfg: V3RejectionConfig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(asdict(cfg), indent=2), encoding="utf-8")


def load_v3_rejection_config(path: Path) -> V3RejectionConfig:
    if not path.is_file():
        raise FileNotFoundError(f"Missing V3 rejection configuration: {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    cfg = V3RejectionConfig(**data)
    if tuple(cfg.canonical_classes) != DOCUMENT_CLASSES:
        raise ValueError(f"Canonical class mismatch in {path}")
    if cfg.unknown_label != UNKNOWN_CLASS:
        raise ValueError(f"Unknown label mismatch in {path}")
    expected = compute_v3_config_sha256(cfg)
    if cfg.config_sha256 != expected:
        raise ValueError(f"V3RejectionConfig SHA-256 mismatch: expected {expected}, got {cfg.config_sha256}")
    return cfg


def load_verified_v3_predictor(artifact_dir: Path = MODELS_DIR / "v3") -> dict[str, Any]:
    """Load and SHA-256-verify locally saved Version 3 model artifacts."""
    cfg = load_v3_rejection_config(artifact_dir / "rejection_config.json")

    pipe_path = artifact_dir / cfg.pipeline_artifact
    if not pipe_path.is_file():
        raise FileNotFoundError(f"Missing V3 pipeline artifact: {pipe_path}")
    if _sha256_file(pipe_path) != cfg.pipeline_sha256:
        raise ValueError(f"V3 pipeline SHA-256 mismatch for {pipe_path}")

    sim_path = artifact_dir / cfg.similarity_reference_artifact
    if not sim_path.is_file():
        raise FileNotFoundError(f"Missing V3 similarity index: {sim_path}")
    if _sha256_file(sim_path) != cfg.similarity_reference_sha256:
        raise ValueError(f"V3 similarity index SHA-256 mismatch for {sim_path}")

    model = joblib.load(pipe_path)
    sim_index: V3TextSimilarityIndex = joblib.load(sim_path)

    # Precompute load-time transposed CSR submatrices per class and dense normalized centroids_T
    # purely in memory so SHA-256-verified saved artifacts remain untouched.
    class_train_T = {
        cls: csr_matrix(sim_index.train_matrix[rows].T).tocsr()
        for cls, rows in sim_index.class_row_indices.items()
        if len(rows) > 0
    }
    centroids_T = np.ascontiguousarray(sim_index.centroids.T, dtype=np.float64)

    return {
        "config": cfg,
        "model": model,
        "similarity_index": sim_index,
        "artifact_dir": artifact_dir,
        "_class_train_T": class_train_T,
        "_centroids_T": centroids_T,
    }


def _predict_probs_from_features(model: Any, feat_mat: csr_matrix) -> np.ndarray:
    """Compute exact calibrated probabilities directly from a pre-transformed sparse feature matrix."""
    if hasattr(model, "calibrators") and hasattr(model, "base_pipeline"):
        clf = model.base_pipeline.named_steps["clf"]
        scores = np.asarray(clf.decision_function(feat_mat), dtype=np.float64)
        if scores.ndim == 1:
            scores = np.column_stack([-scores, scores])
        probs = np.empty_like(scores, dtype=np.float64)
        for idx, cal in enumerate(model.calibrators):
            probs[:, idx] = cal.predict_proba(scores[:, [idx]])[:, 1]
        row_sums = probs.sum(axis=1, keepdims=True)
        uniform = np.full((1, len(model.classes_)), 1.0 / len(model.classes_), dtype=np.float64)
        return np.where(row_sums > 0.0, probs / np.where(row_sums > 0.0, row_sums, 1.0), uniform)

    if hasattr(model, "temperature") and hasattr(model, "base_pipeline"):
        from ml.calibrate import _stable_softmax

        clf = model.base_pipeline.named_steps["clf"]
        scores = np.asarray(clf.decision_function(feat_mat), dtype=np.float64)
        if scores.ndim == 1:
            scores = np.column_stack([-scores, scores])
        return _stable_softmax(scores / float(model.temperature))

    clf = getattr(model, "named_steps", {}).get("clf")
    if clf is not None:
        return np.asarray(clf.predict_proba(feat_mat), dtype=np.float64)
    raise ValueError("Unsupported V3 model wrapper for precomputed feature inference.")


def _text_feature_slice_for_similarity(
    model: Any,
    feat_mat: csr_matrix,
    vtexts: list[str],
    text_subtransformers: tuple[str, ...],
) -> csr_matrix:
    """Reuse already-transformed sparse TF-IDF columns when the FeatureUnion consists purely of text blocks."""
    base = _unwrap_base_pipeline(model)
    feat = base.named_steps["tfidf"]
    if not hasattr(feat, "transformer_list"):
        return csr_matrix(normalize(feat_mat, norm="l2", copy=True))
    union_names = tuple(name for name, _ in feat.transformer_list)
    if union_names == text_subtransformers:
        return csr_matrix(normalize(feat_mat, norm="l2", copy=True))
    return extract_normalized_text_matrix(model, vtexts, text_subtransformers=text_subtransformers)


def apply_v3_rejection_decision(
    *,
    max_p: float,
    margin: float,
    cent_sim: float,
    pred_max_sim: float,
    vocab_cov: float,
    cfg: V3RejectionConfig,
) -> list[str]:
    """Evaluate frozen V3 rejection rules and return list of triggered rejection reason codes."""
    reasons: list[str] = []
    if max_p < cfg.max_prob_threshold:
        reasons.append("below_confidence_threshold")
    if cfg.margin_rejection_enabled and margin < cfg.margin_threshold:
        reasons.append("below_margin_threshold")

    if cfg.similarity_mode == "consensus_with_prob":
        if max_p < cfg.soft_prob_threshold and pred_max_sim < cfg.min_max_train_similarity:
            reasons.append("low_confidence_and_low_training_similarity")
    elif cfg.similarity_mode == "class_familiarity_consensus":
        weak_fam = (pred_max_sim < cfg.min_max_train_similarity) or (cent_sim < cfg.min_centroid_similarity)
        if max_p < cfg.soft_prob_threshold and weak_fam:
            reasons.append("low_confidence_and_low_class_familiarity")
        if cfg.min_vocab_coverage > 0.0 and vocab_cov < cfg.min_vocab_coverage:
            reasons.append("below_vocabulary_coverage_floor")
    elif cfg.similarity_mode == "four_signal_consensus":
        weak_flags = [
            max_p < cfg.soft_prob_threshold,
            margin < cfg.soft_margin_threshold,
            (pred_max_sim < cfg.min_max_train_similarity) or (cent_sim < cfg.min_centroid_similarity),
            vocab_cov < cfg.soft_vocab_coverage_threshold,
        ]
        if sum(1 for f in weak_flags if f) >= 2:
            reasons.append("multi_signal_consensus_rejection")

    return reasons


def predict_v3_batch(
    predictor_bundle: dict[str, Any],
    texts: list[str],
    *,
    max_batch_size: int = 32,
    logger: Any = None,
) -> list[dict[str, Any]]:
    """Run bounded Version 3 inference with quality gates, familiarity checks, and Unknown rejection.

    Never logs raw document text.
    """
    if not isinstance(texts, list):
        raise ValueError("Expected `texts` to be a list of strings.")
    if len(texts) > max_batch_size:
        raise ValueError(f"Batch size {len(texts)} exceeds maximum allowed {max_batch_size}.")
    if not texts:
        return []

    t0 = time.perf_counter()
    cfg: V3RejectionConfig = predictor_bundle["config"]
    model = predictor_bundle["model"]
    sim_index: V3TextSimilarityIndex = predictor_bundle["similarity_index"]
    base = _unwrap_base_pipeline(model)
    classes = [str(c) for c in getattr(model, "classes_", cfg.canonical_classes)]

    quality_reasons = [check_inference_text_quality(t, cfg.text_quality_requirements) for t in texts]
    valid_idx = [i for i, r in enumerate(quality_reasons) if r is None]

    probs_map: dict[int, np.ndarray] = {}
    nnz_map: dict[int, int] = {}
    cent_map: dict[int, float] = {}
    pmax_map: dict[int, float] = {}
    vcov_map: dict[int, float] = {}

    if valid_idx:
        vtexts = [texts[i] for i in valid_idx]
        feat_step = base.named_steps["tfidf"]
        feat_mat = csr_matrix(feat_step.transform(vtexts))
        text_feats = _text_feature_slice_for_similarity(
            model, feat_mat, vtexts, sim_index.text_transformer_names
        )
        valid_probs = _predict_probs_from_features(model, feat_mat)
        valid_preds = [classes[int(np.argmax(valid_probs[k]))] for k in range(len(vtexts))]

        centroids_T = predictor_bundle.get("_centroids_T")
        if centroids_T is None:
            centroids_T = sim_index.centroids.T
        class_train_T = predictor_bundle.get("_class_train_T")
        if class_train_T is None:
            class_train_T = {
                cls: csr_matrix(sim_index.train_matrix[rows].T).tocsr()
                for cls, rows in sim_index.class_row_indices.items()
                if len(rows) > 0
            }

        cent_sims_all = np.asarray(text_feats @ centroids_T, dtype=np.float64)
        cls_to_idx = {c: idx for idx, c in enumerate(sim_index.classes)}

        for k, orig_i in enumerate(valid_idx):
            nnz_map[orig_i] = int(text_feats[k].nnz)
            probs_map[orig_i] = valid_probs[k]
            pred_cls = valid_preds[k]
            cent_map[orig_i] = float(cent_sims_all[k, cls_to_idx[pred_cls]])
            cls_T = class_train_T.get(pred_cls)
            if cls_T is not None:
                dots = np.asarray((text_feats[k] @ cls_T).toarray(), dtype=np.float64)
                pmax_map[orig_i] = float(np.max(dots))
            else:
                pmax_map[orig_i] = 0.0
            vcov_map[orig_i] = compute_v3_vocab_coverage(vtexts[k], sim_index.word_vocabulary)

    min_nnz = int(cfg.text_quality_requirements.get("tfidf_min_nonzero_features", 1))
    total_ms = (time.perf_counter() - t0) * 1000.0
    per_doc_ms = round(total_ms / max(1, len(texts)), 2)

    results: list[dict[str, Any]] = []
    for i in range(len(texts)):
        qr = quality_reasons[i]
        if qr is not None:
            results.append(
                {
                    "predicted_label": cfg.unknown_label,
                    "candidate_known_class": None,
                    "calibrated_confidence": 0.0,
                    "probability_margin": 0.0,
                    "document_familiarity": {"centroid_similarity": 0.0, "max_train_similarity": 0.0},
                    "vocabulary_coverage": 0.0,
                    "accepted": False,
                    "rejection_reasons": [qr],
                    "manual_review_recommended": True,
                    "review_status": "Unknown or unsupported document",
                    "model_version": cfg.model_version,
                    "processing_time_ms": per_doc_ms,
                    "confidence_disclaimer": "Model confidence is an estimated baseline score, not a guarantee of correctness or supported-category membership.",
                    "probabilities": {c: 0.0 for c in cfg.canonical_classes},
                }
            )
            continue

        if nnz_map[i] < min_nnz:
            results.append(
                {
                    "predicted_label": cfg.unknown_label,
                    "candidate_known_class": None,
                    "calibrated_confidence": 0.0,
                    "probability_margin": 0.0,
                    "document_familiarity": {"centroid_similarity": 0.0, "max_train_similarity": 0.0},
                    "vocabulary_coverage": vcov_map[i],
                    "accepted": False,
                    "rejection_reasons": ["no_usable_tfidf_features"],
                    "manual_review_recommended": True,
                    "review_status": "Unknown or unsupported document",
                    "model_version": cfg.model_version,
                    "processing_time_ms": per_doc_ms,
                    "confidence_disclaimer": "Model confidence is an estimated baseline score, not a guarantee of correctness or supported-category membership.",
                    "probabilities": {c: 0.0 for c in cfg.canonical_classes},
                }
            )
            continue

        pv = probs_map[i]
        order = np.argsort(pv)[::-1]
        top_i, sec_i = int(order[0]), int(order[1]) if len(order) > 1 else int(order[0])
        max_p = float(pv[top_i])
        sec_p = float(pv[sec_i]) if len(order) > 1 else 0.0
        margin = max_p - sec_p
        cand_cls = classes[top_i]
        cent_s = cent_map[i]
        pmax_s = pmax_map[i]
        vcov = vcov_map[i]

        reasons = apply_v3_rejection_decision(
            max_p=max_p,
            margin=margin,
            cent_sim=cent_s,
            pred_max_sim=pmax_s,
            vocab_cov=vcov,
            cfg=cfg,
        )
        accepted = len(reasons) == 0
        manual_review = bool((not accepted) or max_p < cfg.review_confidence_threshold)
        rev_status = (
            "Unknown or unsupported document"
            if not accepted
            else ("Manual review recommended" if manual_review else "Classification suggested")
        )

        results.append(
            {
                "predicted_label": cand_cls if accepted else cfg.unknown_label,
                "candidate_known_class": cand_cls,
                "calibrated_confidence": round(max_p, 6),
                "probability_margin": round(margin, 6),
                "document_familiarity": {
                    "centroid_similarity": round(cent_s, 6),
                    "max_train_similarity": round(pmax_s, 6),
                },
                "vocabulary_coverage": vcov,
                "accepted": accepted,
                "rejection_reasons": reasons,
                "manual_review_recommended": manual_review,
                "review_status": rev_status,
                "model_version": cfg.model_version,
                "processing_time_ms": per_doc_ms,
                "confidence_disclaimer": "Model confidence is an estimated baseline score, not a guarantee of correctness or supported-category membership.",
                "probabilities": {c: round(float(pv[classes.index(c)]), 6) for c in cfg.canonical_classes},
            }
        )

    if logger is not None:
        logger.info(
            "predict_v3_batch completed: count=%d accepted=%d rejected=%d model_version=%s elapsed_ms=%.2f",
            len(results),
            sum(1 for r in results if r["accepted"]),
            sum(1 for r in results if not r["accepted"]),
            cfg.model_version,
            total_ms,
        )
    return results


def predict_v3(
    predictor_bundle: dict[str, Any],
    text: str,
    *,
    logger: Any = None,
) -> dict[str, Any]:
    """Single-document Version 3 prediction wrapper."""
    if not isinstance(text, str):
        raise ValueError("Input `text` must be a string.")
    return predict_v3_batch(predictor_bundle, [text], max_batch_size=1, logger=logger)[0]
