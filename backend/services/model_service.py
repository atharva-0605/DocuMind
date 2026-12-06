"""Verified model artifact loading, integrity checking, and Tesseract readiness service."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import pytesseract

from backend.config import Settings
from ml.config import DOCUMENT_CLASSES, UNKNOWN_CLASS
from ml.predict_v3 import load_verified_v3_predictor
from ml.rejection import load_verified_predictor


class ModelService:
    """Manages one-time startup loading and verification of the active DocuSafe ML model."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.predictor_bundle: dict[str, Any] | None = None
        self.active_manifest: dict[str, Any] = {}
        self.reliability_meta: dict[str, Any] = {}
        self.model_loaded: bool = False
        self.integrity_verified: bool = False
        self.ocr_available: bool = False
        self.startup_error: str | None = None
        self.model_load_time_ms: float | None = None

    def check_ocr_availability(self) -> bool:
        """Verify Tesseract executable and English (`eng`) traineddata availability."""
        try:
            if self.settings.tesseract_cmd:
                pytesseract.pytesseract.tesseract_cmd = self.settings.tesseract_cmd
            pytesseract.get_tesseract_version()
            langs = pytesseract.get_languages(config="")
            self.ocr_available = "eng" in langs
        except Exception:
            self.ocr_available = False
        return self.ocr_available

    def load_active_model(self) -> None:
        """Load and verify the active predictor (Version 2 or Version 3) once during startup.

        Never silently falls back to Version 1 or another unverified model if verification fails.
        """
        t0 = time.perf_counter()
        self.predictor_bundle = None
        self.reliability_meta = {}
        self.model_loaded = False
        self.integrity_verified = False
        self.startup_error = None

        self.check_ocr_availability()

        models_dir = self.settings.models_dir.resolve()
        manifest_path = models_dir / "active_model.json"
        if not manifest_path.is_file():
            self.startup_error = "Active model manifest is missing."
            self.model_load_time_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            return

        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            self.active_manifest = manifest
            active_ver = str(manifest.get("active_model_version", ""))
            if active_ver not in ("v2", "v3"):
                self.startup_error = (
                    f"Active model version '{active_ver or 'unset'}' is not permitted; "
                    f"expected '{self.settings.expected_active_version}'."
                )
                return
            if active_ver != self.settings.expected_active_version:
                self.startup_error = (
                    f"Expected active model version '{self.settings.expected_active_version}', "
                    f"found '{active_ver or 'unset'}'."
                )
                return

            rel_art = str(manifest.get("artifact_dir", "")).strip()
            if not rel_art:
                self.startup_error = "Active model manifest does not specify an artifact directory."
                return

            art_path = Path(rel_art)
            if len(art_path.parts) >= 2 and art_path.parts[0] == "models":
                candidate_dir = (models_dir / Path(*art_path.parts[1:])).resolve()
            else:
                candidate_dir = (models_dir.parent / art_path).resolve()
            if not (candidate_dir == models_dir or models_dir in candidate_dir.parents):
                self.startup_error = "Configured artifact directory falls outside models root."
                return

            if active_ver == "v2":
                bundle = load_verified_predictor(candidate_dir)
            else:
                bundle = load_verified_v3_predictor(candidate_dir)
            cfg = bundle["config"]
            model = bundle["model"]

            # Optional manifest-level SHA-256 verification for config / pipeline / similarity
            if manifest.get("config_sha256") and cfg.config_sha256 != manifest["config_sha256"]:
                self.startup_error = "Manifest config_sha256 does not match verified rejection configuration."
                return
            if manifest.get("pipeline_sha256") and cfg.pipeline_sha256 != manifest["pipeline_sha256"]:
                self.startup_error = "Manifest pipeline_sha256 does not match verified configuration."
                return
            if (
                manifest.get("similarity_reference_sha256")
                and cfg.similarity_reference_sha256 != manifest["similarity_reference_sha256"]
            ):
                self.startup_error = "Manifest similarity_reference_sha256 does not match verified configuration."
                return

            if cfg.model_version != active_ver:
                self.startup_error = "Rejection configuration version does not match active manifest."
                return
            if tuple(cfg.canonical_classes) != DOCUMENT_CLASSES:
                self.startup_error = "Loaded configuration class list mismatches canonical classes."
                return
            classes = [str(c) for c in getattr(model, "classes_", [])]
            if set(classes) != set(DOCUMENT_CLASSES):
                self.startup_error = "Loaded classifier classes do not match canonical document classes."
                return
            base_model = getattr(model, "base_pipeline", model)
            if not hasattr(model, "predict_proba") or "tfidf" not in getattr(base_model, "named_steps", {}):
                self.startup_error = "Loaded pipeline is missing required TF-IDF or predict_proba interface."
                return

            for meta_name in ("reliability_results.json", "v3_development_results.json", "candidate_manifest.json"):
                meta_path = candidate_dir / meta_name
                if meta_path.is_file():
                    self.reliability_meta[meta_name] = json.loads(meta_path.read_text(encoding="utf-8"))

            final_eval_path = models_dir / "final_evaluation" / "fresh_evaluation_results.json"
            if final_eval_path.is_file():
                self.reliability_meta["final_fresh_eval"] = json.loads(
                    final_eval_path.read_text(encoding="utf-8")
                )

            self.predictor_bundle = bundle
            self.model_loaded = True
            self.integrity_verified = True
        except FileNotFoundError:
            self.startup_error = "Required active model artifacts could not be found."
        except ValueError as exc:
            self.startup_error = f"Model verification failed: {exc}"
        except Exception:
            self.startup_error = "Unexpected failure while loading and verifying active model artifacts."
        finally:
            self.model_load_time_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    @property
    def is_ready(self) -> bool:
        return self.model_loaded and self.integrity_verified and self.ocr_available

    def get_readiness_status(self) -> dict[str, Any]:
        reason = self.startup_error
        if reason is None and not self.ocr_available:
            reason = "Tesseract OCR with English ('eng') language pack is unavailable."
        return {
            "ready": self.is_ready,
            "model_loaded": self.model_loaded,
            "model_integrity_verified": self.integrity_verified,
            "ocr_available": self.ocr_available,
            "classification_service_ready": self.is_ready,
            "active_model_version": (
                self.predictor_bundle["config"].model_version
                if self.predictor_bundle is not None
                else None
            ),
            "reason": reason,
        }

    def get_model_info(self) -> dict[str, Any]:
        """Return safe public metadata read dynamically from verified config and evaluation JSON."""
        if not self.model_loaded or not self.integrity_verified or self.predictor_bundle is None:
            raise RuntimeError(self.startup_error or "Model artifacts are not loaded or verified.")
        cfg = self.predictor_bundle["config"]
        active_ver = str(cfg.model_version)

        if active_ver == "v3":
            fresh_avail = "final_fresh_eval" in self.reliability_meta
            thresholds: dict[str, float | bool] = {
                "max_prob_threshold": cfg.max_prob_threshold,
                "margin_threshold": cfg.margin_threshold,
                "margin_rejection_enabled": cfg.margin_rejection_enabled,
                "soft_prob_threshold": cfg.soft_prob_threshold,
                "soft_margin_threshold": cfg.soft_margin_threshold,
                "min_max_train_similarity": cfg.min_max_train_similarity,
                "min_centroid_similarity": cfg.min_centroid_similarity,
                "min_vocab_coverage": cfg.min_vocab_coverage,
                "soft_vocab_coverage_threshold": cfg.soft_vocab_coverage_threshold,
                "review_confidence_threshold": cfg.review_confidence_threshold,
            }
            algorithm = f"LinearSVC ({cfg.selected_candidate}, C=0.5, balanced class weights)"
            feature_method = "Word TF-IDF (1,2-grams, 25k) + Char_WB TF-IDF (3,5-grams, 25k) + 21 structural scalars"
            limitations = [
                "Version 3 is an experimental candidate with improved fresh unseen-source open-set accuracy (90.84%) and Unknown rejection (79.66%).",
                "Failed Gate #8 on historical synthetic test_synthetic (50.00% vs V2 86.02%) due to domain shift on unseen degraded drew-ipp invoices.",
                "Moderate false acceptance persists on visually/textually tabular Unknown documents (20.34% fresh Unknown FA; 22.86% on bank statements).",
                "Estimated model confidence does not guarantee correctness or document authenticity.",
                "Public redistribution of model and similarity artifacts requires separate dataset license and privacy review.",
            ]
        else:
            rel_meta = self.reliability_meta.get("reliability_results.json", {})
            fresh_check = rel_meta.get("fresh_independent_evaluation_check", {})
            fresh_avail = bool(fresh_check.get("fresh_independent_evaluation_available", False))
            thresholds = {
                "max_prob_threshold": cfg.max_prob_threshold,
                "margin_threshold": cfg.margin_threshold,
                "margin_rejection_enabled": cfg.margin_rejection_enabled,
                "soft_prob_threshold": cfg.soft_prob_threshold,
                "min_max_train_similarity": cfg.min_max_train_similarity,
                "review_confidence_threshold": cfg.review_confidence_threshold,
            }
            algorithm = "Logistic Regression (L2, C=1.0, balanced class weights)"
            feature_method = "Word-level TF-IDF (1,2-grams, max_features=20000, sublinear_tf=True)"
            limitations = [
                "Genuine Invoice training and evaluation coverage is unavailable in V2 (Invoice relies on synthetic data).",
                "Resume training in V2 remains synthetic/placeholder-based; only 7 genuine resumes were evaluated historically.",
                "Mean source-held-out accuracy is 61.15% across V2 cross-source splits; Stage 1.7.4 fresh evaluation measured 51.15% open-set accuracy on unseen V3 sources.",
                "Unknown rejection is 58.82% on historical test (41.18% false acceptance) and 42.37% on fresh unseen Unknown sources.",
                "Version 2 failed fresh real-world domain shift tests relative to Version 3 but was retained as default after V3 regressed on degraded historical synthetic invoices.",
                "Estimated model confidence does not guarantee correctness or document authenticity.",
                "Public redistribution of model and similarity artifacts requires separate dataset license and privacy review.",
            ]

        return {
            "active_model_version": active_ver,
            "algorithm": algorithm,
            "supported_document_classes": list(cfg.canonical_classes),
            "unknown_outcome_label": UNKNOWN_CLASS,
            "feature_extraction_method": feature_method,
            "calibration_method": cfg.selected_probability_method,
            "rejection_strategy": cfg.strategy_name,
            "rejection_thresholds": thresholds,
            "supported_file_formats": ["pdf", "png", "jpg", "jpeg", "tiff"],
            "fresh_independent_evaluation_available": fresh_avail,
            "model_limitations": limitations,
            "public_deployment_notice": (
                "Local development classifier only; authentication, HTTPS, rate limiting, and legal review "
                "are required before any public exposure."
            ),
        }
