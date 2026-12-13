"""Stage 3, Phase 3.4 unified semantic fallback and privacy-aware document analysis workflow.

Orchestrates existing DocuSafe AI services without duplicating logic or re-running
expensive local inference across explicit review checkpoints:
  1. Document ingestion & layout-aware text extraction (reuses Phase 2.8 backend extractor)
  2. Stage 1 classical ML classification (active V2 TF-IDF + calibrated LinearSVC)
  3. Stage 2 DistilBERT + document-aware hybrid PII detection & masking (runs once)
  4. Phase 3.1 privacy sanitization & Checkpoint A base-payload authorization pause/resume
  5. Conditional Gemini semantic fallback (bypassed when Stage 1 accepts unless forced)
  6. Explicit category selection / confirmation before structured extraction
  7. Phase 3.2 structured extraction -> Phase 3.3 deterministic validation
  8. Phase 3.3 derived summary payload prep & Checkpoint B re-authorization pause/resume
  9. Phase 3.3 Gemini summarization (partial-result safe on denial or Gemini outage)

Transient state stays in bounded process memory only (no database, no disk persistence,
no raw text/PII in logs or default responses, and production_approved always False).
"""

from __future__ import annotations

import logging
import os
import secrets
import tempfile
import time
from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Literal, Mapping

from pydantic import BaseModel, Field, field_validator

from backend.config import Settings
from backend.services.document_service import _extract_from_temp_file_sync
from ml.config import DOCUMENT_CLASSES, MODELS_DIR, UNKNOWN_CLASS
from ml.genai.classifier import SemanticClassificationService, SemanticFallbackResult
from ml.genai.client import GeminiStructuredClient
from ml.genai.config import disable_external_tracing_env
from ml.genai.extractor import DocumentExtractionResponse, DocumentExtractionService
from ml.genai.privacy import (
    ExternalTransmissionAuthorization,
    PreparedExternalText,
    PrivacyAuthorizationError,
    authorize_external_payload,
    compute_payload_sha256,
    prepare_text_for_external_genai,
    sanitize_external_references,
    verify_transmission_authorization,
)
from ml.genai.summarizer import (
    DocumentSummaryResponse,
    DocumentSummaryService,
    PreparedSummaryPayload,
    authorize_summary_payload,
    prepare_summary_payload,
)
from ml.genai.validator import DocumentValidationResponse, DocumentValidationService
from ml.pii.hybrid import DOCUMENT_AWARE_PII_CONFIG, predict_pii_neural
from ml.pii.masking import (
    CachedPIIBundle,
    MaskingMode,
    get_cached_pii_model,
    mask_sensitive_text,
)
from ml.preprocess import clean_and_mask_text
from ml.rejection import load_verified_predictor, predict_documents

_logger = logging.getLogger("docusafe.genai.workflow")

SUPPORTED_DOCUMENT_TYPES: frozenset[str] = frozenset(DOCUMENT_CLASSES)
DEFAULT_SESSION_TTL_SECONDS = 900.0


class WorkflowSessionExpiredError(KeyError):
    """Raised when a transient workflow session exists no longer because its TTL elapsed."""


class InvalidWorkflowTransitionError(ValueError):
    """Raised when a workflow action is attempted from an incompatible state."""

WorkflowStatusLiteral = Literal[
    "awaiting_privacy_review",
    "awaiting_classification_confirmation",
    "awaiting_summary_authorization",
    "completed",
    "partial_success",
    "unsupported_document",
    "failed",
]

WorkflowStepLiteral = Literal[
    "document_ingestion",
    "stage1_classification",
    "stage2_pii_masking",
    "checkpoint_a_privacy_review",
    "semantic_fallback",
    "classification_confirmation",
    "structured_extraction",
    "deterministic_validation",
    "checkpoint_b_summary_authorization",
    "summarization",
    "finished",
]

ClassificationSourceLiteral = Literal[
    "stage1_ml_accepted",
    "gemini_semantic_fallback",
    "explicit_caller_selection",
    "unresolved_unknown",
]


class WorkflowStage1Classification(BaseModel):
    """Sanitized summary of local Stage 1 classical ML classification."""

    final_label: str
    candidate_known_class: str | None = None
    estimated_confidence: float
    confidence_is_calibrated: bool = False
    confidence_disclaimer: str
    probability_margin: float
    accepted: bool
    rejected: bool
    rejection_reasons: list[str] = Field(default_factory=list)
    manual_review_recommended: bool
    model_version: str
    structural_conflict_detected: bool = False
    conflicting_evidence: list[str] = Field(default_factory=list)
    structural_advisory_note: str | None = None
    structural_assessment: dict[str, Any] | None = None


class WorkflowSemanticClassification(BaseModel):
    """Sanitized summary of conditional Gemini semantic fallback output."""

    semantic_fallback_triggered: bool
    semantic_fallback_used: bool
    result_source: str
    suggested_label: str
    reasoning: str
    supporting_evidence: list[str] = Field(default_factory=list)
    ambiguity_detected: bool = False
    manual_review_required: bool = True
    model_name: str | None = None
    blocker_reason: str | None = None


class WorkflowPIIMaskingResult(BaseModel):
    """Privacy-safe Stage 2 PII detection/masking summary without raw entity text."""

    mode: str
    detection_mode: str
    total_detected_entities: int
    total_masked_entities: int
    entity_counts_by_category: dict[str, int] = Field(default_factory=dict)
    supplemental_indian_pii_counts: dict[str, int] = Field(default_factory=dict)
    uncertain_detections: int
    review_required: bool
    review_reasons: list[str] = Field(default_factory=list)
    processing_time_ms: float
    disclaimer: str


class WorkflowPrivacyReviewStatus(BaseModel):
    """Status of Checkpoint A (base document) and Checkpoint B (derived summary) gates."""

    base_payload_sha256: str
    base_payload_authorized: bool = False
    derived_payload_sha256: str | None = None
    derived_payload_authorized: bool = False
    stage2_masked_count: int = 0
    external_reference_masked_count: int = 0
    caller_masked_count: int = 0
    external_reference_counts_by_type: dict[str, int] = Field(default_factory=dict)
    unresolved_fields: list[str] = Field(default_factory=list)
    blocking_privacy_concerns: list[str] = Field(default_factory=list)
    privacy_warnings: list[str] = Field(default_factory=list)
    review_required: bool = True


class WorkflowProcessingTimes(BaseModel):
    """Per-stage latency breakdown in milliseconds across workflow turns."""

    extraction_ms: float = 0.0
    stage1_ms: float = 0.0
    stage2_ms: float = 0.0
    privacy_prep_ms: float = 0.0
    semantic_fallback_ms: float = 0.0
    structured_extraction_ms: float = 0.0
    validation_ms: float = 0.0
    summary_prep_ms: float = 0.0
    summarization_ms: float = 0.0
    total_ms: float = 0.0


class DocumentAnalysisResponse(BaseModel):
    """Unified, privacy-safe output payload for all Stage 3 Phase 3.4 workflow turns."""

    request_id: str
    workflow_status: WorkflowStatusLiteral
    current_step: WorkflowStepLiteral
    original_classification: WorkflowStage1Classification | None = None
    semantic_classification: WorkflowSemanticClassification | None = None
    selected_document_type: str = UNKNOWN_CLASS
    classification_source: ClassificationSourceLiteral = "unresolved_unknown"
    pii_masking_result: WorkflowPIIMaskingResult | None = None
    privacy_review_status: WorkflowPrivacyReviewStatus | None = None
    structured_extraction: DocumentExtractionResponse | None = None
    validation_result: DocumentValidationResponse | None = None
    document_summary: DocumentSummaryResponse | None = None
    completed_steps: list[str] = Field(default_factory=list)
    pending_actions: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    processing_times: WorkflowProcessingTimes = Field(default_factory=WorkflowProcessingTimes)
    manual_review_required: bool = True
    production_approved: bool = False

    @field_validator("production_approved")
    @classmethod
    def _enforce_not_production_approved(cls, v: bool) -> bool:
        if v:
            raise ValueError("production_approved must remain False.")
        return False


@dataclass
class WorkflowState:
    """Transient in-memory workflow context for pause/resume without disk or DB persistence."""

    request_id: str
    workflow_status: WorkflowStatusLiteral = "awaiting_privacy_review"
    current_step: WorkflowStepLiteral = "checkpoint_a_privacy_review"
    original_classification: WorkflowStage1Classification | None = None
    stage1_raw: dict[str, Any] | None = field(default=None, repr=False)
    semantic_fallback: SemanticFallbackResult | None = field(default=None, repr=False)
    selected_document_type: str = UNKNOWN_CLASS
    classification_source: ClassificationSourceLiteral = "unresolved_unknown"
    pii_masking_result: WorkflowPIIMaskingResult | None = None
    prepared_external: PreparedExternalText | None = field(default=None, repr=False)
    checkpoint_a_auth: ExternalTransmissionAuthorization | None = field(default=None, repr=False)
    authorized_base_text: str | None = field(default=None, repr=False)
    structured_extraction: DocumentExtractionResponse | None = None
    validation_result: DocumentValidationResponse | None = None
    prepared_summary: PreparedSummaryPayload | None = field(default=None, repr=False)
    checkpoint_b_auth: ExternalTransmissionAuthorization | None = field(default=None, repr=False)
    document_summary: DocumentSummaryResponse | None = None
    completed_steps: list[str] = field(default_factory=list)
    pending_actions: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    times: WorkflowProcessingTimes = field(default_factory=WorkflowProcessingTimes)
    caller_redactions: tuple[str, ...] = ()
    created_at_monotonic: float = field(default_factory=time.monotonic)
    expires_at_monotonic: float = field(default_factory=lambda: time.monotonic() + DEFAULT_SESSION_TTL_SECONDS)


def _append_unique(target: list[str], items: Sequence[str]) -> None:
    for item in items:
        s = str(item).strip()
        if s and s not in target:
            target.append(s)


def _detect_format_from_name(filename: str) -> str:
    ext = Path(filename).suffix.lstrip(".").lower()
    if ext in {"pdf", "txt", "png", "jpg", "jpeg", "tiff", "tif", "bmp", "webp"}:
        return ext
    raise ValueError(f"Unsupported document extension {ext!r} for file {filename!r}.")


def _is_genai_unavailable_blocker(blocker_reason: str | None) -> bool:
    if not blocker_reason:
        return False
    low = blocker_reason.lower()
    if "insufficient_supporting_evidence" in low:
        return False
    return any(
        tok in low
        for tok in (
            "disabled",
            "genai_enabled",
            "api key",
            "unavailable",
            "failed",
            "timed out",
            "rate",
            "quota",
            "exhausted",
            "configuration",
            "connection",
            "not found",
            "401",
            "403",
            "404",
            "429",
            "500",
            "502",
            "503",
            "504",
            "langchain-google-genai",
        )
    )


class DocumentAnalysisService:
    """Reusable Stage 3 end-to-end orchestration service across Classification, PII, and GenAI."""

    def __init__(
        self,
        *,
        stage1_bundle: dict[str, Any] | None = None,
        pii_bundle: CachedPIIBundle | None = None,
        genai_client: GeminiStructuredClient | None = None,
        settings: Settings | None = None,
        max_transient_sessions: int | None = None,
        session_ttl_seconds: float | None = None,
    ) -> None:
        disable_external_tracing_env()
        self.settings = settings or Settings()
        self._stage1_bundle = stage1_bundle
        self._pii_bundle = pii_bundle
        self._genai_client = genai_client
        cap = max_transient_sessions if max_transient_sessions is not None else self.settings.max_analysis_sessions
        ttl = session_ttl_seconds if session_ttl_seconds is not None else self.settings.analysis_session_ttl_seconds
        self._max_transient_sessions = max(1, min(int(cap), 32))
        self._session_ttl_seconds = max(0.01, float(ttl))
        self._sessions: OrderedDict[str, WorkflowState] = OrderedDict()
        self._expired_ids: OrderedDict[str, None] = OrderedDict()
        self._validator = DocumentValidationService()

    def _get_stage1_bundle(self) -> dict[str, Any]:
        if self._stage1_bundle is None:
            model_dir = Path(self.settings.models_dir) / self.settings.expected_active_version
            if not model_dir.is_dir():
                model_dir = MODELS_DIR / "v2"
            self._stage1_bundle = load_verified_predictor(model_dir)
        return self._stage1_bundle

    def _get_pii_bundle(self) -> CachedPIIBundle:
        if self._pii_bundle is None:
            model_dir_str = str(self.settings.pii_model_dir) if self.settings.pii_model_dir else None
            self._pii_bundle = get_cached_pii_model(
                model_dir=model_dir_str,
                cpu_threads=self.settings.pii_cpu_threads,
            )
        return self._pii_bundle

    def _get_genai_client(self) -> GeminiStructuredClient:
        if self._genai_client is None:
            return GeminiStructuredClient()
        return self._genai_client

    def _mark_expired(self, sid: str) -> None:
        self._expired_ids[sid] = None
        while len(self._expired_ids) > 64:
            self._expired_ids.popitem(last=False)

    def prune_expired_sessions(self) -> int:
        """Evict all expired transient workflow sessions and return count removed."""
        now = time.monotonic()
        expired_ids = [k for k, st in self._sessions.items() if st.expires_at_monotonic <= now]
        for k in expired_ids:
            self._sessions.pop(k, None)
            self._mark_expired(k)
        return len(expired_ids)

    @property
    def active_session_count(self) -> int:
        """Return count of live non-expired transient sessions."""
        self.prune_expired_sessions()
        return len(self._sessions)

    def _store_session(self, state: WorkflowState) -> None:
        self.prune_expired_sessions()
        if state.request_id in self._sessions:
            self._sessions.move_to_end(state.request_id)
        self._sessions[state.request_id] = state
        # Prefer evicting terminal sessions before active awaiting_* sessions so live HITL workflows persist cleanly
        terminal_statuses = {
            "completed",
            "completed_with_warnings",
            "partial_success",
            "rejected",
            "cancelled",
            "failed",
            "unsupported_document",
        }
        while len(self._sessions) > self._max_transient_sessions:
            victim_key = next(
                (
                    k
                    for k, st in self._sessions.items()
                    if k != state.request_id and st.workflow_status in terminal_statuses
                ),
                None,
            )
            if victim_key is not None:
                self._sessions.pop(victim_key, None)
            else:
                self._sessions.popitem(last=False)

    def _resolve_state(self, state_or_id: WorkflowState | str) -> WorkflowState:
        if isinstance(state_or_id, WorkflowState):
            if state_or_id.expires_at_monotonic <= time.monotonic():
                self._sessions.pop(state_or_id.request_id, None)
                self._mark_expired(state_or_id.request_id)
                raise WorkflowSessionExpiredError(
                    f"Transient workflow session {state_or_id.request_id!r} has expired."
                )
            return state_or_id
        sid = str(state_or_id)
        st = self._sessions.get(sid)
        if st is None:
            if sid in self._expired_ids:
                raise WorkflowSessionExpiredError(f"Transient workflow session {sid!r} has expired.")
            raise KeyError(f"Transient workflow session {sid!r} not found or already evicted.")
        if st.expires_at_monotonic <= time.monotonic():
            self._sessions.pop(sid, None)
            self._mark_expired(sid)
            raise WorkflowSessionExpiredError(f"Transient workflow session {sid!r} has expired.")
        return st

    def discard_session(self, request_id: str) -> bool:
        """Drop transient workflow state from memory, returning True if it existed."""
        self.prune_expired_sessions()
        sid = str(request_id)
        self._expired_ids.pop(sid, None)
        return self._sessions.pop(sid, None) is not None

    def discard_all_sessions(self) -> int:
        """Release all transient workflow sessions on shutdown or cleanup."""
        cnt = len(self._sessions)
        self._sessions.clear()
        self._expired_ids.clear()
        return cnt

    def get_review_payload(self, state_or_id: WorkflowState | str, *, checkpoint: Literal["A", "B"] = "A") -> str:
        """Return only the sanitized Checkpoint A or Checkpoint B text awaiting reviewer sign-off."""
        state = self._resolve_state(state_or_id)
        if checkpoint == "A":
            if state.prepared_external is None:
                raise ValueError("Checkpoint A sanitized payload is not prepared.")
            return state.prepared_external.sanitized_text
        if checkpoint == "B":
            if state.prepared_summary is None:
                raise ValueError("Checkpoint B derived summary payload is not prepared.")
            return state.prepared_summary.combined_payload_text
        raise ValueError(f"Unsupported checkpoint {checkpoint!r}; expected 'A' or 'B'.")

    def _extract_input_text(
        self,
        *,
        raw_text: str | None,
        file_path: Path | str | None,
        file_bytes: bytes | None,
        filename: str | None,
    ) -> tuple[str, str, list[str]]:
        provided = sum(x is not None for x in (raw_text, file_path, file_bytes))
        if provided != 1:
            raise ValueError("Provide exactly one input source: raw_text, file_path, or file_bytes.")

        if raw_text is not None:
            if not isinstance(raw_text, str) or not raw_text.strip():
                raise ValueError("raw_text must be a non-empty string.")
            if len(raw_text) > self.settings.max_extracted_text_chars:
                raise ValueError("Input text exceeds configured maximum character limit.")
            return raw_text, clean_and_mask_text(raw_text), []

        if file_path is not None:
            p = Path(file_path)
            if not p.is_file():
                raise FileNotFoundError(f"Input file not found: {p}")
            fmt = _detect_format_from_name(p.name)
            extracted = _extract_from_temp_file_sync(p, fmt, p.name, self.settings)
            return (
                extracted.raw_text or extracted.cleaned_text,
                extracted.cleaned_text,
                list(extracted.extraction_quality_flags),
            )

        assert file_bytes is not None
        if not filename:
            raise ValueError("filename is required when supplying file_bytes.")
        fmt = _detect_format_from_name(filename)
        fd, tmp_name = tempfile.mkstemp(suffix=f".{fmt}", prefix="docusafe_wf_")
        tmp_path = Path(tmp_name)
        try:
            with os.fdopen(fd, "wb") as handle:
                handle.write(file_bytes)
            extracted = _extract_from_temp_file_sync(tmp_path, fmt, filename, self.settings)
            return (
                extracted.raw_text or extracted.cleaned_text,
                extracted.cleaned_text,
                list(extracted.extraction_quality_flags),
            )
        finally:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass

    def _build_response(self, state: WorkflowState) -> DocumentAnalysisResponse:
        sem_summary: WorkflowSemanticClassification | None = None
        if state.semantic_fallback is not None:
            sf = state.semantic_fallback
            sem_summary = WorkflowSemanticClassification(
                semantic_fallback_triggered=sf.semantic_fallback_triggered,
                semantic_fallback_used=sf.semantic_fallback_used,
                result_source=sf.result_source,
                suggested_label=sf.suggested_label,
                reasoning=sf.reasoning,
                supporting_evidence=list(sf.supporting_evidence),
                ambiguity_detected=sf.ambiguity_detected,
                manual_review_required=sf.manual_review_required,
                model_name=sf.model_name,
                blocker_reason=sf.blocker_reason,
            )

        privacy_status: WorkflowPrivacyReviewStatus | None = None
        if state.prepared_external is not None:
            pe = state.prepared_external
            ps = state.prepared_summary
            privacy_status = WorkflowPrivacyReviewStatus(
                base_payload_sha256=pe.payload_sha256,
                base_payload_authorized=bool(
                    state.checkpoint_a_auth is not None and state.checkpoint_a_auth.authorized
                ),
                derived_payload_sha256=ps.payload_sha256 if ps is not None else None,
                derived_payload_authorized=bool(
                    state.checkpoint_b_auth is not None and state.checkpoint_b_auth.authorized
                ),
                stage2_masked_count=pe.stage2_masked_count,
                external_reference_masked_count=pe.external_reference_masked_count,
                caller_masked_count=pe.caller_masked_count,
                external_reference_counts_by_type=dict(pe.external_reference_counts_by_type),
                unresolved_fields=list(pe.unresolved_fields),
                blocking_privacy_concerns=list(pe.blocking_privacy_concerns)
                + (list(ps.blocking_privacy_concerns) if ps is not None else []),
                privacy_warnings=list(pe.privacy_warnings),
                review_required=True,
            )

        t = state.times
        t_total = round(
            t.extraction_ms
            + t.stage1_ms
            + t.stage2_ms
            + t.privacy_prep_ms
            + t.semantic_fallback_ms
            + t.structured_extraction_ms
            + t.validation_ms
            + t.summary_prep_ms
            + t.summarization_ms,
            3,
        )
        times_out = t.model_copy(update={"total_ms": t_total})

        return DocumentAnalysisResponse(
            request_id=state.request_id,
            workflow_status=state.workflow_status,
            current_step=state.current_step,
            original_classification=state.original_classification,
            semantic_classification=sem_summary,
            selected_document_type=state.selected_document_type,
            classification_source=state.classification_source,
            pii_masking_result=state.pii_masking_result,
            privacy_review_status=privacy_status,
            structured_extraction=state.structured_extraction,
            validation_result=state.validation_result,
            document_summary=state.document_summary,
            completed_steps=list(state.completed_steps),
            pending_actions=list(state.pending_actions),
            warnings=list(state.warnings),
            processing_times=times_out,
            manual_review_required=True,
            production_approved=False,
        )

    def get_session_expires_in_seconds(self, state_or_id: WorkflowState | str) -> float:
        """Return remaining TTL in seconds for an active workflow session."""
        state = self._resolve_state(state_or_id)
        return max(0.0, round(state.expires_at_monotonic - time.monotonic(), 2))

    def start_analysis(
        self,
        raw_text: str | None = None,
        *,
        file_path: Path | str | None = None,
        file_bytes: bytes | None = None,
        filename: str | None = None,
        precomputed_cleaned_text: str | None = None,
        extraction_quality_flags: Sequence[str] | None = None,
        extraction_time_ms: float | None = None,
        masking_mode: MaskingMode = "entity_replacement",
        mask_dates: bool = False,
        mask_institution_names: bool = False,
        caller_redactions: Sequence[str] | None = None,
        extra_review_reasons: Sequence[str] | None = None,
        skip_stage2_model: bool = False,
    ) -> DocumentAnalysisResponse:
        """Execute Steps 1-4 locally (Extraction, Stage 1, Stage 2, Privacy Prep) and pause at Checkpoint A."""
        req_id = f"wf_{secrets.token_urlsafe(24)}"
        now_mono = time.monotonic()
        state = WorkflowState(
            request_id=req_id,
            caller_redactions=tuple(caller_redactions or ()),
            created_at_monotonic=now_mono,
            expires_at_monotonic=now_mono + self._session_ttl_seconds,
        )

        # Step 1: Document ingestion / text extraction (reuse pre-extracted backend text if supplied)
        t_ext0 = time.perf_counter()
        if raw_text is not None and precomputed_cleaned_text is not None:
            raw_doc_text = raw_text
            cleaned_doc_text = precomputed_cleaned_text
            quality_flags = list(extraction_quality_flags or ())
            state.times.extraction_ms = round(float(extraction_time_ms or 0.0), 3)
        else:
            raw_doc_text, cleaned_doc_text, quality_flags = self._extract_input_text(
                raw_text=raw_text,
                file_path=file_path,
                file_bytes=file_bytes,
                filename=filename,
            )
            state.times.extraction_ms = round((time.perf_counter() - t_ext0) * 1000.0, 3)
        state.completed_steps.append("document_ingestion")
        _append_unique(state.warnings, [f"extraction_flag:{flag}" for flag in quality_flags])

        # Step 2: Stage 1 classical ML classification (always recorded cleanly)
        t_s1 = time.perf_counter()
        s1_bundle = self._get_stage1_bundle()
        s1_pred = predict_documents(s1_bundle, [cleaned_doc_text], logger=_logger)[0]
        state.times.stage1_ms = round((time.perf_counter() - t_s1) * 1000.0, 3)
        state.stage1_raw = dict(s1_pred)
        state.original_classification = WorkflowStage1Classification(
            final_label=str(s1_pred["final_label"]),
            candidate_known_class=(
                str(s1_pred["candidate_known_class"])
                if s1_pred.get("candidate_known_class") is not None
                else None
            ),
            estimated_confidence=float(s1_pred["estimated_confidence"]),
            confidence_is_calibrated=bool(s1_pred.get("confidence_is_calibrated", False)),
            confidence_disclaimer=str(s1_pred["confidence_disclaimer"]),
            probability_margin=float(s1_pred["probability_margin"]),
            accepted=bool(s1_pred["accepted"]),
            rejected=bool(s1_pred["rejected"]),
            rejection_reasons=[str(r) for r in s1_pred.get("rejection_reasons", [])],
            manual_review_recommended=bool(s1_pred.get("manual_review_recommended", True)),
            model_version=str(s1_pred["model_version"]),
            structural_conflict_detected=bool(s1_pred.get("structural_conflict_detected", False)),
            conflicting_evidence=[str(r) for r in s1_pred.get("conflicting_evidence", [])],
            structural_advisory_note=s1_pred.get("structural_advisory_note"),
            structural_assessment=s1_pred.get("structural_assessment"),
        )
        if (
            state.original_classification.accepted
            and state.original_classification.final_label in SUPPORTED_DOCUMENT_TYPES
            and not state.original_classification.structural_conflict_detected
        ):
            state.selected_document_type = state.original_classification.final_label
            state.classification_source = "stage1_ml_accepted"
        else:
            state.selected_document_type = UNKNOWN_CLASS
            state.classification_source = "unresolved_unknown"
        state.completed_steps.append("stage1_classification")

        # Step 3: Stage 2 DistilBERT + hybrid PII masking (DistilBERT forward pass executed at most ONCE!)
        t_s2 = time.perf_counter()
        pii_bundle: CachedPIIBundle | None = None
        precomputed_spans: list[dict[str, Any]] | None = None
        if not skip_stage2_model:
            pii_bundle = self._get_pii_bundle()
            precomputed_spans = predict_pii_neural(
                raw_doc_text,
                model=pii_bundle.model,
                tokenizer=pii_bundle.tokenizer,
            )

        s2_res = mask_sensitive_text(
            raw_doc_text,
            mode=masking_mode,
            include_indian_pii=True,
            preserve_subtype_placeholders=True,
            model=pii_bundle.model if pii_bundle is not None else None,
            tokenizer=pii_bundle.tokenizer if pii_bundle is not None else None,
            precomputed_neural_spans=precomputed_spans,
            hybrid_config=DOCUMENT_AWARE_PII_CONFIG,
            skip_automated_detection=skip_stage2_model,
            extra_review_reasons=extra_review_reasons,
        )
        state.times.stage2_ms = round((time.perf_counter() - t_s2) * 1000.0, 3)
        state.pii_masking_result = WorkflowPIIMaskingResult(
            mode=str(s2_res["mode"]),
            detection_mode=str(s2_res["detection_mode"]),
            total_detected_entities=int(s2_res["total_detected_entities"]),
            total_masked_entities=int(s2_res["total_masked_entities"]),
            entity_counts_by_category=dict(s2_res["entity_counts_by_category"]),
            supplemental_indian_pii_counts=dict(s2_res["supplemental_indian_pii_counts"]),
            uncertain_detections=int(s2_res["uncertain_detections"]),
            review_required=bool(s2_res["review_required"]),
            review_reasons=[str(r) for r in s2_res.get("review_reasons", [])],
            processing_time_ms=float(s2_res["processing_time_ms"]),
            disclaimer=str(s2_res["disclaimer"]),
        )
        state.completed_steps.append("stage2_pii_masking")

        # Step 4: Phase 3.1 privacy sanitization & Checkpoint A pause (reusing precomputed_spans!)
        t_priv = time.perf_counter()
        prepared = prepare_text_for_external_genai(
            raw_doc_text,
            model=pii_bundle.model if pii_bundle is not None else None,
            tokenizer=pii_bundle.tokenizer if pii_bundle is not None else None,
            precomputed_neural_spans=precomputed_spans,
            skip_stage2_model=skip_stage2_model,
            mask_dates=mask_dates,
            mask_institution_names=mask_institution_names,
            caller_redactions=caller_redactions,
        )
        state.times.privacy_prep_ms = round((time.perf_counter() - t_priv) * 1000.0, 3)
        state.prepared_external = prepared
        # Raw text is dropped at the end of start_analysis; only sanitized payload remains transiently.
        del raw_doc_text
        _append_unique(state.warnings, prepared.privacy_warnings)

        state.workflow_status = "awaiting_privacy_review"
        state.current_step = "checkpoint_a_privacy_review"
        state.pending_actions = ["review_and_authorize_base_payload_checkpoint_a"]
        self._store_session(state)
        _logger.info(
            "Workflow initialized request_id=%s stage1=%s accepted=%s masked=%d",
            state.request_id,
            state.original_classification.final_label,
            state.original_classification.accepted,
            state.pii_masking_result.total_masked_entities,
        )
        return self._build_response(state)

    def _run_extraction_and_validation(self, state: WorkflowState) -> DocumentAnalysisResponse:
        """Execute Step 8-10: Extraction -> Deterministic Validation -> Checkpoint B prep."""
        assert state.prepared_external is not None
        assert state.checkpoint_a_auth is not None
        assert state.authorized_base_text is not None

        client = self._get_genai_client()
        cls_payload: SemanticFallbackResult | dict[str, Any] | None
        override: str | None = None
        if state.classification_source == "explicit_caller_selection":
            override = state.selected_document_type
            cls_payload = state.semantic_fallback or state.stage1_raw
        elif state.semantic_fallback is not None:
            cls_payload = state.semantic_fallback
        else:
            cls_payload = {
                "stage1_predicted_label": state.original_classification.final_label if state.original_classification else UNKNOWN_CLASS,
                "stage1_accepted": bool(state.original_classification and state.original_classification.accepted),
                "result_source": state.classification_source,
                "suggested_label": state.selected_document_type,
            }

        t_ext = time.perf_counter()
        extractor = DocumentExtractionService(client)
        extraction_res = extractor.extract_structured(
            classification_result=cls_payload,
            sanitized_text=state.authorized_base_text,
            authorization=state.checkpoint_a_auth,
            document_type_override=override,
        )
        state.times.structured_extraction_ms = round((time.perf_counter() - t_ext) * 1000.0, 3)
        state.structured_extraction = extraction_res
        _append_unique(state.warnings, extraction_res.extraction_warnings)

        if extraction_res.extraction_status in (
            "failed_unavailable",
            "failed_timeout",
            "failed_invalid_output",
            "rejected_unsupported_evidence",
        ):
            if extraction_res.blocker_reason:
                _append_unique(state.warnings, [f"extraction_blocker:{extraction_res.blocker_reason}"])
            state.workflow_status = "partial_success"
            state.current_step = "finished"
            state.pending_actions = []
            self._store_session(state)
            return self._build_response(state)

        state.completed_steps.append("structured_extraction")

        # Step 9: Deterministic Python validation (no Gemini calls)
        t_val = time.perf_counter()
        validation_res = self._validator.validate(
            extraction_res,
            authorized_text=state.authorized_base_text,
        )
        state.times.validation_ms = round((time.perf_counter() - t_val) * 1000.0, 3)
        state.validation_result = validation_res
        state.completed_steps.append("deterministic_validation")

        # Step 10: Derived summary payload preparation & Checkpoint B pause (NEVER reuse Checkpoint A!)
        t_sp = time.perf_counter()
        prep_summary = prepare_summary_payload(
            prepared_input=state.prepared_external,
            extraction=extraction_res,
            validation=validation_res,
            caller_redactions=state.caller_redactions,
        )
        state.times.summary_prep_ms = round((time.perf_counter() - t_sp) * 1000.0, 3)
        state.prepared_summary = prep_summary
        state.checkpoint_b_auth = None
        _append_unique(state.warnings, prep_summary.privacy_warnings)

        state.workflow_status = "awaiting_summary_authorization"
        state.current_step = "checkpoint_b_summary_authorization"
        state.pending_actions = ["review_and_authorize_derived_summary_payload_checkpoint_b"]
        self._store_session(state)
        return self._build_response(state)

    def apply_additional_redactions(
        self,
        state_or_id: WorkflowState | str,
        *,
        caller_redactions: Sequence[str],
    ) -> tuple[DocumentAnalysisResponse, bool]:
        """Apply caller literal redactions to the active checkpoint payload; require fresh review if changed."""
        state = self._resolve_state(state_or_id)
        cleaned_reds = tuple(str(r) for r in caller_redactions if str(r).strip())
        if not cleaned_reds:
            return self._build_response(state), False

        if state.workflow_status == "awaiting_privacy_review":
            if state.prepared_external is None:
                raise InvalidWorkflowTransitionError("Checkpoint A sanitized payload is not prepared.")
            updated_text, _, new_caller_hits = sanitize_external_references(
                state.prepared_external.sanitized_text,
                mask_dates=False,
                mask_institution_names=False,
                caller_redactions=cleaned_reds,
            )
            new_sha = compute_payload_sha256(updated_text)
            if new_sha == state.prepared_external.payload_sha256:
                return self._build_response(state), False

            state.caller_redactions = tuple(dict.fromkeys([*state.caller_redactions, *cleaned_reds]))
            state.prepared_external = replace(
                state.prepared_external,
                sanitized_text=updated_text,
                payload_sha256=new_sha,
                caller_masked_count=state.prepared_external.caller_masked_count + new_caller_hits,
            )
            state.checkpoint_a_auth = None
            state.authorized_base_text = None
            _append_unique(
                state.warnings,
                ["Additional caller redactions altered Checkpoint A payload; fresh review and authorization required."],
            )
            self._store_session(state)
            return self._build_response(state), True

        if state.workflow_status == "awaiting_summary_authorization":
            if state.prepared_summary is None:
                raise InvalidWorkflowTransitionError("Checkpoint B summary payload is not prepared.")
            updated_sum, _, _ = sanitize_external_references(
                state.prepared_summary.combined_payload_text,
                mask_dates=False,
                mask_institution_names=False,
                caller_redactions=cleaned_reds,
            )
            new_sha = compute_payload_sha256(updated_sum)
            if new_sha == state.prepared_summary.payload_sha256:
                return self._build_response(state), False

            state.caller_redactions = tuple(dict.fromkeys([*state.caller_redactions, *cleaned_reds]))
            state.prepared_summary = state.prepared_summary.model_copy(
                update={
                    "combined_payload_text": updated_sum,
                    "payload_sha256": new_sha,
                }
            )
            state.checkpoint_b_auth = None
            _append_unique(
                state.warnings,
                ["Additional caller redactions altered Checkpoint B summary payload; fresh review and authorization required."],
            )
            self._store_session(state)
            return self._build_response(state), True

        raise InvalidWorkflowTransitionError(
            f"Additional redactions cannot be applied while workflow_status={state.workflow_status!r}."
        )

    def decline_privacy_authorization(
        self,
        state_or_id: WorkflowState | str,
        *,
        reason: str = "Checkpoint A base-document authorization rejected by reviewer; no data sent to Gemini.",
    ) -> DocumentAnalysisResponse:
        """Preserve local Stage 1 & Stage 2 results cleanly when Checkpoint A authorization is rejected."""
        state = self._resolve_state(state_or_id)
        if state.workflow_status != "awaiting_privacy_review":
            raise InvalidWorkflowTransitionError(
                f"Cannot reject Checkpoint A while workflow_status={state.workflow_status!r}."
            )
        state.checkpoint_a_auth = ExternalTransmissionAuthorization(
            authorized=False,
            payload_sha256=state.prepared_external.payload_sha256 if state.prepared_external else "",
            reviewed_text="",
            reviewer_confirmed=False,
            warnings_acknowledged=False,
        )
        state.authorized_base_text = None
        state.workflow_status = "partial_success"
        state.current_step = "finished"
        state.pending_actions = []
        _append_unique(state.warnings, [reason])
        self._store_session(state)
        return self._build_response(state)

    def resume_after_privacy_authorization(
        self,
        state_or_id: WorkflowState | str,
        *,
        reviewed_text: str | None = None,
        reviewer_confirmed: bool = False,
        authorization: ExternalTransmissionAuthorization | None = None,
        unresolved_resolved_by_reviewer: bool = False,
        manual_document_type: str | None = None,
        force_semantic_review: bool = False,
        confirm_semantic_suggestion: bool = False,
    ) -> DocumentAnalysisResponse:
        """Verify Checkpoint A authorization, resolve category (with bypass/fallback), extract & validate."""
        state = self._resolve_state(state_or_id)
        if state.workflow_status != "awaiting_privacy_review":
            raise InvalidWorkflowTransitionError(
                f"Checkpoint A resume is invalid while workflow_status={state.workflow_status!r}."
            )
        if state.prepared_external is None or state.stage1_raw is None:
            raise ValueError("Workflow state missing Checkpoint A preparation or Stage 1 results.")

        if manual_document_type is not None and manual_document_type not in SUPPORTED_DOCUMENT_TYPES:
            raise ValueError(
                f"manual_document_type must be one of {sorted(SUPPORTED_DOCUMENT_TYPES)}, got {manual_document_type!r}."
            )

        outbound_text = reviewed_text if reviewed_text is not None else state.prepared_external.sanitized_text
        if authorization is not None:
            verify_transmission_authorization(outbound_text, authorization)
            auth_a = authorization
        else:
            auth_a = authorize_external_payload(
                state.prepared_external,
                reviewed_text=reviewed_text,
                reviewer_confirmed=reviewer_confirmed,
                unresolved_resolved_by_reviewer=unresolved_resolved_by_reviewer,
            )
            verify_transmission_authorization(outbound_text, auth_a)

        state.checkpoint_a_auth = auth_a
        state.authorized_base_text = outbound_text
        if "checkpoint_a_privacy_review" not in state.completed_steps:
            state.completed_steps.append("checkpoint_a_privacy_review")

        # Classification resolution policy
        if manual_document_type is not None:
            state.selected_document_type = manual_document_type
            state.classification_source = "explicit_caller_selection"
            if "semantic_fallback" not in state.completed_steps:
                state.completed_steps.append("classification_confirmation")
            return self._run_extraction_and_validation(state)

        s1_accepted = bool(state.original_classification and state.original_classification.accepted)
        s1_label = state.original_classification.final_label if state.original_classification else UNKNOWN_CLASS

        if s1_accepted and s1_label in SUPPORTED_DOCUMENT_TYPES and not force_semantic_review:
            # Bypass Gemini semantic fallback strictly when Stage 1 accepted a known class
            sem_res = SemanticClassificationService(self._get_genai_client()).classify_with_fallback(
                stage1_result=state.stage1_raw,
                prepared_input=state.prepared_external,
                sanitized_text=outbound_text,
                authorization=auth_a,
                force_semantic_review=False,
            )
            state.semantic_fallback = sem_res
            state.selected_document_type = s1_label
            state.classification_source = "stage1_ml_accepted"
            state.completed_steps.append("semantic_fallback")
            return self._run_extraction_and_validation(state)

        # Conditional Gemini semantic fallback on Unknown/rejected or forced review
        t_sem = time.perf_counter()
        sem_res = SemanticClassificationService(self._get_genai_client()).classify_with_fallback(
            stage1_result=state.stage1_raw,
            prepared_input=state.prepared_external,
            sanitized_text=outbound_text,
            authorization=auth_a,
            force_semantic_review=force_semantic_review,
        )
        state.times.semantic_fallback_ms = round((time.perf_counter() - t_sem) * 1000.0, 3)
        state.semantic_fallback = sem_res
        state.completed_steps.append("semantic_fallback")

        if _is_genai_unavailable_blocker(sem_res.blocker_reason):
            _append_unique(state.warnings, [f"semantic_fallback_unavailable:{sem_res.blocker_reason}"])
            if s1_accepted and s1_label in SUPPORTED_DOCUMENT_TYPES:
                state.selected_document_type = s1_label
                state.classification_source = "stage1_ml_accepted"
            else:
                state.selected_document_type = UNKNOWN_CLASS
                state.classification_source = "unresolved_unknown"
            state.workflow_status = "partial_success"
            state.current_step = "finished"
            state.pending_actions = []
            self._store_session(state)
            return self._build_response(state)

        if sem_res.suggested_label == UNKNOWN_CLASS or sem_res.suggested_label not in SUPPORTED_DOCUMENT_TYPES:
            state.selected_document_type = UNKNOWN_CLASS
            state.classification_source = "unresolved_unknown"
            state.workflow_status = "unsupported_document"
            state.current_step = "finished"
            state.pending_actions = []
            _append_unique(
                state.warnings,
                ["Document classification resolved to Unknown; structured extraction, validation, and summarization skipped."],
            )
            self._store_session(state)
            return self._build_response(state)

        # Semantic fallback suggested a known category: require explicit confirmation/selection!
        if not confirm_semantic_suggestion:
            state.selected_document_type = UNKNOWN_CLASS
            state.classification_source = "unresolved_unknown"
            state.workflow_status = "awaiting_classification_confirmation"
            state.current_step = "classification_confirmation"
            state.pending_actions = [f"confirm_suggested_category:{sem_res.suggested_label}"]
            self._store_session(state)
            return self._build_response(state)

        state.selected_document_type = sem_res.suggested_label
        state.classification_source = "gemini_semantic_fallback"
        state.completed_steps.append("classification_confirmation")
        return self._run_extraction_and_validation(state)

    def confirm_classification(
        self,
        state_or_id: WorkflowState | str,
        *,
        confirm_suggested_label: bool = True,
        manual_document_type: str | None = None,
    ) -> DocumentAnalysisResponse:
        """Confirm Gemini semantic suggestion or supply explicit category without re-running local ML/fallback."""
        state = self._resolve_state(state_or_id)
        if state.workflow_status != "awaiting_classification_confirmation":
            raise InvalidWorkflowTransitionError(
                f"Classification confirmation is invalid while workflow_status={state.workflow_status!r}."
            )
        if state.checkpoint_a_auth is None or not state.checkpoint_a_auth.authorized:
            raise PrivacyAuthorizationError("Checkpoint A must be authorized before confirming classification.")

        if manual_document_type is not None:
            if manual_document_type == UNKNOWN_CLASS:
                state.selected_document_type = UNKNOWN_CLASS
                state.classification_source = "unresolved_unknown"
                state.workflow_status = "unsupported_document"
                state.current_step = "finished"
                state.pending_actions = []
                self._store_session(state)
                return self._build_response(state)
            if manual_document_type not in SUPPORTED_DOCUMENT_TYPES:
                raise ValueError(
                    f"manual_document_type must be one of {sorted(SUPPORTED_DOCUMENT_TYPES)} or 'Unknown', got {manual_document_type!r}."
                )
            state.selected_document_type = manual_document_type
            state.classification_source = "explicit_caller_selection"
            state.completed_steps.append("classification_confirmation")
            return self._run_extraction_and_validation(state)

        if not confirm_suggested_label:
            state.selected_document_type = UNKNOWN_CLASS
            state.classification_source = "unresolved_unknown"
            state.workflow_status = "unsupported_document"
            state.current_step = "finished"
            state.pending_actions = []
            _append_unique(
                state.warnings,
                ["Caller declined semantic classification suggestion; retained Unknown and skipped extraction."],
            )
            self._store_session(state)
            return self._build_response(state)

        if state.semantic_fallback is None or state.semantic_fallback.suggested_label not in SUPPORTED_DOCUMENT_TYPES:
            raise ValueError("No valid Gemini semantic classification suggestion available to confirm.")

        state.selected_document_type = state.semantic_fallback.suggested_label
        state.classification_source = "gemini_semantic_fallback"
        state.completed_steps.append("classification_confirmation")
        return self._run_extraction_and_validation(state)

    def resume_for_summary(
        self,
        state_or_id: WorkflowState | str,
        *,
        reviewed_payload_text: str | None = None,
        reviewer_confirmed: bool = False,
        authorization: ExternalTransmissionAuthorization | None = None,
    ) -> DocumentAnalysisResponse:
        """Verify fresh Checkpoint B authorization bound to derived summary SHA-256 and run summarization."""
        state = self._resolve_state(state_or_id)
        if state.workflow_status != "awaiting_summary_authorization":
            raise InvalidWorkflowTransitionError(
                f"Checkpoint B summary resume is invalid while workflow_status={state.workflow_status!r}."
            )
        if state.prepared_summary is None or state.validation_result is None:
            raise ValueError("Cannot summarize before structured extraction and validation complete.")

        outbound_summary = (
            reviewed_payload_text
            if reviewed_payload_text is not None
            else state.prepared_summary.combined_payload_text
        )

        # Reject Checkpoint A reuse even if caller passes it here because payload SHA-256 differs
        if state.checkpoint_a_auth is not None and compute_payload_sha256(outbound_summary) == state.checkpoint_a_auth.payload_sha256:
            raise PrivacyAuthorizationError(
                "Checkpoint A base-document authorization cannot be reused for derived summary payload."
            )

        if authorization is not None:
            verify_transmission_authorization(outbound_summary, authorization)
            auth_b = authorization
        else:
            auth_b = authorize_summary_payload(
                state.prepared_summary,
                reviewed_payload_text=reviewed_payload_text,
                reviewer_confirmed=reviewer_confirmed,
            )
            verify_transmission_authorization(outbound_summary, auth_b)

        state.checkpoint_b_auth = auth_b
        state.completed_steps.append("checkpoint_b_summary_authorization")

        t_sum = time.perf_counter()
        summarizer = DocumentSummaryService(self._get_genai_client())
        summary_res = summarizer.summarize(
            prepared_summary=state.prepared_summary,
            validation=state.validation_result,
            authorization=auth_b,
            reviewed_payload_text=outbound_summary,
        )
        state.times.summarization_ms = round((time.perf_counter() - t_sum) * 1000.0, 3)
        state.document_summary = summary_res
        _append_unique(state.warnings, summary_res.warnings)

        if summary_res.summarization_status == "completed":
            state.completed_steps.append("summarization")
            state.workflow_status = "completed"
        else:
            if summary_res.blocker_reason:
                _append_unique(state.warnings, [f"summarization_blocker:{summary_res.blocker_reason}"])
            state.workflow_status = "partial_success"

        state.current_step = "finished"
        state.pending_actions = []
        self._store_session(state)
        _logger.info(
            "Workflow finished request_id=%s status=%s doc_type=%s",
            state.request_id,
            state.workflow_status,
            state.selected_document_type,
        )
        return self._build_response(state)

    def decline_summary_authorization(
        self,
        state_or_id: WorkflowState | str,
        *,
        reason: str = "Checkpoint B derived summary authorization denied by reviewer.",
    ) -> DocumentAnalysisResponse:
        """Preserve extraction and deterministic validation cleanly when Checkpoint B is denied."""
        state = self._resolve_state(state_or_id)
        if state.workflow_status != "awaiting_summary_authorization":
            raise InvalidWorkflowTransitionError(
                f"Cannot decline Checkpoint B while workflow_status={state.workflow_status!r}."
            )
        if state.validation_result is None or state.structured_extraction is None:
            raise ValueError("Extraction and validation must exist before declining summary authorization.")

        state.checkpoint_b_auth = ExternalTransmissionAuthorization(
            authorized=False,
            payload_sha256=state.prepared_summary.payload_sha256 if state.prepared_summary else "",
            reviewed_text="",
            reviewer_confirmed=False,
            warnings_acknowledged=False,
        )
        state.document_summary = None
        state.workflow_status = "partial_success"
        state.current_step = "finished"
        state.pending_actions = []
        _append_unique(state.warnings, [reason])
        self._store_session(state)
        return self._build_response(state)
