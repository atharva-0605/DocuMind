"""Controlled Stage 1-4 tool wrappers and transient in-memory artifact cache for Stage 5 Phase 5.1."""

from __future__ import annotations

import hashlib
import logging
import secrets
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping

from psycopg import Error as PsycopgError
from pydantic import BaseModel

from ml.config import DOCUMENT_CLASSES, UNKNOWN_CLASS, resolve_models_dir
from ml.genai.extractor import DocumentExtractionResponse
from ml.genai.privacy import PrivacyPreparationError
from ml.genai.validator import DocumentValidationService
from ml.genai.workflow import DocumentAnalysisService
from ml.pii.hybrid import DOCUMENT_AWARE_PII_CONFIG
from ml.pii.masking import CachedPIIBundle, get_cached_pii_model, mask_sensitive_text
from ml.preprocess import clean_and_mask_text
from ml.rag import (
    DocumentRAGIndexService,
    PageInput,
    RAGQuestionAnsweringService,
    RAGSettings,
    RetrievalService,
    resolve_rag_settings,
)
from ml.rag.database import DatabaseConfigurationError, DatabaseConnectionError
from ml.rejection import load_verified_predictor, predict_documents

from ml.agents.schemas import (
    AgentDocumentSummary,
    AgentSearchMatchSummary,
    AgentWorkflowState,
    ClassificationStateSummary,
    ClassifyDocumentInput,
    ClassifyDocumentOutput,
    DetectPIIInput,
    DetectPIIOutput,
    DocumentReferenceState,
    IndexDocumentInput,
    IndexDocumentOutput,
    ListDocumentsInput,
    ListDocumentsOutput,
    MaskPIIInput,
    MaskPIIOutput,
    PendingHumanApprovalState,
    PrepareDocumentAnalysisInput,
    PrepareDocumentAnalysisOutput,
    PrepareDocumentQAInput,
    PrepareDocumentQAOutput,
    SearchDocumentsInput,
    SearchDocumentsOutput,
    ToolPermissionLiteral,
    ValidateDocumentInput,
    ValidateDocumentOutput,
)

_logger = logging.getLogger("docusafe.agents.tools")
_DB_ERRORS = (PsycopgError, DatabaseConnectionError, DatabaseConfigurationError)


class ToolExecutionError(RuntimeError):
    """Structured non-fatal tool failure carrying a machine-readable error_code."""

    def __init__(self, error_code: str, message: str) -> None:
        self.error_code = error_code
        super().__init__(message)


class ToolUnavailableError(ToolExecutionError):
    """Raised when a backing Stage 1-4 dependency is unavailable or disabled."""

    def __init__(self, message: str) -> None:
        super().__init__("SERVICE_UNAVAILABLE", message)


@dataclass
class _TransientDocumentArtifacts:
    """In-memory-only working artifacts per document reference (never written to persistent AgentWorkflowState)."""

    raw_text: str | None = None
    cleaned_text: str | None = None
    masked_text: str | None = None
    document_name: str = "agent_document.txt"
    classification_dict: dict[str, Any] | None = None
    effective_category: str = UNKNOWN_CLASS
    analysis_workflow_id: str | None = None
    extraction_response: DocumentExtractionResponse | None = None


class AgentArtifactStore:
    """Server-side transient payload cache preventing raw text from entering logs or workflow state."""

    def __init__(self) -> None:
        self._docs: dict[tuple[str, str, str], _TransientDocumentArtifacts] = {}

    def _key(self, state: AgentWorkflowState, doc_ref_id: str) -> tuple[str, str, str]:
        return (state.workflow_id, state.trusted_scope.owner_id, doc_ref_id)

    def get(self, state: AgentWorkflowState, doc_ref_id: str) -> _TransientDocumentArtifacts | None:
        return self._docs.get(self._key(state, doc_ref_id))

    def get_or_create(
        self,
        state: AgentWorkflowState,
        *,
        doc_ref_id: str | None = None,
        document_name: str | None = None,
    ) -> tuple[str, _TransientDocumentArtifacts]:
        eff_id = doc_ref_id.strip() if doc_ref_id and doc_ref_id.strip() else f"docref_{secrets.token_hex(8)}"
        k = self._key(state, eff_id)
        entry = self._docs.get(k)
        if entry is None:
            entry = _TransientDocumentArtifacts(
                document_name=(document_name or f"{eff_id}.txt").strip()
            )
            self._docs[k] = entry
        elif document_name:
            entry.document_name = document_name.strip()
        return eff_id, entry

    def clear_workflow(self, workflow_id: str) -> None:
        stale = [k for k in self._docs if k[0] == workflow_id]
        for k in stale:
            self._docs.pop(k, None)


def _upsert_doc_ref_state(
    state: AgentWorkflowState,
    *,
    doc_ref_id: str,
    document_name: str,
    document_category: str,
    source_sha256: str,
    artifacts: _TransientDocumentArtifacts,
    indexed_document_id: str | None = None,
    chunk_count: int | None = None,
) -> None:
    existing = next((d for d in state.document_references if d.document_ref_id == doc_ref_id), None)
    if existing is None:
        state.document_references.append(
            DocumentReferenceState(
                document_ref_id=doc_ref_id,
                indexed_document_id=indexed_document_id,
                document_name=document_name[:160],
                document_category=document_category,
                source_sha256=source_sha256,
                chunk_count=chunk_count or 0,
                has_prepared_cleaned_text=artifacts.cleaned_text is not None,
                has_prepared_masked_text=artifacts.masked_text is not None,
                has_extracted_fields=artifacts.extraction_response is not None,
            )
        )
    else:
        if indexed_document_id is not None:
            existing.indexed_document_id = indexed_document_id
        if chunk_count is not None:
            existing.chunk_count = chunk_count
        existing.document_category = document_category
        existing.has_prepared_cleaned_text = artifacts.cleaned_text is not None
        existing.has_prepared_masked_text = artifacts.masked_text is not None
        existing.has_extracted_fields = artifacts.extraction_response is not None


class AgentServiceContainer:
    """Lazy, failure-isolated handles reusing cached Stage 1-4 models and services."""

    def __init__(
        self,
        *,
        stage1_bundle: dict[str, Any] | None = None,
        pii_bundle: CachedPIIBundle | None = None,
        analysis_service: DocumentAnalysisService | None = None,
        validation_service: DocumentValidationService | None = None,
        rag_settings: RAGSettings | None = None,
        rag_index_service: DocumentRAGIndexService | None = None,
        rag_retrieval_service: RetrievalService | None = None,
        rag_qa_service: RAGQuestionAnsweringService | None = None,
        models_dir: Path | None = None,
        disable_stage1: bool = False,
        disable_stage2: bool = False,
        disable_stage3: bool = False,
        disable_stage4: bool = False,
    ) -> None:
        self._stage1_bundle = stage1_bundle
        self._pii_bundle = pii_bundle
        self._analysis_service = analysis_service
        self._validation_service = validation_service or DocumentValidationService()
        self._rag_settings = rag_settings
        self._rag_index_service = rag_index_service
        self._rag_retrieval_service = rag_retrieval_service
        self._rag_qa_service = rag_qa_service
        self._models_dir = models_dir
        self._disable_stage1 = disable_stage1
        self._disable_stage2 = disable_stage2
        self._disable_stage3 = disable_stage3
        self._disable_stage4 = disable_stage4

    def get_stage1_bundle(self) -> dict[str, Any]:
        if self._disable_stage1:
            raise ToolUnavailableError("Stage 1 classification model is disabled or unavailable.")
        if self._stage1_bundle is None:
            try:
                mdir = self._models_dir or resolve_models_dir()
                self._stage1_bundle = load_verified_predictor(mdir / "v2")
            except Exception as exc:
                raise ToolUnavailableError(
                    f"Stage 1 V2 classification model failed to load ({type(exc).__name__})."
                ) from exc
        return self._stage1_bundle

    def get_pii_bundle(self) -> CachedPIIBundle:
        if self._disable_stage2:
            raise ToolUnavailableError("Stage 2 PII DistilBERT model is disabled or unavailable.")
        if self._pii_bundle is None:
            try:
                self._pii_bundle = get_cached_pii_model()
            except Exception as exc:
                raise ToolUnavailableError(
                    f"Stage 2 DistilBERT PII model failed to load ({type(exc).__name__})."
                ) from exc
        return self._pii_bundle

    def get_analysis_service(self) -> DocumentAnalysisService:
        if self._disable_stage3:
            raise ToolUnavailableError("Stage 3 document analysis workflow service is unavailable.")
        if self._analysis_service is None:
            s1 = self.get_stage1_bundle()
            s2 = self.get_pii_bundle()
            self._analysis_service = DocumentAnalysisService(
                stage1_bundle=s1,
                pii_bundle=s2,
            )
        return self._analysis_service

    def get_validation_service(self) -> DocumentValidationService:
        if self._disable_stage3:
            raise ToolUnavailableError("Stage 3 deterministic validation service is unavailable.")
        return self._validation_service

    def _effective_rag_settings(self) -> RAGSettings:
        return self._rag_settings or resolve_rag_settings()

    def get_rag_index_service(self) -> DocumentRAGIndexService:
        if self._disable_stage4:
            raise ToolUnavailableError("Stage 4 RAG indexing service is unavailable.")
        if self._rag_index_service is None:
            try:
                cfg = self._effective_rag_settings()
                self._rag_index_service = DocumentRAGIndexService(
                    settings=cfg,
                    schema_name=cfg.db_schema,
                )
            except Exception as exc:
                raise ToolUnavailableError(
                    f"Stage 4 RAG indexing service unavailable ({type(exc).__name__})."
                ) from exc
        return self._rag_index_service

    def get_rag_retrieval_service(self) -> RetrievalService:
        if self._disable_stage4:
            raise ToolUnavailableError("Stage 4 RAG retrieval service is unavailable.")
        if self._rag_retrieval_service is None:
            idx = self.get_rag_index_service()
            self._rag_retrieval_service = RetrievalService(
                settings=idx.settings,
                embedder=idx.embedder,
                repository=idx.repository,
            )
        return self._rag_retrieval_service

    def get_rag_qa_service(self) -> RAGQuestionAnsweringService:
        if self._disable_stage4:
            raise ToolUnavailableError("Stage 4 RAG Q&A preparation service is unavailable.")
        if self._rag_qa_service is None:
            ret = self.get_rag_retrieval_service()
            self._rag_qa_service = RAGQuestionAnsweringService(
                settings=ret.settings,
                retrieval_service=ret,
            )
        return self._rag_qa_service


@dataclass(frozen=True)
class RegisteredTool:
    """Metadata and callable binding for a controlled Stage 5 tool."""

    name: str
    description: str
    stage: str
    permission: ToolPermissionLiteral
    requires_verified_owner: bool
    requires_human_approval_after: bool
    input_schema: type[BaseModel]
    output_schema: type[BaseModel]
    handler: Callable[
        [Any, AgentWorkflowState, AgentArtifactStore, AgentServiceContainer],
        BaseModel,
    ]


def _resolve_raw_text(
    inp_text: str | None,
    doc_ref_id: str | None,
    state: AgentWorkflowState,
    artifacts: AgentArtifactStore,
) -> tuple[str, str, _TransientDocumentArtifacts, bool]:
    """Resolve raw text from explicit input or cached artifact store without duplicating work."""
    reused = False
    if doc_ref_id:
        existing = artifacts.get(state, doc_ref_id)
        if existing is not None and existing.raw_text is not None:
            reused = True
            return doc_ref_id, existing.raw_text, existing, reused

    if inp_text is None or not inp_text.strip():
        raise ToolExecutionError(
            "MISSING_DOCUMENT_TEXT",
            "Provide non-empty 'text' or a valid prepared 'document_ref_id'.",
        )
    ref_id, entry = artifacts.get_or_create(
        state,
        doc_ref_id=doc_ref_id,
        document_name=getattr(inp_text, "document_name", None),
    )
    entry.raw_text = inp_text
    return ref_id, inp_text, entry, reused


# ---------------------------------------------------------------------------
# Controlled Stage 1–4 Tool Handlers
# ---------------------------------------------------------------------------


def _tool_classify_document(
    params: ClassifyDocumentInput,
    state: AgentWorkflowState,
    artifacts: AgentArtifactStore,
    services: AgentServiceContainer,
) -> ClassifyDocumentOutput:
    t0 = time.perf_counter()
    bundle = services.get_stage1_bundle()
    ref_id, raw_text, entry, reused = _resolve_raw_text(
        params.text, params.document_ref_id, state, artifacts
    )
    if params.document_name:
        entry.document_name = params.document_name.strip()

    manual_override = params.manual_category_override or state.trusted_scope.manual_category_override
    if manual_override and manual_override not in (*DOCUMENT_CLASSES, UNKNOWN_CLASS):
        raise ToolExecutionError(
            "INVALID_CATEGORY_OVERRIDE",
            f"Unsupported manual_category_override {manual_override!r}; expected one of {list(DOCUMENT_CLASSES) + [UNKNOWN_CLASS]}.",
        )

    if entry.classification_dict is not None and reused and params.text is None:
        pred = entry.classification_dict
        cls_reused = True
    else:
        cleaned = entry.cleaned_text or clean_and_mask_text(raw_text)
        entry.cleaned_text = cleaned
        pred = predict_documents(bundle, [cleaned], logger=_logger)[0]
        entry.classification_dict = pred
        cls_reused = False

    predicted_label = str(pred["final_label"])
    accepted = bool(pred["accepted"])
    cand = pred.get("candidate_known_class")
    conf = float(pred["estimated_confidence"]) if pred.get("estimated_confidence") is not None else None
    margin = float(pred["probability_margin"]) if pred.get("probability_margin") is not None else None
    rej_reasons = list(pred.get("rejection_reasons", []))
    manual_rev = bool(pred.get("manual_review_recommended", True))
    effective_cat = manual_override or (predicted_label if accepted else UNKNOWN_CLASS)
    entry.effective_category = effective_cat

    state.classification_result = ClassificationStateSummary(
        predicted_label=predicted_label,
        candidate_known_class=cand,
        estimated_confidence=conf,
        probability_margin=margin,
        accepted=accepted,
        rejection_reasons=rej_reasons,
        manual_review_recommended=manual_rev or bool(manual_override),
        manual_category_override=manual_override,
        structural_conflict_detected=bool(pred.get("structural_conflict_detected", False)),
        conflicting_evidence=[str(r) for r in pred.get("conflicting_evidence", [])],
        structural_advisory_note=pred.get("structural_advisory_note"),
        structural_assessment=pred.get("structural_assessment"),
    )
    if not accepted and not manual_override:
        w = "Stage 1 rejected classification as uncertain/Unknown; manual category review or authorized Stage 3 semantic fallback required."
        if w not in state.warnings:
            state.warnings.append(w)

    src_sha = hashlib.sha256(raw_text.encode("utf-8")).hexdigest()
    _upsert_doc_ref_state(
        state,
        doc_ref_id=ref_id,
        document_name=entry.document_name,
        document_category=effective_cat,
        source_sha256=src_sha,
        artifacts=entry,
    )
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return ClassifyDocumentOutput(
        document_ref_id=ref_id,
        predicted_label=predicted_label,
        candidate_known_class=cand,
        confidence=conf,
        probability_margin=margin,
        accepted=accepted,
        rejection_reasons=rej_reasons,
        manual_review_recommended=manual_rev,
        effective_category=effective_cat,
        model_version=str(pred.get("model_version", "v2")),
        reused_prepared_data=cls_reused,
        processing_time_ms=elapsed_ms,
    )


def _tool_detect_pii(
    params: DetectPIIInput,
    state: AgentWorkflowState,
    artifacts: AgentArtifactStore,
    services: AgentServiceContainer,
) -> DetectPIIOutput:
    pii_bundle = services.get_pii_bundle()
    ref_id, raw_text, entry, reused = _resolve_raw_text(
        params.text, params.document_ref_id, state, artifacts
    )
    res = mask_sensitive_text(
        raw_text,
        mode="entity_replacement",
        include_indian_pii=params.include_indian_pii,
        model=pii_bundle.model,
        tokenizer=pii_bundle.tokenizer,
        hybrid_config=DOCUMENT_AWARE_PII_CONFIG,
    )
    state.privacy_review_status.pii_inspected = True
    state.privacy_review_status.stats_available = True
    if state.privacy_review_status.privacy_scope is None:
        state.privacy_review_status.privacy_scope = "inspection_only"
    state.privacy_review_status.total_entities_detected = int(res["total_detected_entities"])
    state.privacy_review_status.uncertain_detections = int(res["uncertain_detections"])
    state.privacy_review_status.review_required = bool(res["review_required"]) or state.privacy_review_status.review_required

    # Note: Cache default masked text too so subsequent tools can reuse if mode matches default
    if entry.masked_text is None:
        entry.masked_text = str(res["masked_text"])
        state.privacy_review_status.pii_masked = True
        state.privacy_review_status.total_entities_masked = int(res["total_masked_entities"])

    src_sha = hashlib.sha256(raw_text.encode("utf-8")).hexdigest()
    _upsert_doc_ref_state(
        state,
        doc_ref_id=ref_id,
        document_name=entry.document_name,
        document_category=entry.effective_category,
        source_sha256=src_sha,
        artifacts=entry,
    )
    return DetectPIIOutput(
        document_ref_id=ref_id,
        detection_mode=str(res["detection_mode"]),
        total_detected_entities=int(res["total_detected_entities"]),
        entity_counts_by_category=dict(res["entity_counts_by_category"]),
        supplemental_indian_pii_counts=dict(res["supplemental_indian_pii_counts"]),
        uncertain_detections=int(res["uncertain_detections"]),
        review_required=bool(res["review_required"]),
        review_reasons=list(res["review_reasons"]),
        entities_metadata=list(res["entities_metadata"]),
        reused_prepared_data=reused,
        processing_time_ms=float(res["processing_time_ms"]),
    )


def _tool_mask_pii(
    params: MaskPIIInput,
    state: AgentWorkflowState,
    artifacts: AgentArtifactStore,
    services: AgentServiceContainer,
) -> MaskPIIOutput:
    pii_bundle = services.get_pii_bundle()
    ref_id, raw_text, entry, reused = _resolve_raw_text(
        params.text, params.document_ref_id, state, artifacts
    )
    if (
        entry.masked_text is not None
        and reused
        and params.text is None
        and params.mode == "entity_replacement"
        and params.categories is None
        and params.include_indian_pii is True
    ):
        # Re-run light summary OR reuse cached default masked output if already produced via detect_pii
        pass

    res = mask_sensitive_text(
        raw_text,
        mode=params.mode,
        categories=params.categories,
        include_indian_pii=params.include_indian_pii,
        model=pii_bundle.model,
        tokenizer=pii_bundle.tokenizer,
        hybrid_config=DOCUMENT_AWARE_PII_CONFIG,
    )
    entry.masked_text = str(res["masked_text"])
    state.privacy_review_status.pii_inspected = True
    state.privacy_review_status.pii_masked = True
    state.privacy_review_status.stats_available = True
    state.privacy_review_status.privacy_scope = "document"
    state.privacy_review_status.total_entities_detected = int(res["total_detected_entities"])
    state.privacy_review_status.total_entities_masked = int(res["total_masked_entities"])
    state.privacy_review_status.uncertain_detections = int(res["uncertain_detections"])
    state.privacy_review_status.review_required = True

    src_sha = hashlib.sha256(raw_text.encode("utf-8")).hexdigest()
    _upsert_doc_ref_state(
        state,
        doc_ref_id=ref_id,
        document_name=entry.document_name,
        document_category=entry.effective_category,
        source_sha256=src_sha,
        artifacts=entry,
    )
    return MaskPIIOutput(
        document_ref_id=ref_id,
        mode=params.mode,
        detection_mode=str(res["detection_mode"]),
        total_masked_entities=int(res["total_masked_entities"]),
        entity_counts_by_category=dict(res["entity_counts_by_category"]),
        uncertain_detections=int(res["uncertain_detections"]),
        review_required=bool(res["review_required"]),
        review_reasons=list(res["review_reasons"]),
        masked_text=str(res["masked_text"]),
        disclaimer=str(res["disclaimer"]),
        reused_prepared_data=reused,
        processing_time_ms=float(res["processing_time_ms"]),
    )


def _tool_prepare_document_analysis(
    params: PrepareDocumentAnalysisInput,
    state: AgentWorkflowState,
    artifacts: AgentArtifactStore,
    services: AgentServiceContainer,
) -> PrepareDocumentAnalysisOutput:
    wf_svc = services.get_analysis_service()
    ref_id, raw_text, entry, reused = _resolve_raw_text(
        params.text, params.document_ref_id, state, artifacts
    )
    try:
        wf_resp = wf_svc.start_analysis(
            raw_text=raw_text,
            precomputed_cleaned_text=entry.cleaned_text,
            masking_mode=params.masking_mode,
            mask_dates=params.mask_dates,
            mask_institution_names=params.mask_institution_names,
            caller_redactions=tuple(params.caller_redactions),
        )
    except PrivacyPreparationError as exc:
        raise ToolExecutionError("PRIVACY_PREPARATION_FAILED", str(exc)) from exc

    internal_state = wf_svc._resolve_state(wf_resp.request_id)
    assert internal_state.prepared_external is not None
    prep_ext = internal_state.prepared_external
    entry.analysis_workflow_id = wf_resp.request_id
    entry.masked_text = prep_ext.sanitized_text
    if wf_resp.original_classification is not None:
        oc = wf_resp.original_classification
        state.classification_result = ClassificationStateSummary(
            predicted_label=oc.final_label,
            candidate_known_class=oc.candidate_known_class,
            estimated_confidence=oc.estimated_confidence,
            probability_margin=oc.probability_margin,
            accepted=oc.accepted,
            rejection_reasons=list(oc.rejection_reasons),
            manual_review_recommended=oc.manual_review_recommended,
            manual_category_override=state.trusted_scope.manual_category_override,
        )
        entry.effective_category = (
            state.trusted_scope.manual_category_override or wf_resp.selected_document_type
        )

    mask_res = getattr(internal_state, "pii_masking_result", None)
    state.privacy_review_status.pii_inspected = True
    state.privacy_review_status.pii_masked = True
    state.privacy_review_status.privacy_scope = "document"
    if mask_res is not None:
        state.privacy_review_status.stats_available = True
        state.privacy_review_status.total_entities_detected = max(
            state.privacy_review_status.total_entities_detected,
            int(getattr(mask_res, "total_detected_entities", 0)),
        )
        state.privacy_review_status.total_entities_masked = max(
            state.privacy_review_status.total_entities_masked,
            int(getattr(mask_res, "total_masked_entities", 0)),
            int(getattr(prep_ext, "stage2_masked_count", 0)),
        )
        state.privacy_review_status.uncertain_detections = max(
            state.privacy_review_status.uncertain_detections,
            int(getattr(mask_res, "uncertain_detections", 0)),
        )
        state.privacy_review_status.review_required = bool(
            state.privacy_review_status.review_required
            or getattr(mask_res, "review_required", False)
        )
    else:
        state.privacy_review_status.total_entities_masked = max(
            state.privacy_review_status.total_entities_masked,
            int(getattr(prep_ext, "stage2_masked_count", 0)),
        )
    state.privacy_review_status.external_payload_prepared = True
    state.privacy_review_status.external_payload_sha256 = prep_ext.payload_sha256
    state.privacy_review_status.human_approval_granted = False
    state.privacy_review_status.approval_gate = "stage3_checkpoint_a"
    state.pending_human_approval = PendingHumanApprovalState(
        gate_type="stage3_checkpoint_a",
        reference_id=wf_resp.request_id,
        permitted_operation="semantic_fallback_or_extraction",
        payload_sha256=prep_ext.payload_sha256,
        sanitized_preview=prep_ext.sanitized_text,
        privacy_warnings=list(prep_ext.privacy_warnings),
        blocking_concerns=list(prep_ext.blocking_privacy_concerns),
        reason="Explicit human Checkpoint A approval required before transmitting sanitized text to Gemini.",
    )
    src_sha = hashlib.sha256(raw_text.encode("utf-8")).hexdigest()
    _upsert_doc_ref_state(
        state,
        doc_ref_id=ref_id,
        document_name=entry.document_name,
        document_category=entry.effective_category,
        source_sha256=src_sha,
        artifacts=entry,
    )
    return PrepareDocumentAnalysisOutput(
        analysis_workflow_id=wf_resp.request_id,
        document_ref_id=ref_id,
        workflow_status=wf_resp.workflow_status,
        selected_document_type=wf_resp.selected_document_type,
        classification_source=wf_resp.classification_source,
        payload_sha256=prep_ext.payload_sha256,
        sanitized_preview=prep_ext.sanitized_text[:1200],
        privacy_warnings=list(prep_ext.privacy_warnings),
        blocking_privacy_concerns=list(prep_ext.blocking_privacy_concerns),
        reused_prepared_data=reused,
    )


def _tool_validate_document(
    params: ValidateDocumentInput,
    state: AgentWorkflowState,
    artifacts: AgentArtifactStore,
    services: AgentServiceContainer,
) -> ValidateDocumentOutput:
    validator = services.get_validation_service()
    reused = False
    extraction: DocumentExtractionResponse | None = None
    auth_text = params.authorized_text or ""

    if params.document_ref_id:
        entry = artifacts.get(state, params.document_ref_id)
        if entry is not None:
            if entry.extraction_response is not None and params.extracted_fields is None:
                extraction = entry.extraction_response
                reused = True
            if not auth_text:
                auth_text = entry.masked_text or entry.raw_text or ""

    if extraction is None:
        if not params.document_type or params.extracted_fields is None:
            raise ToolExecutionError(
                "MISSING_VALIDATION_INPUT",
                "Provide extracted_fields and document_type, or a document_ref_id with prepared extraction data.",
            )
        extraction = DocumentExtractionResponse(
            document_type=params.document_type,
            extraction_status="completed",
            extracted_fields=dict(params.extracted_fields),
            supporting_evidence=[
                {str(k): str(v) for k, v in item.items()} for item in params.supporting_evidence
            ],
            classification_source="explicit_caller_selection",
            processing_time_ms=0.0,
        )

    vres = validator.validate(extraction, authorized_text=auth_text)
    return ValidateDocumentOutput(
        document_type=vres.document_type,
        validation_status=vres.validation_status,
        checks_passed=vres.checks_passed,
        checks_failed=vres.checks_failed,
        checks_warning=vres.checks_warning,
        checks_not_checkable=vres.checks_not_checkable,
        evidence_verification_passed=vres.evidence_verification_passed,
        issues=list(vres.issues),
        missing_fields=list(vres.missing_fields),
        ambiguous_fields=list(vres.ambiguous_fields),
        non_authenticity_disclaimer=vres.non_authenticity_disclaimer,
        reused_prepared_data=reused,
        processing_time_ms=vres.processing_time_ms,
    )


def _require_verified_owner_scope(state: AgentWorkflowState) -> str:
    scope = state.trusted_scope
    if not scope.auth_verified or not scope.owner_id.strip():
        raise ToolExecutionError(
            "UNVERIFIED_SESSION_SCOPE",
            "Owner-scoped storage/retrieval tools require a verified server-side owner scope.",
        )
    return scope.owner_id.strip()


def _tool_index_document(
    params: IndexDocumentInput,
    state: AgentWorkflowState,
    artifacts: AgentArtifactStore,
    services: AgentServiceContainer,
) -> IndexDocumentOutput:
    owner_id = _require_verified_owner_scope(state)
    idx = services.get_rag_index_service()

    entry = artifacts.get(state, params.document_ref_id) if params.document_ref_id else None
    reused_masked = bool(
        entry is not None and entry.masked_text is not None and params.text is None and params.pages is None
    )
    eff_cat = (
        params.document_category
        or state.trusted_scope.manual_category_override
        or (entry.effective_category if entry else UNKNOWN_CLASS)
    )
    if eff_cat not in (*DOCUMENT_CLASSES, UNKNOWN_CLASS):
        eff_cat = UNKNOWN_CLASS

    try:
        if reused_masked and entry is not None and entry.masked_text is not None:
            ref_id = params.document_ref_id  # type: ignore[assignment]
            doc_name = params.document_name or entry.document_name
            res = idx.index_prepared_document(
                owner_id=owner_id,
                document_name=doc_name,
                document_category=eff_cat,
                masked_text=entry.masked_text,
            )
            src_hash_input = entry.masked_text
        elif params.pages is not None:
            pii_bundle = services.get_pii_bundle()
            ref_id, new_entry = artifacts.get_or_create(
                state, doc_ref_id=params.document_ref_id, document_name=params.document_name
            )
            res = idx.index_raw_document(
                owner_id=owner_id,
                document_name=params.document_name or new_entry.document_name,
                document_category=eff_cat,
                raw_pages=params.pages,
                model=pii_bundle.model,
                tokenizer=pii_bundle.tokenizer,
            )
            entry = new_entry
            src_hash_input = "\n".join(params.pages)
        else:
            pii_bundle = services.get_pii_bundle()
            ref_id, raw_text, new_entry, _ = _resolve_raw_text(
                params.text, params.document_ref_id, state, artifacts
            )
            res = idx.index_raw_document(
                owner_id=owner_id,
                document_name=params.document_name or new_entry.document_name,
                document_category=eff_cat,
                raw_text=raw_text,
                model=pii_bundle.model,
                tokenizer=pii_bundle.tokenizer,
            )
            entry = new_entry
            src_hash_input = raw_text
    except _DB_ERRORS as exc:
        raise ToolUnavailableError(
            f"PostgreSQL vector store unavailable during document indexing ({type(exc).__name__})."
        ) from exc

    src_sha = hashlib.sha256(src_hash_input.encode("utf-8")).hexdigest()
    assert entry is not None
    _upsert_doc_ref_state(
        state,
        doc_ref_id=ref_id,
        document_name=res.document.document_name,
        document_category=res.document.document_category,
        source_sha256=src_sha,
        artifacts=entry,
        indexed_document_id=res.document.document_id,
        chunk_count=res.document.chunk_count,
    )
    return IndexDocumentOutput(
        document_id=res.document.document_id,
        document_ref_id=ref_id,
        document_name=res.document.document_name,
        document_category=res.document.document_category,
        chunk_count=res.document.chunk_count,
        is_duplicate=res.is_duplicate,
        embedding_dimensions=res.model_info.embedding_dimensions,
        reused_prepared_data=reused_masked,
        processing_time_ms=res.processing_time_ms,
    )


def _tool_search_documents(
    params: SearchDocumentsInput,
    state: AgentWorkflowState,
    _artifacts: AgentArtifactStore,
    services: AgentServiceContainer,
) -> SearchDocumentsOutput:
    owner_id = _require_verified_owner_scope(state)
    ret = services.get_rag_retrieval_service()
    try:
        res = ret.retrieve(
            owner_id=owner_id,
            query=params.query,
            top_k=params.top_k,
            min_score=params.min_score,
            document_id=params.document_id,
            document_category=params.document_category,
        )
    except _DB_ERRORS as exc:
        raise ToolUnavailableError(
            f"PostgreSQL vector store unavailable during search ({type(exc).__name__})."
        ) from exc

    return SearchDocumentsOutput(
        query_sha256=res.query_sha256,
        total_matches=len(res.chunks),
        has_sufficient_evidence=res.has_sufficient_evidence,
        matches=[
            AgentSearchMatchSummary(
                chunk_id=m.chunk_id,
                document_id=m.document_id,
                document_name=m.document_name,
                document_category=m.document_category,
                page_number=m.page_number,
                similarity_score=m.similarity_score,
                chunk_text=m.chunk_text,
            )
            for m in res.chunks
        ],
        retrieval_time_ms=res.statistics.retrieval_time_ms,
    )


def _tool_prepare_document_qa(
    params: PrepareDocumentQAInput,
    state: AgentWorkflowState,
    _artifacts: AgentArtifactStore,
    services: AgentServiceContainer,
) -> PrepareDocumentQAOutput:
    owner_id = _require_verified_owner_scope(state)
    pii_bundle = services.get_pii_bundle()
    qa = services.get_rag_qa_service()
    try:
        prep = qa.prepare_qa_request(
            owner_id=owner_id,
            question=params.question,
            top_k=params.top_k,
            min_score=params.min_score,
            document_id=params.document_id,
            document_category=params.document_category,
            caller_redactions=tuple(params.caller_redactions),
            model=pii_bundle.model,
            tokenizer=pii_bundle.tokenizer,
        )
    except _DB_ERRORS as exc:
        raise ToolUnavailableError(
            f"PostgreSQL vector store unavailable during Q&A preparation ({type(exc).__name__})."
        ) from exc

    q_det = getattr(prep, "question_detected_entities", None)
    q_mask = getattr(prep, "question_masked_entities", None)
    q_unc = int(getattr(prep, "question_uncertain_detections", 0) or 0)
    chunk_extra = int(getattr(prep, "chunk_additional_redactions", 0) or 0)
    chunks_n = int(getattr(prep, "retrieved_chunks_count", len(getattr(prep, "retrieved_chunks", []) or [])))

    state.privacy_review_status.pii_inspected = True
    state.privacy_review_status.pii_masked = True
    state.privacy_review_status.privacy_scope = "saved_documents_qa"
    state.privacy_review_status.previously_masked_content = True
    state.privacy_review_status.saved_chunks_reviewed = chunks_n
    state.privacy_review_status.stats_available = q_det is not None or q_mask is not None
    state.privacy_review_status.newly_detected_in_question = q_det
    state.privacy_review_status.newly_masked_in_question = q_mask
    state.privacy_review_status.uncertain_in_question = q_unc if q_det is not None else None
    state.privacy_review_status.total_entities_detected = int(q_det or 0)
    state.privacy_review_status.total_entities_masked = int(q_mask or 0) + chunk_extra
    state.privacy_review_status.uncertain_detections = q_unc
    state.privacy_review_status.external_payload_prepared = True
    state.privacy_review_status.external_payload_sha256 = prep.payload_sha256
    state.privacy_review_status.human_approval_granted = False
    state.privacy_review_status.approval_gate = "stage4_rag_qa"
    state.pending_human_approval = PendingHumanApprovalState(
        gate_type="stage4_rag_qa",
        reference_id=prep.preparation_id,
        permitted_operation="rag_grounded_qa",
        payload_sha256=prep.payload_sha256,
        privacy_warnings=list(prep.privacy_warnings),
        blocking_concerns=[],
        reason="Explicit human SHA-256 authorization required before Gemini RAG Q&A transmission.",
    )
    expires_in = max(0.0, round(prep.expires_at_monotonic - time.monotonic(), 2))
    return PrepareDocumentQAOutput(
        preparation_id=prep.preparation_id,
        sanitized_question=prep.sanitized_question,
        payload_sha256=prep.payload_sha256,
        document_ids=list(prep.document_ids),
        has_sufficient_evidence=prep.has_sufficient_evidence,
        privacy_warnings=list(prep.privacy_warnings),
        expires_in_seconds=expires_in,
    )


def _tool_list_documents(
    params: ListDocumentsInput,
    state: AgentWorkflowState,
    _artifacts: AgentArtifactStore,
    services: AgentServiceContainer,
) -> ListDocumentsOutput:
    owner_id = _require_verified_owner_scope(state)
    idx = services.get_rag_index_service()
    try:
        docs = idx.list_documents(owner_id=owner_id)
    except _DB_ERRORS as exc:
        raise ToolUnavailableError(
            f"PostgreSQL vector store unavailable while listing documents ({type(exc).__name__})."
        ) from exc

    if params.category_filter:
        docs = [d for d in docs if d.document_category == params.category_filter]

    return ListDocumentsOutput(
        total_documents=len(docs),
        documents=[
            AgentDocumentSummary(
                document_id=d.document_id,
                document_name=d.document_name,
                document_category=d.document_category,
                chunk_count=d.chunk_count,
                created_at=d.created_at.isoformat(),
            )
            for d in docs
        ],
    )


BUILTIN_TOOL_DEFINITIONS: tuple[RegisteredTool, ...] = (
    RegisteredTool(
        name="classify_document",
        description="Run Stage 1 V2 classical ML document classification preserving Unknown rejection and uncertainty metadata.",
        stage="stage1",
        permission="local_read",
        requires_verified_owner=False,
        requires_human_approval_after=False,
        input_schema=ClassifyDocumentInput,
        output_schema=ClassifyDocumentOutput,
        handler=_tool_classify_document,
    ),
    RegisteredTool(
        name="detect_pii",
        description="Run Stage 2 DistilBERT + hybrid PII inspection returning privacy-safe metadata only (no raw entity text).",
        stage="stage2",
        permission="local_read",
        requires_verified_owner=False,
        requires_human_approval_after=False,
        input_schema=DetectPIIInput,
        output_schema=DetectPIIOutput,
        handler=_tool_detect_pii,
    ),
    RegisteredTool(
        name="mask_pii",
        description="Run Stage 2 configurable PII masking and cache masked text cleanly in transient artifacts.",
        stage="stage2",
        permission="local_transform",
        requires_verified_owner=False,
        requires_human_approval_after=False,
        input_schema=MaskPIIInput,
        output_schema=MaskPIIOutput,
        handler=_tool_mask_pii,
    ),
    RegisteredTool(
        name="prepare_document_analysis",
        description="Prepare Stage 3 sanitized payload for Gemini fallback/extraction and pause strictly at Checkpoint A.",
        stage="stage3",
        permission="external_prepare_only",
        requires_verified_owner=False,
        requires_human_approval_after=True,
        input_schema=PrepareDocumentAnalysisInput,
        output_schema=PrepareDocumentAnalysisOutput,
        handler=_tool_prepare_document_analysis,
    ),
    RegisteredTool(
        name="validate_document",
        description="Run Stage 3 deterministic Decimal arithmetic, date consistency, required-field, and evidence checks.",
        stage="stage3",
        permission="local_read",
        requires_verified_owner=False,
        requires_human_approval_after=False,
        input_schema=ValidateDocumentInput,
        output_schema=ValidateDocumentOutput,
        handler=_tool_validate_document,
    ),
    RegisteredTool(
        name="index_document",
        description="Mask (or reuse cached masked text), chunk, embed via MiniLM, and store under verified owner scope in pgvector.",
        stage="stage4",
        permission="local_transform",
        requires_verified_owner=True,
        requires_human_approval_after=False,
        input_schema=IndexDocumentInput,
        output_schema=IndexDocumentOutput,
        handler=_tool_index_document,
    ),
    RegisteredTool(
        name="search_documents",
        description="Execute local owner-scoped pgvector exact cosine similarity search without calling external LLMs.",
        stage="stage4",
        permission="local_read",
        requires_verified_owner=True,
        requires_human_approval_after=False,
        input_schema=SearchDocumentsInput,
        output_schema=SearchDocumentsOutput,
        handler=_tool_search_documents,
    ),
    RegisteredTool(
        name="prepare_document_qa",
        description="Retrieve owner-scoped chunks, mask question/context, and pause strictly for human SHA-256 Q&A approval.",
        stage="stage4",
        permission="external_prepare_only",
        requires_verified_owner=True,
        requires_human_approval_after=True,
        input_schema=PrepareDocumentQAInput,
        output_schema=PrepareDocumentQAOutput,
        handler=_tool_prepare_document_qa,
    ),
    RegisteredTool(
        name="list_documents",
        description="List indexed documents strictly within the trusted server-side owner scope.",
        stage="stage4",
        permission="local_read",
        requires_verified_owner=True,
        requires_human_approval_after=False,
        input_schema=ListDocumentsInput,
        output_schema=ListDocumentsOutput,
        handler=_tool_list_documents,
    ),
)
