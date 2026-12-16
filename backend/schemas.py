"""Standardized Pydantic request and response schemas for DocuMind API."""

from __future__ import annotations

from datetime import datetime
import re
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


CONFIDENCE_DISCLAIMER = (
    "Model confidence is an estimated baseline score, not a guarantee of correctness, "
    "document authenticity, or supported-category membership."
)

PII_REQUIRED_WARNINGS: tuple[str, ...] = (
    "Confidence scores are uncalibrated model/pattern scores, not probabilities of true PII.",
    "Automated PII detection may miss sensitive entities or misclassify spans; manual review is recommended before sharing.",
    "A review_required=false value is not a guarantee that no remaining sensitive information exists in the document.",
    "Partial masking is not anonymization and preserves characters or domains that may identify individuals.",
    "Redaction is strictly character-level text replacement and does not permanently redact the original PDF binary or raster image.",
)

ReviewStatusType = Literal[
    "Classification suggested",
    "Manual review recommended",
    "Unknown or unsupported document",
    "Processing failed",
]


class HealthResponse(BaseModel):
    """Response schema for basic process health checks."""

    status: Literal["ok"]
    service: str
    app_version: str
    running: bool


class ReadyResponse(BaseModel):
    """Response schema for service readiness checks."""

    ready: bool
    model_loaded: bool
    model_integrity_verified: bool
    ocr_available: bool
    classification_service_ready: bool
    active_model_version: str | None = None
    reason: str | None = None


class ModelInfoResponse(BaseModel):
    """Public metadata for the active local ML classifier (excludes internal paths and raw data)."""

    active_model_version: str
    algorithm: str
    supported_document_classes: list[str]
    unknown_outcome_label: str
    feature_extraction_method: str
    calibration_method: str
    rejection_strategy: str
    rejection_thresholds: dict[str, float | bool]
    supported_file_formats: list[str]
    fresh_independent_evaluation_available: bool
    model_limitations: list[str]
    public_deployment_notice: str


class TextClassifyRequest(BaseModel):
    """Validated JSON payload for direct text classification."""

    text: str = Field(
        ...,
        max_length=100_000,
        description="Raw document text to normalize, mask, and classify (max 100,000 characters).",
    )


class DocumentFamiliaritySchema(BaseModel):
    """Non-identifying TF-IDF cosine familiarity metrics relative to training domain."""

    centroid_similarity: float
    max_train_similarity: float


class ClassificationResponse(BaseModel):
    """Standardized single-document classification response."""

    request_id: str
    status: Literal["success"]
    filename: str | None = None
    predicted_label: str
    candidate_known_class: str | None = None
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    probability_margin: float | None = Field(default=None, ge=0.0, le=1.0)
    document_familiarity: DocumentFamiliaritySchema | None = None
    accepted: bool
    rejection_reasons: list[str]
    manual_review_recommended: bool
    review_status: ReviewStatusType
    model_version: str
    extraction_method: str
    page_count: int | None = None
    processing_time_ms: float = Field(ge=0.0)
    confidence_disclaimer: str = CONFIDENCE_DISCLAIMER
    structural_conflict_detected: bool = False
    conflicting_evidence: list[str] = Field(default_factory=list)
    structural_advisory_note: str | None = None
    structural_assessment: dict[str, Any] | None = None
    extraction_quality_flags: list[str] = Field(default_factory=list)
    ocr_quality_report: dict[str, Any] | None = None


class BatchDocumentResult(BaseModel):
    """Individual item result inside a batch classification response."""

    index: int
    filename: str | None = None
    status: Literal["success", "failed"]
    predicted_label: str | None = None
    candidate_known_class: str | None = None
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    probability_margin: float | None = Field(default=None, ge=0.0, le=1.0)
    document_familiarity: DocumentFamiliaritySchema | None = None
    accepted: bool | None = None
    rejection_reasons: list[str] = Field(default_factory=list)
    manual_review_recommended: bool = True
    review_status: ReviewStatusType
    model_version: str
    extraction_method: str | None = None
    page_count: int | None = None
    processing_time_ms: float = Field(ge=0.0)
    confidence_disclaimer: str = CONFIDENCE_DISCLAIMER
    structural_conflict_detected: bool = False
    conflicting_evidence: list[str] = Field(default_factory=list)
    structural_advisory_note: str | None = None
    extraction_quality_flags: list[str] = Field(default_factory=list)
    ocr_quality_report: dict[str, Any] | None = None
    error_code: str | None = None
    error_message: str | None = None


class BatchClassificationResponse(BaseModel):
    """Aggregated response for multi-file document classification."""

    request_id: str
    status: Literal["completed", "partial_failure", "failed"]
    total_documents: int
    successfully_processed_count: int
    accepted_count: int
    unknown_count: int
    failed_count: int
    total_processing_time_ms: float = Field(ge=0.0)
    results: list[BatchDocumentResult]


class ErrorResponse(BaseModel):
    """Standardized API error payload without stack traces or internal paths."""

    request_id: str
    error_code: str
    message: str


MaskingModeLiteral = Literal["entity_replacement", "partial_masking", "complete_redaction"]
DetectionProfileLiteral = Literal["hybrid_document_aware", "hybrid_default"]


class PIIReadyResponse(BaseModel):
    """Readiness and configuration summary for Stage 2 DistilBERT + hybrid PII service."""

    ready: bool
    model_loaded: bool
    integrity_verified: bool
    model_version: str | None = None
    detection_mode: str
    available_detection_profiles: list[str] = Field(
        default_factory=lambda: ["hybrid_document_aware", "hybrid_default", "neural_fallback"]
    )
    device: Literal["cpu"] = "cpu"
    cpu_threads: int
    max_concurrent_pii: int
    supported_entity_categories: list[str]
    supported_indian_subtypes: list[str]
    supported_masking_modes: list[str]
    production_approved: bool = False
    reason: str | None = None


class ReviewedSpanInput(BaseModel):
    """Optional manual-review span correction supplied by the caller (contains offsets/labels only)."""

    action: Literal["add", "replace", "relabel", "suppress", "reject"] = "add"
    label: str = Field(default="", description="Canonical PII entity label or AADHAAR/PAN/UPI_ID.")
    subtype: str | None = Field(default=None, description="Optional Indian PII subtype (AADHAAR, PAN, UPI_ID).")
    start: int = Field(ge=0, description="Zero-based inclusive start character offset in the input text.")
    end: int = Field(gt=0, description="Zero-based exclusive end character offset in the input text.")
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    review_required: bool = False


class PIIDetectRequest(BaseModel):
    """Validated JSON request for text-based PII detection without raw entity leakage."""

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "text": "Applicant: Riya Sharma\nEmail: riya.sharma@example.com\nAadhaar: 2341 2341 2346\nPAN: ABCPK1234F",
                "categories": None,
                "include_indian_pii": True,
                "use_neural_fallback": False,
            }
        }
    )

    text: str = Field(
        ...,
        max_length=100_000,
        description="Raw document text to scan for sensitive entities (max 100,000 characters).",
    )
    categories: list[str] | None = Field(
        default=None,
        description="Optional list of entity categories or Indian subtypes to retain.",
    )
    include_indian_pii: bool = Field(
        default=True,
        description="Include Verhoeff-validated Aadhaar, cued PAN, and UPI_ID detection rules.",
    )
    detection_profile: DetectionProfileLiteral = Field(
        default="hybrid_document_aware",
        description="Hybrid detector profile: hybrid_document_aware (default) or frozen hybrid_default.",
    )
    use_neural_fallback: bool = Field(
        default=False,
        description="Bypass hybrid deterministic rules and use untouched DistilBERT neural predictions only.",
    )


class DetectedEntityMetadataSchema(BaseModel):
    """Privacy-safe detected entity span metadata (never exposes raw sensitive values)."""

    label: str
    subtype: str | None = None
    start: int = Field(ge=0)
    end: int = Field(gt=0)
    confidence: float = Field(ge=0.0, le=1.0)
    confidence_is_calibrated: Literal[False] = False
    detection_method: str
    review_required: bool


class PIIDetectResponse(BaseModel):
    """Structured privacy-safe PII detection response without raw text values."""

    request_id: str
    status: Literal["success"]
    detection_mode: str
    model_version: str
    total_detected_entities: int = Field(ge=0)
    entity_counts_by_category: dict[str, int]
    supplemental_indian_pii_counts: dict[str, int]
    uncertain_detections: int = Field(ge=0)
    review_required: bool
    review_reasons: list[str] = Field(default_factory=list)
    entities: list[DetectedEntityMetadataSchema]
    processing_time_ms: float = Field(ge=0.0)
    production_approved: bool = False
    pii_warnings: list[str]


class PIIMaskRequest(BaseModel):
    """Validated JSON request for configurable text-level PII masking."""

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "text": "Applicant: Riya Sharma\nEmail: riya.sharma@example.com\nMobile: +91 9822011223\nPAN: ABCPK1234F",
                "mode": "entity_replacement",
                "categories": None,
                "include_indian_pii": True,
                "preserve_subtype_placeholders": True,
                "use_neural_fallback": False,
            }
        }
    )

    text: str = Field(
        ...,
        max_length=100_000,
        description="Raw document text to detect and mask at text level (max 100,000 characters).",
    )
    mode: MaskingModeLiteral = Field(
        default="entity_replacement",
        description="Masking mode: entity_replacement, partial_masking, or complete_redaction.",
    )
    categories: list[str] | None = Field(
        default=None,
        description="Optional selective category filter (canonical types or AADHAAR/PAN/UPI_ID).",
    )
    include_indian_pii: bool = True
    preserve_subtype_placeholders: bool = True
    reviewed_spans: list[ReviewedSpanInput] | None = None
    detection_profile: DetectionProfileLiteral = Field(
        default="hybrid_document_aware",
        description="Hybrid detector profile: hybrid_document_aware (default) or frozen hybrid_default.",
    )
    use_neural_fallback: bool = False


class MaskedEntityMetadataSchema(BaseModel):
    """Offset-tracked privacy-safe metadata for each masked entity span."""

    label: str
    subtype: str | None = None
    original_start: int = Field(ge=0)
    original_end: int = Field(gt=0)
    masked_start: int = Field(ge=0)
    masked_end: int = Field(gt=0)
    confidence: float = Field(ge=0.0, le=1.0)
    confidence_is_calibrated: Literal[False] = False
    detection_method: str
    review_required: bool


class PIIMaskResponse(BaseModel):
    """Structured text-level PII masking result."""

    request_id: str
    status: Literal["success"]
    masked_text: str
    mode: MaskingModeLiteral
    detection_mode: str
    model_version: str
    total_detected_entities: int = Field(ge=0)
    total_masked_entities: int = Field(ge=0)
    entity_counts_by_category: dict[str, int]
    supplemental_indian_pii_counts: dict[str, int]
    uncertain_detections: int = Field(ge=0)
    review_required: bool
    review_reasons: list[str] = Field(default_factory=list)
    entities_metadata: list[MaskedEntityMetadataSchema]
    processing_time_ms: float = Field(ge=0.0)
    production_approved: bool = False
    disclaimer: str
    pii_warnings: list[str]


class DocumentClassificationSummary(BaseModel):
    """Stage 1 classification outcome inside a combined document processing response."""

    predicted_label: str
    candidate_known_class: str | None = None
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    probability_margin: float | None = Field(default=None, ge=0.0, le=1.0)
    document_familiarity: DocumentFamiliaritySchema | None = None
    accepted: bool
    rejection_reasons: list[str]
    manual_review_recommended: bool
    review_status: ReviewStatusType
    model_version: str
    confidence_disclaimer: str = CONFIDENCE_DISCLAIMER
    structural_conflict_detected: bool = False
    conflicting_evidence: list[str] = Field(default_factory=list)
    structural_advisory_note: str | None = None
    structural_assessment: dict[str, Any] | None = None


class DocumentPIIMaskingSummary(BaseModel):
    """Stage 2 text-level PII masking outcome inside a combined document processing response."""

    masked_text: str
    mode: MaskingModeLiteral
    detection_mode: str
    model_version: str
    total_detected_entities: int = Field(ge=0)
    total_masked_entities: int = Field(ge=0)
    entity_counts_by_category: dict[str, int]
    supplemental_indian_pii_counts: dict[str, int]
    uncertain_detections: int = Field(ge=0)
    review_required: bool
    review_reasons: list[str] = Field(default_factory=list)
    entities_metadata: list[MaskedEntityMetadataSchema]
    processing_time_ms: float = Field(ge=0.0)
    disclaimer: str
    pii_warnings: list[str]


class DocumentProcessResponse(BaseModel):
    """Combined Stage 1 classification and Stage 2 text-level PII masking result for uploaded files."""

    request_id: str
    status: Literal["success"]
    filename: str
    file_format: str
    extraction_method: str
    page_count: int = Field(ge=1)
    classification: DocumentClassificationSummary
    pii_masking: DocumentPIIMaskingSummary
    review_required: bool
    manual_review_recommended: bool = True
    review_reasons: list[str] = Field(default_factory=list)
    text_redaction_only: Literal[True] = True
    production_approved: bool = False
    processing_time_ms: float = Field(ge=0.0)
    classification_time_ms: float = Field(ge=0.0)
    pii_processing_time_ms: float = Field(ge=0.0)
    extraction_quality_flags: list[str] = Field(default_factory=list)
    ocr_quality_report: dict[str, Any] | None = None
    extracted_text: str | None = None


# --- Stage 3: GenAI Resumable Document Analysis API Schemas ---

Stage3SupportedCategoryLiteral = Literal["Invoice", "Receipt", "Resume", "Letter", "Form"]
Stage3ConfirmCategoryLiteral = Literal["Invoice", "Receipt", "Resume", "Letter", "Form", "Unknown"]
PrivacyCheckpointLiteral = Literal["checkpoint_a", "checkpoint_b"]
PermittedOperationLiteral = Literal["semantic_fallback_or_extraction", "summarization"]

PRIVACY_REVIEW_DISCLAIMER = (
    "Automated PII masking and human review do NOT guarantee complete anonymization; "
    "verify that no unintended personal identifiers or sensitive references remain before authorizing external Gemini transmission."
)


class GenAIReadyResponse(BaseModel):
    """Sanitized readiness report for Stage 3 GenAI + resumable document analysis endpoints."""

    genai_enabled: bool
    api_key_configured: bool
    configured_model: str
    workflow_service_ready: bool
    supported_document_categories: list[str]
    external_tracing_enabled: Literal[False] = False
    active_sessions: int = Field(ge=0)
    max_sessions: int = Field(ge=1)
    session_ttl_seconds: float = Field(gt=0.0)
    production_approved: Literal[False] = False
    reason: str | None = None


class WorkflowReviewPayloadResponse(BaseModel):
    """Exact sanitized payload awaiting caller inspection at the current privacy checkpoint."""

    request_id: str
    workflow_id: str
    checkpoint: PrivacyCheckpointLiteral
    permitted_operation: PermittedOperationLiteral
    payload_sha256: str
    proposed_outbound_payload: str
    blocking_privacy_concerns: list[str] = Field(default_factory=list)
    privacy_warnings: list[str] = Field(default_factory=list)
    unresolved_fields: list[str] = Field(default_factory=list)
    review_required: Literal[True] = True
    anonymization_disclaimer: str = PRIVACY_REVIEW_DISCLAIMER


class AuthorizeWorkflowRequest(BaseModel):
    """Explicit server-verified privacy checkpoint authorization or redaction request."""

    approved: bool = Field(
        default=True,
        description="True authorizes transmission after exact hash verification; False rejects transmission.",
    )
    expected_payload_sha256: str = Field(
        ...,
        min_length=64,
        max_length=64,
        description="Exact 64-char SHA-256 fingerprint returned by GET /analysis/{workflow_id}/review.",
    )
    checkpoint: PrivacyCheckpointLiteral | None = Field(
        default=None,
        description="Optional assertion of checkpoint ('checkpoint_a' or 'checkpoint_b').",
    )
    expected_operation: PermittedOperationLiteral | None = Field(
        default=None,
        description="Optional assertion of permitted external operation.",
    )
    additional_redactions: list[str] = Field(
        default_factory=list,
        max_length=32,
        description="Optional literal sensitive substrings to mask; altering the payload requires fresh /review and /authorize.",
    )
    manual_document_type: Stage3SupportedCategoryLiteral | None = Field(
        default=None,
        description="Optional explicit supported category override during Checkpoint A authorization.",
    )
    confirm_semantic_suggestion: bool = Field(
        default=False,
        description="If true during Checkpoint A, auto-proceeds if Gemini fallback returns a supported suggestion (else pauses at classification_confirmation).",
    )


class ConfirmClassificationRequest(BaseModel):
    """Explicit confirmation or manual override after Gemini semantic classification suggestion."""

    confirm_suggested_label: bool = Field(
        default=True,
        description="True confirms the suggested Gemini label; False retains Unknown cleanly.",
    )
    manual_document_type: Stage3ConfirmCategoryLiteral | None = Field(
        default=None,
        description="Optional explicit supported document category (or 'Unknown') overriding Gemini suggestion.",
    )


class WorkflowStatusResponse(BaseModel):
    """Unified, privacy-safe HTTP representation of the Stage 3 resumable document analysis workflow."""

    api_request_id: str
    workflow_id: str
    workflow_status: str
    current_step: str
    fresh_review_required: bool = False
    original_classification: dict[str, Any] | None = None
    semantic_classification: dict[str, Any] | None = None
    selected_document_type: str
    classification_source: str
    pii_masking_result: dict[str, Any] | None = None
    privacy_review_status: dict[str, Any] | None = None
    structured_extraction: dict[str, Any] | None = None
    validation_result: dict[str, Any] | None = None
    document_summary: dict[str, Any] | None = None
    completed_steps: list[str] = Field(default_factory=list)
    pending_actions: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    processing_times: dict[str, float] = Field(default_factory=dict)
    expires_in_seconds: float | None = None
    anonymization_disclaimer: str = PRIVACY_REVIEW_DISCLAIMER
    manual_review_required: Literal[True] = True
    production_approved: Literal[False] = False
    extraction_quality_flags: list[str] = Field(default_factory=list)
    ocr_quality_report: dict[str, Any] | None = None


class WorkflowStartResponse(WorkflowStatusResponse):
    """Initial workflow response returning the scoped access token once alongside Checkpoint A state."""

    workflow_access_token: str = Field(
        ...,
        description="Scoped bearer/header token required as X-Workflow-Token for subsequent workflow requests.",
    )


class WorkflowDeleteResponse(BaseModel):
    """Confirmation of transient workflow cancellation and memory cleanup."""

    request_id: str
    workflow_id: str
    deleted: bool
    external_transmission_recallable: Literal[False] = False
    message: str
    production_approved: Literal[False] = False


Stage4CategoryLiteral = Literal["Invoice", "Receipt", "Resume", "Letter", "Form", "Unknown"]
RAGAnswerAPIStatusLiteral = Literal[
    "answered",
    "insufficient_evidence",
    "conflicting_evidence",
    "unavailable",
    "rejected",
]


class RAGReadyResponse(BaseModel):
    """Sanitized Stage 4 RAG readiness status (never exposes credentials or DSNs)."""

    status: Literal["ready", "disabled", "degraded"]
    rag_enabled: bool
    embedding_model_ready: bool
    embedding_model: str
    embedding_revision: str
    embedding_dimensions: int
    database_ready: bool
    database_configured: bool
    pgvector_installed: bool = False
    pgvector_version: str | None = None
    schema_ready: bool = False
    genai_enabled: bool
    api_key_configured: bool
    configured_gemini_model: str
    external_tracing_enabled: Literal[False] = False
    active_sessions: int = Field(ge=0)
    max_sessions: int = Field(ge=1)
    session_ttl_seconds: float = Field(gt=0.0)
    max_preparations_per_session: int = Field(ge=1)
    auth_mode: Literal["local_dev_ephemeral_session"] = "local_dev_ephemeral_session"
    production_approved: Literal[False] = False
    reason: str | None = None


class RAGSessionCreateRequest(BaseModel):
    """Optional configuration when opening a bounded local-development RAG session."""

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={"example": {"ttl_seconds": 1800.0}},
    )

    ttl_seconds: float | None = Field(
        default=None,
        gt=10.0,
        le=7200.0,
        description="Optional custom session TTL in seconds (capped at 7200s).",
    )


class RAGSessionCreateResponse(BaseModel):
    """Protected local-dev RAG session credentials returned once upon creation."""

    request_id: str
    session_id: str
    owner_id: str
    session_access_token: str = Field(
        ...,
        description="Scoped session token required as X-RAG-Session-Token alongside X-RAG-Session-ID.",
    )
    token_headers: tuple[str, str] = ("X-RAG-Session-ID", "X-RAG-Session-Token")
    expires_in_seconds: float = Field(gt=0.0)
    auth_mode: Literal["local_dev_ephemeral_session"] = "local_dev_ephemeral_session"
    session_policy_note: str
    production_approved: Literal[False] = False


class RAGDocumentSummarySchema(BaseModel):
    """Privacy-masked document record persisted in PostgreSQL/pgvector."""

    document_id: str
    owner_id: str
    document_name: str
    document_category: Stage4CategoryLiteral
    content_hash: str
    chunk_count: int = Field(ge=0)
    created_at: str


class RAGDocumentIndexResponse(BaseModel):
    """Outcome of multipart document extraction, classification, masking, chunking, and pgvector indexing."""

    request_id: str
    status: Literal["success"] = "success"
    document: RAGDocumentSummarySchema
    is_duplicate: bool
    classification: DocumentClassificationSummary
    embedding_model: str
    embedding_dimensions: int
    pii_entities_masked: int = Field(ge=0)
    privacy_warnings: list[str] = Field(default_factory=list)
    processing_time_ms: float = Field(ge=0.0)
    production_approved: Literal[False] = False
    extraction_quality_flags: list[str] = Field(default_factory=list)
    ocr_quality_report: dict[str, Any] | None = None


class RAGDocumentListResponse(BaseModel):
    """Owner-scoped list of indexed documents."""

    request_id: str
    owner_id: str
    total_documents: int = Field(ge=0)
    documents: list[RAGDocumentSummarySchema] = Field(default_factory=list)
    production_approved: Literal[False] = False


class RAGDocumentDetailResponse(BaseModel):
    """Owner-scoped single document metadata lookup."""

    request_id: str
    document: RAGDocumentSummarySchema
    production_approved: Literal[False] = False


class RAGDocumentDeleteResponse(BaseModel):
    """Confirmation of PostgreSQL document deletion and cascade chunk/embedding removal."""

    request_id: str
    document_id: str
    deleted: bool
    chunks_removed_via_cascade: Literal[True] = True
    pending_preparations_invalidated: int = Field(default=0, ge=0)
    message: str
    production_approved: Literal[False] = False


class RAGSearchRequest(BaseModel):
    """Owner-scoped local semantic similarity search request."""

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "example": {
                "query": "What is the total tuition amount paid and balance due?",
                "top_k": 5,
                "min_score": 0.30,
                "document_category": "Receipt",
            }
        },
    )

    query: str = Field(..., min_length=1, max_length=2000)
    top_k: int = Field(default=5, ge=1, le=20)
    min_score: float = Field(default=0.30, ge=-1.0, le=1.0)
    max_context_chars: int = Field(default=6000, ge=200, le=24_000)
    document_id: str | None = Field(default=None, max_length=96)
    document_category: Stage4CategoryLiteral | None = None


class RAGSearchMatchSchema(BaseModel):
    """Single masked chunk returned from local PostgreSQL/pgvector exact cosine similarity search."""

    chunk_id: str
    document_id: str
    document_name: str
    document_category: Stage4CategoryLiteral
    chunk_index: int = Field(ge=0)
    chunk_text: str
    similarity_score: float = Field(ge=-1.0, le=1.0)
    page_number: int | None = None
    char_start: int | None = None
    char_end: int | None = None
    offset_scope: str
    untrusted_content: Literal[True] = True


class RAGSearchResponse(BaseModel):
    """Local pgvector semantic search results without calling external LLMs."""

    request_id: str
    query_sha256: str
    total_matches: int = Field(ge=0)
    has_sufficient_evidence: bool
    matches: list[RAGSearchMatchSchema] = Field(default_factory=list)
    retrieval_statistics: dict[str, Any]
    privacy_warnings: list[str] = Field(default_factory=list)
    production_approved: Literal[False] = False


class RAGQAPrepareRequest(BaseModel):
    """Step 1 RAG Q&A request: retrieve owner-scoped chunks and prepare privacy-reviewed payload."""

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "example": {
                "question": "How much tuition fee was paid in total?",
                "top_k": 5,
                "min_score": 0.30,
                "document_category": "Receipt",
                "caller_redactions": [],
            }
        },
    )

    question: str = Field(..., min_length=1, max_length=2000)
    top_k: int = Field(default=5, ge=1, le=20)
    min_score: float = Field(default=0.30, ge=-1.0, le=1.0)
    max_context_chars: int = Field(default=6000, ge=200, le=24_000)
    document_id: str | None = Field(default=None, max_length=96)
    document_category: Stage4CategoryLiteral | None = None
    caller_redactions: list[str] = Field(default_factory=list, max_length=32)


class RAGQAPrepareResponse(BaseModel):
    """Exact sanitized Q&A payload and SHA-256 fingerprint awaiting explicit authorization."""

    request_id: str
    preparation_id: str
    owner_id: str
    sanitized_question: str
    sanitized_context: str
    proposed_outbound_payload: str
    payload_sha256: str
    question_sha256: str
    context_sha256: str
    permitted_operation: Literal["rag_grounded_qa"] = "rag_grounded_qa"
    document_ids: list[str] = Field(default_factory=list)
    has_sufficient_evidence: bool
    retrieval_statistics: dict[str, Any]
    privacy_warnings: list[str] = Field(default_factory=list)
    expires_in_seconds: float = Field(ge=0.0)
    review_required: Literal[True] = True
    production_approved: Literal[False] = False


class RAGQAAuthorizeRequest(BaseModel):
    """Step 2 RAG Q&A request: confirm exact outbound payload SHA-256 or reject transmission."""

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "example": {
                "approved": True,
                "expected_payload_sha256": "0000000000000000000000000000000000000000000000000000000000000000",
            }
        },
    )

    approved: bool = Field(..., description="Must be true to permit Gemini transmission.")
    expected_payload_sha256: str = Field(
        ...,
        min_length=64,
        max_length=64,
        pattern=r"^[0-9a-f]{64}$",
        description="Exact payload_sha256 returned by POST /api/v1/rag/qa/prepare.",
    )


class RAGAnswerCitationSchema(BaseModel):
    """Verified citation referencing a retrieved masked chunk."""

    document_id: str
    document_name: str
    document_category: Stage4CategoryLiteral
    chunk_id: str
    page_number: int | None = None
    supporting_quote: str
    similarity_score: float = Field(ge=-1.0, le=1.0)
    citation_verified: bool = True
    untrusted_content: Literal[True] = True


class RAGQAAuthorizeResponse(BaseModel):
    """Grounded Gemini answer with verified citations and timing diagnostics."""

    request_id: str
    preparation_id: str
    question: str
    answer: str
    answer_status: RAGAnswerAPIStatusLiteral
    citations: list[RAGAnswerCitationSchema] = Field(default_factory=list)
    rejected_citations_count: int = Field(default=0, ge=0)
    retrieval_statistics: dict[str, Any]
    retrieval_time_ms: float = Field(ge=0.0)
    generation_time_ms: float = Field(ge=0.0)
    total_processing_time_ms: float = Field(ge=0.0)
    privacy_authorization_status: str
    authorization_sha256: str | None = None
    model_version: str | None = None
    warnings: list[str] = Field(default_factory=list)
    citation_validation_disclaimer: str
    production_approved: Literal[False] = False


class RAGQACancelResponse(BaseModel):
    """Confirmation of pending question-preparation cancellation."""

    request_id: str
    preparation_id: str
    cancelled: bool
    message: str
    production_approved: Literal[False] = False


# =============================================================================
# Stage 5 — Agentic Workflow (LangGraph + Google ADK) Schemas
# =============================================================================

AgentWorkflowIntentLiteral = Literal[
    "document_classification",
    "privacy_inspection",
    "privacy_masking",
    "privacy_inspection_and_masking",
    "document_analysis_and_validation",
    "document_indexing",
    "document_search",
    "grounded_question_answering",
    "combined_document_analysis",
]

AgentMaskingModeLiteral = Literal["entity_replacement", "partial_masking", "complete_redaction"]


class AgentReadyResponse(BaseModel):
    """Sanitized Stage 5 readiness report without exposing credentials or DSNs."""

    status: Literal["disabled", "ready", "degraded"]
    agent_enabled: bool
    adk_enabled: bool
    orchestrator_ready: bool
    stage1_ready: bool
    stage2_ready: bool
    stage3_ready: bool
    stage4_ready: bool
    rag_enabled: bool
    genai_enabled: bool
    api_key_configured: bool
    configured_gemini_model: str
    external_tracing_enabled: Literal[False] = False
    max_tool_executions: int = Field(ge=1)
    max_workflow_duration_seconds: float = Field(gt=0.0)
    approval_expiration_seconds: float = Field(gt=0.0)
    max_adk_attempts: int = Field(ge=1)
    active_workflows: int = Field(ge=0)
    active_sessions: int = Field(ge=0)
    max_sessions: int = Field(ge=1)
    session_ttl_seconds: float = Field(gt=0.0)
    auth_mode: Literal["local_dev_ephemeral_session"] = "local_dev_ephemeral_session"
    production_approved: Literal[False] = False
    reason: str | None = None


class AgentSessionCreateRequest(BaseModel):
    """Optional TTL configuration when creating a protected Stage 5 local-dev session."""

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={"example": {"ttl_seconds": 1800.0}},
    )

    ttl_seconds: float | None = Field(
        default=None,
        gt=10.0,
        le=7200.0,
        description="Optional custom session TTL in seconds (capped at 7200s).",
    )


class AgentSessionCreateResponse(BaseModel):
    """Protected local-dev session credentials shared safely with Stage 4 ownership scope."""

    request_id: str
    session_id: str
    owner_id: str
    session_access_token: str = Field(
        ...,
        description="Scoped session token required as X-Agent-Session-Token alongside X-Agent-Session-ID.",
    )
    token_headers: tuple[str, str] = ("X-Agent-Session-ID", "X-Agent-Session-Token")
    expires_in_seconds: float = Field(gt=0.0)
    auth_mode: Literal["local_dev_ephemeral_session"] = "local_dev_ephemeral_session"
    session_policy_note: str
    production_approved: Literal[False] = False


class AgentWorkflowStartRequest(BaseModel):
    """JSON body payload for starting an agent workflow (natural language or explicit intent)."""

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "example": {
                "user_request": "Classify this invoice and check for sensitive PII.",
                "text": "INVOICE INV-101 Total USD 250.00",
                "masking_mode": "entity_replacement",
            }
        },
    )

    user_request: str | None = Field(default=None, max_length=4000)
    explicit_intent: AgentWorkflowIntentLiteral | None = None
    text: str | None = Field(default=None, max_length=100_000)
    query: str | None = Field(default=None, max_length=2000)
    document_id: str | None = Field(default=None, max_length=96)
    document_name: str | None = Field(default=None, max_length=160)
    document_category: Stage4CategoryLiteral | None = None
    manual_category_override: Stage3ConfirmCategoryLiteral | None = None
    masking_mode: AgentMaskingModeLiteral = "entity_replacement"
    caller_redactions: list[str] = Field(default_factory=list, max_length=32)
    include_summary_checkpoint: bool = False


class AgentPendingApprovalSchema(BaseModel):
    """Non-sensitive pending human approval checkpoint descriptor."""

    gate_type: str
    reference_id: str
    permitted_operation: str
    payload_sha256: str
    suggested_label: str | None = None
    privacy_warnings: list[str] = Field(default_factory=list)
    blocking_concerns: list[str] = Field(default_factory=list)
    expires_in_seconds: float | None = None
    reason: str
    review_required: Literal[True] = True


class AgentWorkflowResponse(BaseModel):
    """Privacy-safe structured API response returning only fields relevant to the workflow."""

    request_id: str
    workflow_id: str
    status: str
    detected_intent: str | None = None
    executed_tools: list[str] = Field(default_factory=list)
    fresh_review_required: bool | None = None
    classification_result: dict[str, Any] | None = None
    privacy_review_status: dict[str, Any] | None = None
    pii_result: dict[str, Any] | None = None
    extraction_result: dict[str, Any] | None = None
    validation_result: dict[str, Any] | None = None
    summary_result: dict[str, Any] | None = None
    indexing_result: dict[str, Any] | None = None
    search_result: dict[str, Any] | None = None
    qa_result: dict[str, Any] | None = None
    adk_recommendation: dict[str, Any] | None = None
    verified_citations: list[dict[str, Any]] | None = None
    pending_approval: AgentPendingApprovalSchema | None = None
    clarification_required: bool | None = None
    clarification_message: str | None = None
    processing_time_ms: float = Field(ge=0.0)
    warnings: list[str] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)
    checkpoint_cleaned_up: bool = False
    production_approved: Literal[False] = False
    extraction_quality_flags: list[str] = Field(default_factory=list)
    ocr_quality_report: dict[str, Any] | None = None


class AgentWorkflowReviewResponse(BaseModel):
    """Exact sanitized outbound preview, SHA-256 hash, checkpoint ID, and privacy warnings awaiting approval."""

    request_id: str
    workflow_id: str
    gate_type: str
    checkpoint_id: str
    permitted_operation: str
    payload_sha256: str
    proposed_outbound_payload: str
    suggested_label: str | None = None
    privacy_warnings: list[str] = Field(default_factory=list)
    blocking_concerns: list[str] = Field(default_factory=list)
    expires_in_seconds: float | None = None
    reason: str
    anonymization_disclaimer: str = PRIVACY_REVIEW_DISCLAIMER
    review_required: Literal[True] = True
    production_approved: Literal[False] = False


class AgentWorkflowResumeRequest(BaseModel):
    """Explicit human authorization, rejection, classification override, or redaction update."""

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "example": {
                "approved": True,
                "expected_payload_sha256": "0000000000000000000000000000000000000000000000000000000000000000",
                "confirm_semantic_suggestion": True,
                "additional_redactions": [],
            }
        },
    )

    approved: bool = Field(..., description="True authorizes the pending step; False rejects cleanly.")
    expected_payload_sha256: str = Field(
        ...,
        min_length=64,
        max_length=64,
        pattern=r"^[0-9a-f]{64}$",
        description="Exact 64-char SHA-256 fingerprint returned by GET /api/v1/agents/workflows/{workflow_id}/review.",
    )
    manual_category_override: Stage3ConfirmCategoryLiteral | None = Field(
        default=None,
        description="Optional explicit document category correction.",
    )
    confirm_semantic_suggestion: bool = Field(
        default=False,
        description="Whether to confirm the Stage 3 semantic classification suggestion (never auto-confirmed unless requested).",
    )
    additional_redactions: list[str] = Field(
        default_factory=list,
        max_length=32,
        description="Optional literal substrings to redact before transmission; forces fresh /review when payload changes.",
    )


class AgentWorkflowCancelResponse(BaseModel):
    """Confirmation of agent workflow cancellation and checkpoint/artifact cleanup."""

    request_id: str
    workflow_id: str
    cancelled: bool
    checkpoint_cleaned_up: bool
    message: str
    production_approved: Literal[False] = False


# =====================================================================
# Stage 6 — Phase 6.2 Authentication, Sessions, & Persistent History
# =====================================================================

_SIMPLE_EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


def _normalize_and_validate_email(value: str) -> str:
    cleaned = str(value or "").strip().lower()
    if not cleaned or len(cleaned) > 254 or not _SIMPLE_EMAIL_RE.match(cleaned):
        raise ValueError("Enter a valid email address.")
    return cleaned


class AuthRegisterRequest(BaseModel):
    """User registration request payload."""

    model_config = ConfigDict(extra="forbid")

    full_name: str = Field(..., min_length=2, max_length=120)
    email: str = Field(..., min_length=5, max_length=254)
    password: str = Field(..., min_length=8, max_length=1024)

    @field_validator("full_name")
    @classmethod
    def _clean_full_name(cls, v: str) -> str:
        cleaned = " ".join(str(v or "").split())
        if len(cleaned) < 2:
            raise ValueError("Full name must be at least 2 characters.")
        return cleaned

    @field_validator("email")
    @classmethod
    def _clean_email(cls, v: str) -> str:
        return _normalize_and_validate_email(v)

    @field_validator("password")
    @classmethod
    def _validate_password_strength(cls, v: str) -> str:
        if not v or len(v) < 8:
            raise ValueError("Password must be at least 8 characters.")
        if not v.strip():
            raise ValueError("Password cannot be only whitespace.")
        return v


class AuthLoginRequest(BaseModel):
    """User sign-in request payload."""

    model_config = ConfigDict(extra="forbid")

    email: str = Field(..., min_length=5, max_length=254)
    password: str = Field(..., min_length=1, max_length=1024)

    @field_validator("email")
    @classmethod
    def _clean_email(cls, v: str) -> str:
        return _normalize_and_validate_email(v)


class AuthProfileUpdateRequest(BaseModel):
    """Authenticated user profile and preferences update payload."""

    model_config = ConfigDict(extra="forbid")

    full_name: str | None = Field(default=None, min_length=2, max_length=120)
    preferences: dict[str, Any] | None = Field(default=None)

    @field_validator("full_name")
    @classmethod
    def _clean_optional_name(cls, v: str | None) -> str | None:
        if v is None:
            return None
        cleaned = " ".join(str(v).split())
        if len(cleaned) < 2:
            raise ValueError("Full name must be at least 2 characters.")
        return cleaned


class AuthChangePasswordRequest(BaseModel):
    """Password change request requiring current password verification."""

    model_config = ConfigDict(extra="forbid")

    current_password: str = Field(..., min_length=1, max_length=1024)
    new_password: str = Field(..., min_length=8, max_length=1024)

    @field_validator("new_password")
    @classmethod
    def _validate_new_password(cls, v: str) -> str:
        if not v or len(v) < 8:
            raise ValueError("New password must be at least 8 characters.")
        if not v.strip():
            raise ValueError("New password cannot be only whitespace.")
        return v


class AuthUserProfileSchema(BaseModel):
    """Authenticated user representation safe for API & UI consumption."""

    user_id: str
    full_name: str
    email: str
    account_status: str
    preferences: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime
    updated_at: datetime


class AuthSessionResponse(BaseModel):
    """Authenticated session response returned on registration or login."""

    request_id: str
    session_id: str
    access_token: str
    token_type: Literal["Bearer"] = "Bearer"
    expires_in_seconds: float = Field(gt=0.0)
    expires_at: datetime
    user: AuthUserProfileSchema


class AuthLogoutResponse(BaseModel):
    """Logout confirmation response."""

    request_id: str
    logged_out: bool
    session_id: str
    message: str


class AuthChangePasswordResponse(BaseModel):
    """Confirmation that password changed and existing sessions were revoked."""

    request_id: str
    password_changed: bool
    revoked_sessions_count: int = Field(ge=0)
    reauthentication_required: Literal[True] = True
    message: str


class DashboardCategoryStatSchema(BaseModel):
    """Real category breakdown item computed from PostgreSQL documents."""

    category: str
    document_count: int = Field(ge=0)
    chunk_count: int = Field(ge=0)


class DashboardDocumentItemSchema(BaseModel):
    """Persistent indexed document summary row scoped to the authenticated user."""

    document_id: str
    document_name: str
    document_category: str
    chunk_count: int = Field(ge=0)
    created_at: datetime | None = None


class DashboardHistoryItemSchema(BaseModel):
    """Persistent document processing history event scoped to the authenticated user."""

    history_id: str
    document_id: str | None = None
    document_name: str
    operation_type: str
    document_category: str
    processing_status: str
    pii_entities_masked: int = Field(ge=0)
    chunk_count: int = Field(ge=0)
    created_at: datetime


class DashboardSummaryResponse(BaseModel):
    """Real authenticated workspace statistics queried from PostgreSQL."""

    request_id: str
    user_id: str
    total_documents: int = Field(ge=0)
    total_chunks: int = Field(ge=0)
    total_history_events: int = Field(ge=0)
    total_pii_entities_masked: int = Field(default=0, ge=0)
    categories: list[DashboardCategoryStatSchema] = Field(default_factory=list)
    recent_documents: list[DashboardDocumentItemSchema] = Field(default_factory=list)
    recent_history: list[DashboardHistoryItemSchema] = Field(default_factory=list)
    backend_ready: bool = True
    database_ready: bool = True
    production_approved: Literal[False] = False


# --- Stage 6 Phase 6.5.3.2: Permanent PDF & Image Redaction Schemas ---


RedactionExportFormatLiteral = Literal["auto", "pdf", "png", "tiff"]


class RedactionRegionSchema(BaseModel):
    """Privacy-safe bounding box & metadata for a reviewable auto-detected or manual redaction region."""

    region_id: str
    page: int = Field(ge=1)
    entity_category: str
    base_label: str
    bbox_norm: list[float] = Field(min_length=4, max_length=4)
    rects_norm: list[list[float]] = Field(default_factory=list)
    source: Literal["auto", "manual"]
    detection_method: str
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    selected: bool = True
    localized: bool = True
    localization_warning: str | None = None
    multiline: bool = False
    char_start: int | None = None
    char_end: int | None = None
    note: str | None = None


class ManualRedactionBoxInput(BaseModel):
    """Normalized [x0, y0, x1, y1] rectangular region manually specified by the reviewer."""

    page: int = Field(ge=1)
    x0_norm: float = Field(ge=0.0, le=1.0)
    y0_norm: float = Field(ge=0.0, le=1.0)
    x1_norm: float = Field(ge=0.0, le=1.0)
    y1_norm: float = Field(ge=0.0, le=1.0)
    entity_category: str = Field(default="MANUAL_REDACTED", max_length=40)
    note: str | None = Field(default=None, max_length=120)


class RedactionRegionUpdateRequest(BaseModel):
    """Update region selections, add manual rectangular boxes, or remove existing boxes."""

    selected_region_ids: list[str] | None = Field(
        default=None,
        description="Optional full list of region_ids that should be selected (replaces prior selections).",
    )
    select_all: bool | None = Field(
        default=None,
        description="Optional bulk toggle selecting or deselecting all regions.",
    )
    add_manual_boxes: list[ManualRedactionBoxInput] = Field(default_factory=list)
    remove_region_ids: list[str] = Field(default_factory=list)


class RedactionVerificationReportSchema(BaseModel):
    """Independent post-export integrity verification summary (never guarantees missed-PII absence)."""

    verified: bool
    verification_status: Literal["verified", "failed"]
    selected_regions_count: int = Field(ge=0)
    all_document_pii_guaranteed_removed: Literal[False] = False
    failures: list[str] = Field(default_factory=list)
    affected_pages_requiring_raster: list[int] = Field(default_factory=list)
    checks: dict[str, Any] = Field(default_factory=dict)
    guarantee_notice: str


class RedactionSummarySchema(BaseModel):
    """Aggregated non-sensitive counts for the document redaction workspace."""

    total_detected_entities: int = Field(ge=0)
    total_localized_regions: int = Field(ge=0)
    selected_regions_count: int = Field(ge=0)
    manual_regions_count: int = Field(ge=0)
    unresolved_detections_count: int = Field(ge=0)
    pages_processed: int = Field(ge=0)


class RedactionSessionResponse(BaseModel):
    """Privacy-safe response describing a stateful local document redaction session."""

    request_id: str
    redaction_id: str
    filename: str
    file_format: str
    extraction_method: str
    page_count: int = Field(ge=1)
    original_sha256: str
    plan_sha256: str
    review_version: int = Field(ge=1)
    supported_export_formats: list[str] = Field(default_factory=list)
    default_export_format: str
    regions: list[RedactionRegionSchema] = Field(default_factory=list)
    unresolved_entities: list[dict[str, Any]] = Field(default_factory=list)
    summary: RedactionSummarySchema
    download_ready: bool = False
    export_format: str | None = None
    export_filename: str | None = None
    export_mime_type: str | None = None
    export_mode: str | None = None
    verification_report: RedactionVerificationReportSchema | None = None
    extraction_quality_flags: list[str] = Field(default_factory=list)
    ocr_quality_report: dict[str, Any] | None = None
    warnings: list[str] = Field(default_factory=list)
    expires_in_seconds: float = Field(ge=0.0)
    review_notice: str = (
        "Automatic detection may miss sensitive information. Review every page, verify manual or "
        "unresolved entries, and inspect previews before generating or sharing the redacted file."
    )
    local_only: Literal[True] = True
    production_approved: Literal[False] = False


class RedactionGenerateRequest(BaseModel):
    """Explicit confirmation payload bound to exact document and redaction-plan SHA-256 digests."""

    confirmed: bool = Field(..., description="Must be True to explicitly confirm permanent redaction.")
    expected_original_sha256: str = Field(..., min_length=64, max_length=64)
    expected_plan_sha256: str = Field(..., min_length=64, max_length=64)
    export_format: RedactionExportFormatLiteral = "auto"


class RedactionGenerateResponse(BaseModel):
    """Outcome of permanent local redaction generation and independent verification."""

    request_id: str
    redaction_id: str
    review_version: int = Field(ge=1)
    plan_sha256: str
    download_ready: bool
    export_format: str
    export_filename: str
    export_mime_type: str
    export_mode: str
    export_bytes_len: int = Field(ge=0)
    verification_report: RedactionVerificationReportSchema
    processing_time_ms: float = Field(ge=0.0)
    local_only: Literal[True] = True
    production_approved: Literal[False] = False


class RedactionDeleteResponse(BaseModel):
    """Confirmation of transient redaction session cancellation and memory wipe."""

    request_id: str
    redaction_id: str
    cleared: bool = True
    message: str
