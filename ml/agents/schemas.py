"""Typed Pydantic schemas for Stage 5 Phase 5.1 shared agent state and controlled tool contracts."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

WorkflowIntentLiteral = Literal[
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

WorkflowLifecycleStatusLiteral = Literal[
    "pending",
    "running",
    "awaiting_approval",
    "completed",
    "partial_success",
    "clarification_required",
    "cancelled",
    "failed",
]

ToolPermissionLiteral = Literal[
    "local_read",
    "local_transform",
    "external_prepare_only",
]

MaskingModeLiteral = Literal["entity_replacement", "partial_masking", "complete_redaction"]


class TrustedAgentContext(BaseModel):
    """Server-side owner/session context injected by the host application, never by tool inputs."""

    model_config = ConfigDict(extra="forbid")

    workflow_id: str = Field(min_length=4, max_length=96)
    owner_id: str = Field(min_length=1, max_length=128)
    session_id: str | None = Field(default=None, max_length=128)
    auth_verified: bool = True
    human_approval_granted: Literal[False] = False
    manual_category_override: str | None = Field(default=None, max_length=32)


class DocumentReferenceState(BaseModel):
    """Privacy-safe reference entry for an in-session or indexed document (zero raw text)."""

    document_ref_id: str = Field(min_length=1, max_length=96)
    indexed_document_id: str | None = Field(default=None, max_length=96)
    document_name: str = Field(min_length=1, max_length=160)
    document_category: str = "Unknown"
    source_sha256: str = Field(min_length=64, max_length=64)
    chunk_count: int = Field(default=0, ge=0)
    has_prepared_cleaned_text: bool = False
    has_prepared_masked_text: bool = False
    has_extracted_fields: bool = False


class ClassificationStateSummary(BaseModel):
    """Sanitized Stage 1 classification & uncertainty tracking inside shared agent state."""

    predicted_label: str
    candidate_known_class: str | None = None
    estimated_confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    confidence_is_calibrated: Literal[False] = False
    probability_margin: float | None = Field(default=None, ge=0.0, le=1.0)
    accepted: bool
    rejection_reasons: list[str] = Field(default_factory=list)
    manual_review_recommended: bool = True
    uncertainty_preserved: Literal[True] = True
    manual_category_override: str | None = None
    structural_conflict_detected: bool = False
    conflicting_evidence: list[str] = Field(default_factory=list)
    structural_advisory_note: str | None = None
    structural_assessment: dict[str, Any] | None = None


class AgentPrivacyReviewState(BaseModel):
    """Privacy & human-approval checkpoint status carried across agent steps."""

    pii_inspected: bool = False
    pii_masked: bool = False
    total_entities_detected: int = Field(default=0, ge=0)
    total_entities_masked: int = Field(default=0, ge=0)
    uncertain_detections: int = Field(default=0, ge=0)
    review_required: bool = True
    external_payload_prepared: bool = False
    external_payload_sha256: str | None = Field(default=None, min_length=64, max_length=64)
    human_approval_granted: bool = False
    approval_gate: str | None = None
    privacy_scope: str | None = None
    stats_available: bool = False
    previously_masked_content: bool = False
    saved_chunks_reviewed: int | None = None
    newly_detected_in_question: int | None = None
    newly_masked_in_question: int | None = None
    uncertain_in_question: int | None = None


class PendingHumanApprovalState(BaseModel):
    """Explicit server-held human review pause awaiting authorization before external Gemini calls."""

    gate_type: Literal[
        "adk_intent_interpretation",
        "stage3_checkpoint_a",
        "stage3_classification_confirmation",
        "stage3_checkpoint_b",
        "stage4_rag_qa",
    ]
    reference_id: str = Field(min_length=1, max_length=96)
    permitted_operation: str
    payload_sha256: str = Field(min_length=64, max_length=64)
    sanitized_preview: str = ""
    suggested_label: str | None = None
    privacy_warnings: list[str] = Field(default_factory=list)
    blocking_concerns: list[str] = Field(default_factory=list)
    expires_in_seconds: float | None = Field(default=None, ge=0.0)
    reason: str


class ToolExecutionRecord(BaseModel):
    """Privacy-safe execution audit log entry stored in AgentWorkflowState (no raw text/PII)."""

    execution_id: str
    tool_name: str
    permission: ToolPermissionLiteral
    success: bool
    error_code: str | None = None
    summary: str
    input_sha256: str = Field(min_length=64, max_length=64)
    reused_prepared_data: bool = False
    elapsed_ms: float = Field(ge=0.0)


class AgentWorkflowState(BaseModel):
    """Shared privacy-safe agent workflow state ready for Phase 5.2 LangGraph & ADK integration."""

    model_config = ConfigDict(extra="forbid")

    workflow_id: str = Field(min_length=4, max_length=96)
    trusted_scope: TrustedAgentContext
    user_intent: WorkflowIntentLiteral
    selected_operation: str | None = None
    status: WorkflowLifecycleStatusLiteral = "pending"
    document_references: list[DocumentReferenceState] = Field(default_factory=list)
    classification_result: ClassificationStateSummary | None = None
    privacy_review_status: AgentPrivacyReviewState = Field(default_factory=AgentPrivacyReviewState)
    tool_execution_history: list[ToolExecutionRecord] = Field(default_factory=list)
    pending_human_approval: PendingHumanApprovalState | None = None
    final_result: dict[str, Any] | None = None
    errors: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    tool_execution_count: int = Field(default=0, ge=0)
    max_tool_executions: int = Field(default=8, ge=1)
    created_at_monotonic: float
    updated_at_monotonic: float
    production_approved: Literal[False] = False


# ---------------------------------------------------------------------------
# Strict Typed Tool Input / Output Schemas (extra="forbid", zero owner_id)
# ---------------------------------------------------------------------------


class ClassifyDocumentInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    text: str | None = Field(default=None, min_length=1, max_length=100_000)
    document_ref_id: str | None = Field(default=None, max_length=96)
    document_name: str | None = Field(default=None, max_length=160)
    manual_category_override: str | None = Field(default=None, max_length=32)


class ClassifyDocumentOutput(BaseModel):
    document_ref_id: str
    predicted_label: str
    candidate_known_class: str | None = None
    confidence: float | None = None
    confidence_is_calibrated: Literal[False] = False
    probability_margin: float | None = None
    accepted: bool
    rejection_reasons: list[str] = Field(default_factory=list)
    manual_review_recommended: bool
    effective_category: str
    model_version: str
    reused_prepared_data: bool = False
    processing_time_ms: float = Field(ge=0.0)


class DetectPIIInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    text: str | None = Field(default=None, min_length=1, max_length=100_000)
    document_ref_id: str | None = Field(default=None, max_length=96)
    include_indian_pii: bool = True


class DetectPIIOutput(BaseModel):
    document_ref_id: str
    detection_mode: str
    total_detected_entities: int = Field(ge=0)
    entity_counts_by_category: dict[str, int] = Field(default_factory=dict)
    supplemental_indian_pii_counts: dict[str, int] = Field(default_factory=dict)
    uncertain_detections: int = Field(ge=0)
    review_required: bool
    review_reasons: list[str] = Field(default_factory=list)
    entities_metadata: list[dict[str, Any]] = Field(default_factory=list)
    reused_prepared_data: bool = False
    processing_time_ms: float = Field(ge=0.0)


class MaskPIIInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    text: str | None = Field(default=None, min_length=1, max_length=100_000)
    document_ref_id: str | None = Field(default=None, max_length=96)
    mode: MaskingModeLiteral = "entity_replacement"
    include_indian_pii: bool = True
    categories: list[str] | None = Field(default=None, max_length=16)


class MaskPIIOutput(BaseModel):
    document_ref_id: str
    mode: MaskingModeLiteral
    detection_mode: str
    total_masked_entities: int = Field(ge=0)
    entity_counts_by_category: dict[str, int] = Field(default_factory=dict)
    uncertain_detections: int = Field(ge=0)
    review_required: bool
    review_reasons: list[str] = Field(default_factory=list)
    masked_text: str
    disclaimer: str
    reused_prepared_data: bool = False
    processing_time_ms: float = Field(ge=0.0)


class PrepareDocumentAnalysisInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    text: str | None = Field(default=None, min_length=1, max_length=100_000)
    document_ref_id: str | None = Field(default=None, max_length=96)
    masking_mode: MaskingModeLiteral = "entity_replacement"
    mask_dates: bool = False
    mask_institution_names: bool = False
    caller_redactions: list[str] = Field(default_factory=list, max_length=32)


class PrepareDocumentAnalysisOutput(BaseModel):
    analysis_workflow_id: str
    document_ref_id: str
    workflow_status: str
    selected_document_type: str
    classification_source: str
    payload_sha256: str
    sanitized_preview: str
    privacy_warnings: list[str] = Field(default_factory=list)
    blocking_privacy_concerns: list[str] = Field(default_factory=list)
    review_required: Literal[True] = True
    external_transmission_executed: Literal[False] = False
    reused_prepared_data: bool = False


class ValidateDocumentInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    document_ref_id: str | None = Field(default=None, max_length=96)
    document_type: str | None = Field(default=None, max_length=32)
    extracted_fields: dict[str, Any] | None = None
    supporting_evidence: list[dict[str, Any]] = Field(default_factory=list, max_length=40)
    authorized_text: str | None = Field(default=None, max_length=100_000)


class ValidateDocumentOutput(BaseModel):
    document_type: str
    validation_status: str
    checks_passed: int = Field(ge=0)
    checks_failed: int = Field(ge=0)
    checks_warning: int = Field(ge=0)
    checks_not_checkable: int = Field(ge=0)
    evidence_verification_passed: bool
    issues: list[str] = Field(default_factory=list)
    missing_fields: list[str] = Field(default_factory=list)
    ambiguous_fields: list[str] = Field(default_factory=list)
    manual_review_required: Literal[True] = True
    non_authenticity_disclaimer: str
    reused_prepared_data: bool = False
    processing_time_ms: float = Field(ge=0.0)


class IndexDocumentInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    text: str | None = Field(default=None, min_length=1, max_length=100_000)
    pages: list[str] | None = Field(default=None, max_length=30)
    document_ref_id: str | None = Field(default=None, max_length=96)
    document_name: str | None = Field(default=None, max_length=160)
    document_category: str | None = Field(default=None, max_length=32)


class IndexDocumentOutput(BaseModel):
    document_id: str
    document_ref_id: str
    document_name: str
    document_category: str
    chunk_count: int = Field(ge=0)
    is_duplicate: bool
    embedding_dimensions: int
    reused_prepared_data: bool = False
    processing_time_ms: float = Field(ge=0.0)


class SearchDocumentsInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: str = Field(min_length=1, max_length=2000)
    top_k: int = Field(default=5, ge=1, le=20)
    min_score: float = Field(default=0.30, ge=-1.0, le=1.0)
    document_id: str | None = Field(default=None, max_length=96)
    document_category: str | None = Field(default=None, max_length=32)


class AgentSearchMatchSummary(BaseModel):
    chunk_id: str
    document_id: str
    document_name: str
    document_category: str
    page_number: int | None = None
    similarity_score: float = Field(ge=-1.0, le=1.0)
    chunk_text: str


class SearchDocumentsOutput(BaseModel):
    query_sha256: str
    total_matches: int = Field(ge=0)
    has_sufficient_evidence: bool
    scores_calibrated: Literal[False] = False
    matches: list[AgentSearchMatchSummary] = Field(default_factory=list)
    retrieval_time_ms: float = Field(ge=0.0)


class PrepareDocumentQAInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    question: str = Field(min_length=1, max_length=2000)
    top_k: int = Field(default=5, ge=1, le=20)
    min_score: float = Field(default=0.30, ge=-1.0, le=1.0)
    document_id: str | None = Field(default=None, max_length=96)
    document_category: str | None = Field(default=None, max_length=32)
    caller_redactions: list[str] = Field(default_factory=list, max_length=32)


class PrepareDocumentQAOutput(BaseModel):
    preparation_id: str
    sanitized_question: str
    payload_sha256: str
    document_ids: list[str] = Field(default_factory=list)
    has_sufficient_evidence: bool
    privacy_warnings: list[str] = Field(default_factory=list)
    expires_in_seconds: float = Field(ge=0.0)
    review_required: Literal[True] = True
    external_transmission_executed: Literal[False] = False


class ListDocumentsInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    category_filter: str | None = Field(default=None, max_length=32)


class AgentDocumentSummary(BaseModel):
    document_id: str
    document_name: str
    document_category: str
    chunk_count: int = Field(ge=0)
    created_at: str


class ListDocumentsOutput(BaseModel):
    total_documents: int = Field(ge=0)
    documents: list[AgentDocumentSummary] = Field(default_factory=list)


class AgentWorkflowResult(BaseModel):
    """Unified privacy-safe result returned by the Stage 5 LangGraph workflow orchestrator."""

    workflow_id: str
    detected_intent: str | None = None
    status: WorkflowLifecycleStatusLiteral
    executed_tools: list[str] = Field(default_factory=list)
    classification_result: ClassificationStateSummary | None = None
    privacy_review_status: AgentPrivacyReviewState = Field(default_factory=AgentPrivacyReviewState)
    pii_result: dict[str, Any] | None = None
    extraction_result: dict[str, Any] | None = None
    validation_result: dict[str, Any] | None = None
    summary_result: dict[str, Any] | None = None
    indexing_result: dict[str, Any] | None = None
    search_result: dict[str, Any] | None = None
    qa_result: dict[str, Any] | None = None
    adk_recommendation: dict[str, Any] | None = None
    verified_citations: list[dict[str, Any]] = Field(default_factory=list)
    pending_approval: PendingHumanApprovalState | None = None
    clarification_required: bool = False
    clarification_message: str | None = None
    processing_time_ms: float = Field(ge=0.0)
    warnings: list[str] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)
    checkpoint_cleaned_up: bool = False
    production_approved: Literal[False] = False


class WorkflowSecurityError(PermissionError):
    """Raised on unauthorized cross-owner, missing-scope, expired, or invalid-workflow access."""

    def __init__(self, error_code: str, message: str) -> None:
        self.error_code = error_code
        super().__init__(message)


class WorkflowCapacityError(RuntimeError):
    """Raised when bounded concurrent workflow worker slots are saturated."""
