"""Standardized Pydantic request and response schemas for DocuSafe AI API."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


CONFIDENCE_DISCLAIMER = (
    "Model confidence is an estimated baseline score, not a guarantee of correctness, "
    "document authenticity, or supported-category membership."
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
