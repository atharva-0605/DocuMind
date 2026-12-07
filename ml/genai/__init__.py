"""Stage 3 Generative AI (Gemini + LangChain) privacy preparation and semantic fallback."""

from ml.genai.classifier import (
    CANONICAL_SEMANTIC_LABELS,
    GeminiSemanticOutput,
    SemanticClassificationService,
    SemanticFallbackResult,
    should_run_semantic_fallback,
)
from ml.genai.client import (
    GeminiInvocationError,
    GeminiStructuredClient,
    GenAIConfigurationError,
    GenAIDisabledError,
)
from ml.genai.config import (
    DEFAULT_GENAI_TIMEOUT_SECONDS,
    DEFAULT_GEMINI_MODEL,
    GenAISettings,
    disable_external_tracing_env,
    resolve_genai_settings,
)
from ml.genai.privacy import (
    ExternalTransmissionAuthorization,
    PreparedExternalText,
    PrivacyAuthorizationError,
    PrivacyPreparationError,
    authorize_external_payload,
    prepare_text_for_external_genai,
    sanitize_external_references,
    verify_transmission_authorization,
)

__all__ = [
    "CANONICAL_SEMANTIC_LABELS",
    "DEFAULT_GEMINI_MODEL",
    "DEFAULT_GENAI_TIMEOUT_SECONDS",
    "ExternalTransmissionAuthorization",
    "GeminiInvocationError",
    "GeminiSemanticOutput",
    "GeminiStructuredClient",
    "GenAIConfigurationError",
    "GenAIDisabledError",
    "GenAISettings",
    "PreparedExternalText",
    "PrivacyAuthorizationError",
    "PrivacyPreparationError",
    "SemanticClassificationService",
    "SemanticFallbackResult",
    "authorize_external_payload",
    "disable_external_tracing_env",
    "prepare_text_for_external_genai",
    "resolve_genai_settings",
    "sanitize_external_references",
    "should_run_semantic_fallback",
    "verify_transmission_authorization",
]
