"""Deterministic Phase 5.2 intent resolution and workflow routing (no autonomous LLM routing)."""

from __future__ import annotations

import re
from dataclasses import dataclass

from ml.agents.schemas import WorkflowIntentLiteral

_INTENT_ALIASES: dict[str, WorkflowIntentLiteral] = {
    "classification": "document_classification",
    "classify": "document_classification",
    "document_classification": "document_classification",
    "privacy_inspection": "privacy_inspection",
    "inspect_pii": "privacy_inspection",
    "detect_pii": "privacy_inspection",
    "privacy_masking": "privacy_masking",
    "mask_pii": "privacy_masking",
    "privacy_inspection_and_masking": "privacy_inspection_and_masking",
    "document_analysis": "document_analysis_and_validation",
    "document_analysis_and_validation": "document_analysis_and_validation",
    "analyze": "document_analysis_and_validation",
    "validate": "document_analysis_and_validation",
    "document_indexing": "document_indexing",
    "index": "document_indexing",
    "document_search": "document_search",
    "search": "document_search",
    "document_qa": "grounded_question_answering",
    "qa": "grounded_question_answering",
    "grounded_question_answering": "grounded_question_answering",
    "combined_analysis": "combined_document_analysis",
    "combined_document_analysis": "combined_document_analysis",
}

_UNSUPPORTED_ACTION_RE = re.compile(
    r"\b(?:delete|drop|erase|purge|remove|shell|bash|powershell|cmd|sql|execute\s+code|send\s+email|upload\s+external|autonomous)\b",
    re.IGNORECASE,
)

_COMBINED_RE = re.compile(r"\b(?:combined|full\s+analysis|end[-\s]*to[-\s]*end|complete\s+analysis)\b", re.IGNORECASE)
_QA_RE = re.compile(r"\b(?:question|answer|ask|q&a|qa|according\s+to|explain|cite|citations)\b|\?", re.IGNORECASE)
_SEARCH_RE = re.compile(r"\b(?:search|find|lookup|retrieve|semantic\s+match|similar\s+chunks?)\b", re.IGNORECASE)
_INDEX_RE = re.compile(r"\b(?:index|store|save\s+to\s+(?:pgvector|postgres|vector)|ingest|embed)\b", re.IGNORECASE)
_ANALYZE_RE = re.compile(r"\b(?:analy[sz]e|extract|validate|summar(?:y|ize)|structured\s+data|verify\s+arithmetic)\b", re.IGNORECASE)
_MASK_RE = re.compile(r"\b(?:mask|redact|anonymi[sz]e|scrub)\b", re.IGNORECASE)
_INSPECT_PII_RE = re.compile(r"\b(?:pii|sensitive|personal\s+info|privacy\s+(?:inspect|scan|check|detect))\b", re.IGNORECASE)
_CLASSIFY_RE = re.compile(r"\b(?:classify|classification|categor(?:y|ize)|what\s+type\s+of\s+doc)\b", re.IGNORECASE)


@dataclass(frozen=True)
class IntentRoutingDecision:
    """Deterministic routing outcome before any tool or external preparation runs."""

    resolved_intent: WorkflowIntentLiteral | None
    planned_tools: tuple[str, ...]
    clarification_required: bool = False
    clarification_message: str | None = None
    unsupported: bool = False
    routing_reason: str = ""


def plan_tools_for_intent(intent: WorkflowIntentLiteral) -> tuple[str, ...]:
    """Return the controlled deterministic tool execution sequence for a validated intent."""
    if intent == "document_classification":
        return ("classify_document",)
    if intent == "privacy_inspection":
        return ("detect_pii",)
    if intent in ("privacy_masking", "privacy_inspection_and_masking"):
        return ("mask_pii",)
    if intent == "document_analysis_and_validation":
        return ("prepare_document_analysis",)
    if intent == "document_indexing":
        return ("classify_document", "mask_pii", "index_document")
    if intent == "document_search":
        return ("search_documents",)
    if intent == "grounded_question_answering":
        return ("prepare_document_qa",)
    if intent == "combined_document_analysis":
        return ("classify_document", "detect_pii", "prepare_document_analysis")
    return ()


def _plan_for_intent(intent: WorkflowIntentLiteral) -> tuple[str, ...]:
    return plan_tools_for_intent(intent)


def determine_workflow_intent(
    *,
    explicit_intent: str | None = None,
    user_request: str | None = None,
    has_document_input: bool = False,
    has_query_or_question: bool = False,
) -> IntentRoutingDecision:
    """Resolve explicit or keyword-matched intent deterministically; demand clarification on ambiguity."""
    if explicit_intent is not None and explicit_intent.strip():
        key = explicit_intent.strip().lower().replace("-", "_").replace(" ", "_")
        mapped = _INTENT_ALIASES.get(key)
        if mapped is None:
            return IntentRoutingDecision(
                resolved_intent=None,
                planned_tools=(),
                clarification_required=True,
                unsupported=True,
                clarification_message=(
                    f"Unsupported workflow intent {explicit_intent!r}. Supported workflows: "
                    "classification, privacy_inspection, privacy_masking, document_analysis, "
                    "document_indexing, document_search, grounded_question_answering, combined_analysis."
                ),
                routing_reason="explicit_intent_unsupported",
            )
        return _validate_required_inputs(mapped, has_document_input, has_query_or_question, "explicit_intent")

    req = (user_request or "").strip()
    if not req:
        return IntentRoutingDecision(
            resolved_intent=None,
            planned_tools=(),
            clarification_required=True,
            clarification_message=(
                "No explicit workflow intent or clear request text was provided. Please specify whether "
                "you want classification, privacy inspection/masking, document analysis, indexing, search, or Q&A."
            ),
            routing_reason="empty_request",
        )

    if _UNSUPPORTED_ACTION_RE.search(req):
        return IntentRoutingDecision(
            resolved_intent=None,
            planned_tools=(),
            clarification_required=True,
            unsupported=True,
            clarification_message=(
                "Requested action appears destructive or outside controlled document tools (deletion, shell, "
                "or autonomous execution is disallowed). Please choose a supported Stage 1-4 workflow."
            ),
            routing_reason="disallowed_or_unsupported_action",
        )

    # Evaluate deterministic keyword signals
    if _COMBINED_RE.search(req):
        return _validate_required_inputs("combined_document_analysis", has_document_input, has_query_or_question, "keyword_combined")

    matched: list[tuple[WorkflowIntentLiteral, str]] = []
    if _INDEX_RE.search(req):
        matched.append(("document_indexing", "keyword_index"))
    if _QA_RE.search(req) and (has_query_or_question or not has_document_input):
        matched.append(("grounded_question_answering", "keyword_qa"))
    if _SEARCH_RE.search(req) and "grounded_question_answering" not in [m[0] for m in matched]:
        matched.append(("document_search", "keyword_search"))
    if _ANALYZE_RE.search(req):
        matched.append(("document_analysis_and_validation", "keyword_analyze"))
    if _MASK_RE.search(req):
        matched.append(("privacy_masking", "keyword_mask"))
    elif _INSPECT_PII_RE.search(req):
        matched.append(("privacy_inspection", "keyword_inspect_pii"))
    if _CLASSIFY_RE.search(req):
        matched.append(("document_classification", "keyword_classify"))

    if len(matched) == 1:
        intent, reason = matched[0]
        return _validate_required_inputs(intent, has_document_input, has_query_or_question, reason)

    if len(matched) > 1:
        names = ", ".join(m[0] for m in matched)
        return IntentRoutingDecision(
            resolved_intent=None,
            planned_tools=(),
            clarification_required=True,
            clarification_message=(
                f"Ambiguous request matched multiple workflows ({names}). Please clarify a single goal "
                "or choose 'combined_document_analysis'."
            ),
            routing_reason="ambiguous_multiple_intents",
        )

    return IntentRoutingDecision(
        resolved_intent=None,
        planned_tools=(),
        clarification_required=True,
        clarification_message=(
            "Unable to determine workflow unambiguously from request. Specify classification, PII detection/"
            "masking, document indexing, search, grounded Q&A, document analysis, or combined analysis."
        ),
        routing_reason="no_deterministic_match",
    )


def _validate_required_inputs(
    intent: WorkflowIntentLiteral,
    has_document_input: bool,
    has_query_or_question: bool,
    reason: str,
) -> IntentRoutingDecision:
    if intent in ("document_search", "grounded_question_answering") and not has_query_or_question:
        return IntentRoutingDecision(
            resolved_intent=intent,
            planned_tools=(),
            clarification_required=True,
            clarification_message=f"Workflow {intent!r} requires a non-empty search query or question.",
            routing_reason=f"{reason}_missing_query",
        )
    if (
        intent
        in (
            "document_classification",
            "privacy_inspection",
            "privacy_masking",
            "privacy_inspection_and_masking",
            "document_analysis_and_validation",
            "document_indexing",
            "combined_document_analysis",
        )
        and not has_document_input
    ):
        return IntentRoutingDecision(
            resolved_intent=intent,
            planned_tools=(),
            clarification_required=True,
            clarification_message=f"Workflow {intent!r} requires document text, pages, or a prepared document reference.",
            routing_reason=f"{reason}_missing_document",
        )
    return IntentRoutingDecision(
        resolved_intent=intent,
        planned_tools=_plan_for_intent(intent),
        clarification_required=False,
        routing_reason=reason,
    )
