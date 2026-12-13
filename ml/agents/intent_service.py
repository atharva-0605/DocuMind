"""Privacy-gated Google ADK intent preparation, authorization, and tool-validation service."""

from __future__ import annotations

import hmac
import logging
import re
import secrets
import time
from collections.abc import Sequence
from typing import Any

from pydantic import BaseModel, Field

from ml.genai.privacy import compute_payload_sha256, prepare_text_for_external_genai
from ml.pii.masking import get_cached_pii_model

from ml.agents.adk_agent import (
    ADKIntentRecommendationOutput,
    DocuSafeADKIntentAgent,
    build_adk_full_outbound_package,
    build_adk_system_instruction,
    build_adk_wire_message,
)
from ml.agents.config import AgentSettings, resolve_agent_settings
from ml.agents.registry import INTENT_ALLOWED_TOOLS, AgentToolRegistry
from ml.agents.router import plan_tools_for_intent
from ml.agents.schemas import WorkflowIntentLiteral

_logger = logging.getLogger("docusafe.agents.intent")

_FILE_PATH_RE = re.compile(
    r"(?:[A-Za-z]:\\[^\s]+|/(?:tmp|var|home|Users)/[^\s]+|\b[\w\-. ]+\.(?:pdf|png|jpe?g|tiff?|docx?|txt)\b)",
    re.IGNORECASE,
)
_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}")
_PHONE_RE = re.compile(r"(?:\+?\d[\d\-\s()]{7,}\d)")
_SECRET_LIKE_RE = re.compile(
    r"(?:AIza[0-9A-Za-z_\-]{12,}|postgresql://[^\s]+|postgres://[^\s]+|ragsess_[A-Za-z0-9_-]+|dev_owner_[0-9a-f]+)",
    re.IGNORECASE,
)

_CANONICAL_EXEC_INTENTS: frozenset[str] = frozenset(
    {
        "document_classification",
        "privacy_inspection",
        "privacy_masking",
        "privacy_inspection_and_masking",
        "document_analysis_and_validation",
        "document_indexing",
        "document_search",
        "grounded_question_answering",
        "combined_document_analysis",
    }
)


class PreparedADKIntentRequest(BaseModel):
    """Exact sanitized payload + framework instruction + tool-catalog SHA-256 awaiting authorization."""

    preparation_id: str
    workflow_id: str
    owner_id: str
    sanitized_user_request: str = Field(repr=False)
    proposed_outbound_payload: str = Field(repr=False)
    full_outbound_package: str = Field(repr=False)
    instruction_sha256: str
    payload_sha256: str
    tool_catalog_names: list[str] = Field(default_factory=list)
    permitted_operation: str = "adk_intent_interpretation"
    has_document_input: bool
    has_query_or_question: bool
    privacy_warnings: list[str] = Field(default_factory=list)
    created_at_monotonic: float
    expires_at_monotonic: float


class ValidatedADKIntentOutcome(BaseModel):
    """Validated ADK intent outcome ready for LangGraph conditional routing or clarification."""

    authorized: bool
    adk_invoked: bool
    adk_status: str
    resolved_intent: WorkflowIntentLiteral | None = None
    validated_tools: list[str] = Field(default_factory=list)
    rejected_tools: list[str] = Field(default_factory=list)
    missing_inputs: list[str] = Field(default_factory=list)
    clarification_needed: bool = False
    clarification_message: str | None = None
    model_name: str | None = None
    elapsed_ms: float = Field(ge=0.0)
    downstream_approval_still_required: bool = True
    warnings: list[str] = Field(default_factory=list)
    raw_recommendation: dict[str, Any] | None = None


def sanitize_adk_user_request(user_request: str, *, skip_stage2_model: bool = False) -> tuple[str, list[str]]:
    """Strip PII, filenames, owner IDs, and credentials from a natural language request before ADK."""
    warnings_out: list[str] = []
    if skip_stage2_model:
        eff_model, eff_tok = None, None
    else:
        bundle = get_cached_pii_model()
        eff_model, eff_tok = bundle.model, bundle.tokenizer

    prep = prepare_text_for_external_genai(
        user_request.strip(),
        model=eff_model,
        tokenizer=eff_tok,
        skip_stage2_model=skip_stage2_model,
    )
    cleaned = _FILE_PATH_RE.sub("[FILENAME_REDACTED]", prep.sanitized_text)
    cleaned = _SECRET_LIKE_RE.sub("[CREDENTIAL_REDACTED]", cleaned)
    cleaned = _EMAIL_RE.sub("[EMAIL]", cleaned)
    cleaned = _PHONE_RE.sub("[PHONE]", cleaned)
    warnings_out.extend(prep.privacy_warnings)
    if "[FILENAME_REDACTED]" in cleaned:
        warnings_out.append("Removed filename/path references before ADK intent preparation.")
    if "[CREDENTIAL_REDACTED]" in cleaned:
        warnings_out.append("Removed credential/session-like tokens before ADK intent preparation.")
    return cleaned, warnings_out


class ADKIntentService:
    """Two-step privacy-gated wrapper ensuring ADK only recommends within AgentToolRegistry rules."""

    def __init__(
        self,
        *,
        adk_agent: DocuSafeADKIntentAgent | None = None,
        agent_settings: AgentSettings | None = None,
    ) -> None:
        self.adk_agent = adk_agent or DocuSafeADKIntentAgent(agent_settings=agent_settings)
        self._agent_settings = agent_settings

    def _eff_settings(self) -> AgentSettings:
        return self._agent_settings or resolve_agent_settings()

    def prepare_request(
        self,
        *,
        workflow_id: str,
        owner_id: str,
        user_request: str,
        has_document_input: bool,
        has_query_or_question: bool,
        tool_specs: Sequence[dict[str, Any]] = (),
        skip_stage2_model: bool = False,
    ) -> PreparedADKIntentRequest:
        """Sanitize request, include exact instruction + tool catalog, and compute full SHA-256."""
        cfg = self._eff_settings()
        san_req, p_warnings = sanitize_adk_user_request(
            user_request,
            skip_stage2_model=skip_stage2_model,
        )
        tool_names = [str(s["name"]) for s in sorted(tool_specs, key=lambda x: str(x.get("name", "")))]
        instruction = build_adk_system_instruction(tool_specs)
        inst_sha = compute_payload_sha256(instruction)

        outbound_summary = (
            "OPERATION: adk_intent_interpretation\n"
            f"SANITIZED_USER_REQUEST: {san_req}\n"
            f"INPUT_AVAILABILITY: has_document_input={has_document_input}, "
            f"has_query_or_question={has_query_or_question}\n"
            f"EXPOSED_TOOLS: {', '.join(tool_names)}\n"
            f"INSTRUCTIONS_AND_TOOLS_SHA256: {inst_sha}"
        )
        wire_msg = build_adk_wire_message(outbound_summary)
        full_pkg = build_adk_full_outbound_package(instruction=instruction, wire_message=wire_msg)
        full_sha = compute_payload_sha256(full_pkg)

        now = time.monotonic()
        return PreparedADKIntentRequest(
            preparation_id=f"adkprep_{secrets.token_hex(8)}",
            workflow_id=workflow_id,
            owner_id=owner_id,
            sanitized_user_request=san_req,
            proposed_outbound_payload=outbound_summary,
            full_outbound_package=full_pkg,
            instruction_sha256=inst_sha,
            payload_sha256=full_sha,
            tool_catalog_names=tool_names,
            has_document_input=has_document_input,
            has_query_or_question=has_query_or_question,
            privacy_warnings=p_warnings,
            created_at_monotonic=now,
            expires_at_monotonic=now + float(cfg.approval_expiration_seconds),
        )

    def authorize_and_interpret(
        self,
        *,
        prepared: PreparedADKIntentRequest,
        caller_owner_id: str,
        approved: bool,
        expected_payload_sha256: str,
        tool_registry: AgentToolRegistry,
    ) -> ValidatedADKIntentOutcome:
        """Verify full instruction+tools+payload fingerprint, invoke ADK safely, and validate tools."""
        if caller_owner_id != prepared.owner_id:
            return ValidatedADKIntentOutcome(
                authorized=False,
                adk_invoked=False,
                adk_status="cross_owner_rejected",
                clarification_needed=True,
                clarification_message="Cross-owner ADK authorization denied.",
                elapsed_ms=0.0,
            )

        if time.monotonic() > prepared.expires_at_monotonic:
            return ValidatedADKIntentOutcome(
                authorized=False,
                adk_invoked=False,
                adk_status="expired",
                clarification_needed=True,
                clarification_message="ADK privacy authorization window expired.",
                elapsed_ms=0.0,
            )

        specs = tool_registry.export_framework_tool_specs()
        rebuilt_full = build_adk_full_outbound_package(
            instruction=build_adk_system_instruction(specs),
            wire_message=build_adk_wire_message(prepared.proposed_outbound_payload),
        )
        rebuilt_sha = compute_payload_sha256(rebuilt_full)
        stored_sha = compute_payload_sha256(prepared.full_outbound_package)
        if not (
            hmac.compare_digest(rebuilt_sha, prepared.payload_sha256)
            and hmac.compare_digest(stored_sha, prepared.payload_sha256)
            and hmac.compare_digest(expected_payload_sha256.strip(), prepared.payload_sha256)
        ):
            return ValidatedADKIntentOutcome(
                authorized=False,
                adk_invoked=False,
                adk_status="tampered_hash",
                clarification_needed=True,
                clarification_message=(
                    "ADK outbound request (user request, instructions, or tool specs) SHA-256 mismatch; blocked."
                ),
                elapsed_ms=0.0,
            )

        if not approved:
            return ValidatedADKIntentOutcome(
                authorized=False,
                adk_invoked=False,
                adk_status="rejected",
                clarification_needed=True,
                clarification_message=(
                    "ADK intent interpretation denied by reviewer; specify explicit workflow intent locally."
                ),
                elapsed_ms=0.0,
            )

        adk_res = self.adk_agent.interpret_sanitized_request(
            sanitized_outbound_payload=prepared.proposed_outbound_payload,
            tool_specs=specs,
            expected_full_package_sha256=prepared.payload_sha256,
            authorized=True,
        )
        if adk_res.status != "completed" or adk_res.recommendation is None:
            fallback_msg = adk_res.fallback_reason or (
                "ADK intent interpretation did not return a usable plan."
            )
            if "Explicit Operation Selection" not in fallback_msg and adk_res.status != "disabled":
                fallback_msg = (
                    f"{fallback_msg} You can continue immediately via Explicit Operation Selection "
                    "(or specify a direct workflow keyword such as combined_document_analysis)."
                )
            return ValidatedADKIntentOutcome(
                authorized=True,
                adk_invoked=adk_res.status not in ("disabled", "unauthorized"),
                adk_status=adk_res.status,
                clarification_needed=True,
                clarification_message=fallback_msg,
                model_name=adk_res.model_name,
                elapsed_ms=adk_res.elapsed_ms,
                warnings=[f"adk_fallback:{adk_res.status}:{adk_res.fallback_reason or adk_res.status}"],
            )

        return self.validate_recommendation(
            rec=adk_res.recommendation,
            tool_registry=tool_registry,
            has_document_input=prepared.has_document_input,
            has_query_or_question=prepared.has_query_or_question,
            model_name=adk_res.model_name,
            elapsed_ms=adk_res.elapsed_ms,
        )

    def validate_recommendation(
        self,
        *,
        rec: ADKIntentRecommendationOutput,
        tool_registry: AgentToolRegistry,
        has_document_input: bool,
        has_query_or_question: bool,
        model_name: str | None,
        elapsed_ms: float,
    ) -> ValidatedADKIntentOutcome:
        """Validate ADK recommended intent and tools strictly against AgentToolRegistry allow-lists."""
        registered_names = {t.name for t in tool_registry.list_tools()}
        raw_dump = rec.model_dump()

        if rec.recommended_intent in ("clarification_needed", "unsupported") or rec.clarification_needed:
            return ValidatedADKIntentOutcome(
                authorized=True,
                adk_invoked=True,
                adk_status=rec.recommended_intent if rec.recommended_intent == "unsupported" else "clarification_needed",
                clarification_needed=True,
                clarification_message=(
                    rec.clarification_question
                    or "Request requires clarification or asks for an unsupported action."
                ),
                missing_inputs=list(rec.missing_inputs),
                model_name=model_name,
                elapsed_ms=elapsed_ms,
                raw_recommendation=raw_dump,
            )

        if rec.recommended_intent not in _CANONICAL_EXEC_INTENTS:
            return ValidatedADKIntentOutcome(
                authorized=True,
                adk_invoked=True,
                adk_status="invalid_recommendation",
                clarification_needed=True,
                clarification_message=f"ADK returned unknown intent {rec.recommended_intent!r}.",
                model_name=model_name,
                elapsed_ms=elapsed_ms,
                raw_recommendation=raw_dump,
            )

        intent: WorkflowIntentLiteral = rec.recommended_intent  # type: ignore[assignment]
        allowed_for_intent = set(INTENT_ALLOWED_TOOLS[intent])

        accepted_tools: list[str] = []
        rejected_tools: list[str] = []
        for tname in rec.recommended_tools:
            if tname in registered_names and tname in allowed_for_intent:
                if tname not in accepted_tools:
                    accepted_tools.append(tname)
            else:
                rejected_tools.append(tname)

        if rejected_tools:
            _logger.warning("Rejected unauthorized ADK tool recommendation(s): %s", rejected_tools)
            return ValidatedADKIntentOutcome(
                authorized=True,
                adk_invoked=True,
                adk_status="unauthorized_tool_rejected",
                resolved_intent=None,
                rejected_tools=rejected_tools,
                clarification_needed=True,
                clarification_message=(
                    f"ADK recommended unauthorized or unregistered tool(s): {rejected_tools}. "
                    "Please clarify your request using supported document workflows."
                ),
                model_name=model_name,
                elapsed_ms=elapsed_ms,
                warnings=[f"adk_rejected_tools:{','.join(rejected_tools)}"],
                raw_recommendation=raw_dump,
            )

        missing = list(rec.missing_inputs)
        if intent in ("document_search", "grounded_question_answering") and not has_query_or_question:
            if "query_or_question" not in missing:
                missing.append("query_or_question")
        elif (
            intent
            not in ("document_search", "grounded_question_answering")
            and not has_document_input
        ):
            if "document_input" not in missing:
                missing.append("document_input")

        if missing:
            return ValidatedADKIntentOutcome(
                authorized=True,
                adk_invoked=True,
                adk_status="missing_inputs",
                resolved_intent=intent,
                missing_inputs=missing,
                clarification_needed=True,
                clarification_message=f"Workflow {intent!r} requires missing input(s): {', '.join(missing)}.",
                model_name=model_name,
                elapsed_ms=elapsed_ms,
                raw_recommendation=raw_dump,
            )

        planned = list(plan_tools_for_intent(intent))
        return ValidatedADKIntentOutcome(
            authorized=True,
            adk_invoked=True,
            adk_status="validated",
            resolved_intent=intent,
            validated_tools=planned,
            model_name=model_name,
            elapsed_ms=elapsed_ms,
            raw_recommendation=raw_dump,
        )
