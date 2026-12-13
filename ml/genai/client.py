"""Reusable bounded LangChain + Gemini structured-output client."""

from __future__ import annotations

import email.utils
import random
import re
import time
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FuturesTimeoutError
from typing import Any, Literal, TypeVar

from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, ValidationError

from ml.genai.config import GenAISettings, disable_external_tracing_env, resolve_genai_settings

_TModel = TypeVar("_TModel", bound=BaseModel)
_API_KEY_PATTERN = re.compile(r"AIza[0-9A-Za-z\-_]{10,}")
_BEARER_PATTERN = re.compile(r"Bearer\s+[A-Za-z0-9._\-]{10,}", re.IGNORECASE)
_DSN_PATTERN = re.compile(r"postgres(?:ql)?://[^\s\"']+", re.IGNORECASE)
_STATUS_CODE_RE = re.compile(r"\b(400|401|403|404|408|429|500|502|503|504)\b")
_RETRY_AFTER_TEXT_RE = re.compile(r"retry[-_\s]*after[:=\s]+([0-9]+(?:\.[0-9]+)?)", re.IGNORECASE)

GenAIFailureCategory = Literal[
    "disabled",
    "configuration_error",
    "quota_exhausted",
    "rate_limited",
    "service_unavailable",
    "connection_error",
    "timeout",
    "invalid_response",
    "unknown",
]


class GenAIDisabledError(RuntimeError):
    """Raised when external GenAI calls are disabled in configuration."""

    failure_category: GenAIFailureCategory = "disabled"
    retryable: bool = False


class GenAIConfigurationError(RuntimeError):
    """Raised when Gemini API credentials, permissions, or model configuration are invalid or missing."""

    def __init__(
        self,
        message: str,
        *,
        failure_category: GenAIFailureCategory = "configuration_error",
        http_status: int | None = None,
    ) -> None:
        super().__init__(message)
        self.failure_category = failure_category
        self.retryable = False
        self.http_status = http_status


class GeminiInvocationError(RuntimeError):
    """Raised when Gemini invocation times out, hits rate/quota/server errors, or returns invalid structured output."""

    def __init__(
        self,
        message: str,
        *,
        failure_category: GenAIFailureCategory = "unknown",
        retryable: bool = False,
        http_status: int | None = None,
        retry_after_seconds: float | None = None,
    ) -> None:
        super().__init__(message)
        self.failure_category = failure_category
        self.retryable = retryable
        self.http_status = http_status
        self.retry_after_seconds = retry_after_seconds


def _sanitize_error_text(exc: BaseException, *, api_key: str | None = None) -> str:
    msg = str(exc)
    if api_key:
        msg = msg.replace(api_key, "[REDACTED_KEY]")
    msg = _API_KEY_PATTERN.sub("[REDACTED_KEY]", msg)
    msg = _BEARER_PATTERN.sub("Bearer [REDACTED]", msg)
    msg = _DSN_PATTERN.sub("[REDACTED_DSN]", msg)
    # Never reflect large payloads or multiline dumps in error text
    first_line = msg.splitlines()[0] if msg else type(exc).__name__
    return first_line[:220]


def _extract_http_status(exc: BaseException) -> int | None:
    for attr in ("status_code", "code"):
        val = getattr(exc, attr, None)
        if isinstance(val, int) and 100 <= val <= 599:
            return val
    resp = getattr(exc, "response", None)
    resp_code = getattr(resp, "status_code", None)
    if isinstance(resp_code, int) and 100 <= resp_code <= 599:
        return resp_code
    match = _STATUS_CODE_RE.search(str(exc) or "")
    if match:
        return int(match.group(1))
    return None


def _extract_retry_after_seconds(exc: BaseException) -> float | None:
    direct = getattr(exc, "retry_after", None)
    if isinstance(direct, (int, float)) and direct > 0:
        return float(direct)

    headers = getattr(exc, "headers", None)
    if headers is None:
        resp = getattr(exc, "response", None)
        headers = getattr(resp, "headers", None)
    if headers is not None and hasattr(headers, "get"):
        raw_val = headers.get("retry-after") or headers.get("Retry-After")
        if raw_val is not None:
            raw_s = str(raw_val).strip()
            try:
                sec = float(raw_s)
                if sec > 0:
                    return sec
            except ValueError:
                try:
                    dt = email.utils.parsedate_to_datetime(raw_s)
                    if dt is not None:
                        delta = dt.timestamp() - time.time()
                        if delta > 0:
                            return float(delta)
                except Exception:
                    pass

    m = _RETRY_AFTER_TEXT_RE.search(str(exc) or "")
    if m:
        try:
            sec = float(m.group(1))
            if sec > 0:
                return sec
        except ValueError:
            pass
    return None


def classify_genai_exception(
    exc: BaseException,
    *,
    api_key: str | None = None,
) -> tuple[GenAIFailureCategory, bool, int | None, float | None, str]:
    """Classify provider exceptions into user-safe categories with explicit retry eligibility."""
    if isinstance(exc, GenAIDisabledError):
        return "disabled", False, None, None, str(exc)
    if isinstance(exc, GenAIConfigurationError):
        return "configuration_error", False, exc.http_status, None, str(exc)
    if isinstance(exc, GeminiInvocationError):
        return (
            exc.failure_category,
            exc.retryable,
            exc.http_status,
            exc.retry_after_seconds,
            str(exc),
        )

    safe_detail = _sanitize_error_text(exc, api_key=api_key)
    low = f"{type(exc).__name__} {safe_detail}".lower()
    status = _extract_http_status(exc)
    retry_after = _extract_retry_after_seconds(exc)

    if isinstance(exc, ValidationError) or "outputparsingexception" in low or "validationerror" in low:
        return (
            "invalid_response",
            False,
            status,
            None,
            f"Gemini response failed schema validation: {safe_detail}",
        )

    if (
        isinstance(exc, (TimeoutError, FuturesTimeoutError))
        or "timed out" in low
        or "readtimeout" in low
        or "connecttimeout" in low
        or "deadline exceeded" in low
        or "deadline_exceeded" in low
    ):
        return (
            "timeout",
            False,
            status or 504,
            None,
            f"AI request timed out cleanly ({safe_detail}).",
        )

    # Permanent authentication, permission, or model configuration errors (never retry)
    if (
        status in (401, 403, 404)
        or "api key not valid" in low
        or "api_key_invalid" in low
        or "invalid api key" in low
        or "permission denied" in low
        or "permission_denied" in low
        or "unauthenticated" in low
        or ("model" in low and ("not found" in low or "not supported" in low or "invalid" in low))
        or (status == 400 and ("model" in low or "api key" in low or "invalid argument" in low))
    ):
        return (
            "configuration_error",
            False,
            status,
            None,
            f"AI service configuration unavailable: invalid credentials or unavailable Gemini model ({safe_detail}).",
        )

    # Exhausted quota/billing vs transient rate limits (never retry exhausted quota)
    quota_markers = (
        "exceeded your current quota",
        "quota exceeded",
        "insufficient quota",
        "billing",
        "daily limit",
        "limit: 0",
        "check your plan",
        "exhausted",
    )
    if any(tok in low for tok in quota_markers):
        return (
            "quota_exhausted",
            False,
            status or 429,
            None,
            f"API quota exhausted: external Gemini quota limit reached ({safe_detail}).",
        )

    if status == 429 or "429" in low or "rate limit" in low or "too many requests" in low or "resource_exhausted" in low:
        return (
            "rate_limited",
            True,
            status or 429,
            retry_after,
            f"API rate limit reached: temporary Gemini rate limit ({safe_detail}).",
        )

    if status in (500, 502, 503, 504) or any(
        tok in low for tok in ("service unavailable", "bad gateway", "internal server error", "overloaded", "unavailable")
    ):
        return (
            "service_unavailable",
            True,
            status or 503,
            retry_after,
            f"AI service temporarily unavailable ({safe_detail}).",
        )

    if (
        isinstance(exc, ConnectionError)
        or "connecterror" in low
        or "connectionerror" in low
        or "connection refused" in low
        or "connection reset" in low
        or "remoteprotocolerror" in low
        or "network" in low
        or "dns" in low
        or "name or service not known" in low
    ):
        return (
            "connection_error",
            True,
            status,
            retry_after,
            f"AI service temporarily unavailable due to network connection failure ({safe_detail}).",
        )

    return (
        "unknown",
        False,
        status,
        None,
        f"Gemini invocation failed: {safe_detail}",
    )


def _compute_retry_delay(
    attempt_idx: int,
    *,
    remaining_seconds: float,
    retry_after_seconds: float | None,
) -> float | None:
    """Compute bounded jittered backoff delay respecting Retry-After within the active wall-clock budget.

    Returns None when waiting would leave insufficient budget (< 0.25s) to perform another attempt.
    """
    min_call_budget = 0.25
    usable_window = remaining_seconds - min_call_budget
    if usable_window <= 0.0:
        return None

    if retry_after_seconds is not None:
        if retry_after_seconds > usable_window:
            # Server asked us to wait longer than our request deadline permits -> fail cleanly now
            return None
        return max(0.05, float(retry_after_seconds))

    base = 0.4 * (2**attempt_idx)
    jittered = base * random.uniform(0.6, 1.0)
    capped = min(jittered, 4.0)
    if capped >= usable_window:
        return max(0.0, usable_window * 0.5) if usable_window > 0.1 else None
    return capped


class GeminiStructuredClient:
    """Thin reusable LangChain wrapper around Gemini Flash with bounded app-level retries and zero SDK multiplication."""

    def __init__(
        self,
        settings: GenAISettings | None = None,
        *,
        chat_model_override: Any | None = None,
    ) -> None:
        self.settings = settings or resolve_genai_settings()
        self._chat_model_override = chat_model_override
        disable_external_tracing_env()

    def _build_chat_model(self) -> Any:
        if not self.settings.genai_enabled:
            raise GenAIDisabledError(
                "AI service configuration unavailable: external GenAI is disabled (GENAI_ENABLED=false)."
            )
        if self._chat_model_override is not None:
            return self._chat_model_override
        if not self.settings.has_api_key or self.settings.google_api_key is None:
            raise GenAIConfigurationError(
                "AI service configuration unavailable: GOOGLE_API_KEY is missing in local .env."
            )

        disable_external_tracing_env()
        from langchain_google_genai import ChatGoogleGenerativeAI

        # Note: in google-genai HttpRetryOptions, attempts=1 disables internal SDK retries so only our bounded
        # application retry loop executes (zero SDK + app retry multiplication).
        return ChatGoogleGenerativeAI(
            model=self.settings.gemini_model,
            google_api_key=self.settings.google_api_key.get_secret_value(),
            temperature=0.0,
            timeout=self.settings.genai_timeout_seconds,
            max_retries=1,
        )

    def _invoke_once(
        self,
        *,
        chain: Any,
        prompt_inputs: dict[str, Any],
        timeout_seconds: float,
    ) -> Any:
        executor = ThreadPoolExecutor(max_workers=1)
        future = executor.submit(chain.invoke, prompt_inputs)
        try:
            return future.result(timeout=max(0.1, float(timeout_seconds)))
        except FuturesTimeoutError as exc:
            future.cancel()
            raise GeminiInvocationError(
                f"AI request timed out cleanly after {self.settings.genai_timeout_seconds:.1f}s.",
                failure_category="timeout",
                retryable=False,
                http_status=504,
            ) from exc
        finally:
            executor.shutdown(wait=False, cancel_futures=True)

    def invoke_structured(
        self,
        *,
        prompt: ChatPromptTemplate,
        prompt_inputs: dict[str, Any],
        output_schema: type[_TModel],
    ) -> _TModel:
        """Execute `prompt | llm.with_structured_output(schema)` under bounded deadline & retry controls."""
        disable_external_tracing_env()
        llm = self._build_chat_model()
        api_key_str = (
            self.settings.google_api_key.get_secret_value()
            if self.settings.google_api_key is not None
            else None
        )

        try:
            structured_llm = llm.with_structured_output(output_schema)
            chain = prompt | structured_llm
        except Exception as exc:
            cat, _, status, _, msg = classify_genai_exception(exc, api_key=api_key_str)
            if cat == "configuration_error":
                raise GenAIConfigurationError(msg, http_status=status) from exc
            raise GeminiInvocationError(
                f"Failed to construct LangChain structured runnable: {_sanitize_error_text(exc, api_key=api_key_str)}",
                failure_category="configuration_error" if cat == "configuration_error" else "unknown",
                retryable=False,
                http_status=status,
            ) from exc

        total_budget = float(self.settings.genai_timeout_seconds)
        deadline = time.monotonic() + total_budget
        max_attempts = 1 + max(0, min(int(self.settings.genai_max_retries), 3))

        raw: Any = None
        for attempt_idx in range(max_attempts):
            remaining = deadline - time.monotonic()
            if remaining <= 0.0:
                raise GeminiInvocationError(
                    f"AI request timed out cleanly after {total_budget:.1f}s.",
                    failure_category="timeout",
                    retryable=False,
                    http_status=504,
                )

            try:
                raw = self._invoke_once(
                    chain=chain,
                    prompt_inputs=prompt_inputs,
                    timeout_seconds=remaining,
                )
                break
            except (GenAIDisabledError, GenAIConfigurationError):
                raise
            except Exception as exc:
                cat, retryable, status, retry_after, msg = classify_genai_exception(exc, api_key=api_key_str)
                if cat == "configuration_error":
                    raise GenAIConfigurationError(msg, http_status=status) from exc

                has_more_attempts = (attempt_idx + 1) < max_attempts
                if retryable and has_more_attempts:
                    delay_s = _compute_retry_delay(
                        attempt_idx,
                        remaining_seconds=deadline - time.monotonic(),
                        retry_after_seconds=retry_after,
                    )
                    if delay_s is not None:
                        time.sleep(delay_s)
                        continue
                    if retry_after is not None:
                        msg = (
                            f"{msg} Retry-After ({retry_after:.1f}s) exceeds remaining {total_budget:.1f}s deadline."
                        )

                raise GeminiInvocationError(
                    msg,
                    failure_category=cat,
                    retryable=False,
                    http_status=status,
                    retry_after_seconds=retry_after,
                ) from exc

        if raw is None:
            raise GeminiInvocationError(
                "Gemini returned an empty structured response.",
                failure_category="invalid_response",
                retryable=False,
            )
        if isinstance(raw, output_schema):
            return raw
        try:
            if isinstance(raw, BaseModel):
                return output_schema.model_validate(raw.model_dump())
            return output_schema.model_validate(raw)
        except ValidationError as exc:
            raise GeminiInvocationError(
                f"Gemini response failed schema validation: {_sanitize_error_text(exc, api_key=api_key_str)}",
                failure_category="invalid_response",
                retryable=False,
            ) from exc
