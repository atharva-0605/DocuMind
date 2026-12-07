"""Reusable bounded LangChain + Gemini structured-output client."""

from __future__ import annotations

import re
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FuturesTimeoutError
from typing import Any, TypeVar

from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, ValidationError

from ml.genai.config import GenAISettings, disable_external_tracing_env, resolve_genai_settings

_TModel = TypeVar("_TModel", bound=BaseModel)
_API_KEY_PATTERN = re.compile(r"AIza[0-9A-Za-z\-_]{10,}")


class GenAIDisabledError(RuntimeError):
    """Raised when external GenAI calls are disabled in configuration."""


class GenAIConfigurationError(RuntimeError):
    """Raised when Gemini API credentials or configuration are missing or invalid."""


class GeminiInvocationError(RuntimeError):
    """Raised when Gemini invocation times out, fails, or returns invalid structured output."""


def _sanitize_error_text(exc: BaseException, *, api_key: str | None = None) -> str:
    msg = str(exc)
    if api_key:
        msg = msg.replace(api_key, "[REDACTED_KEY]")
    msg = _API_KEY_PATTERN.sub("[REDACTED_KEY]", msg)
    # Never reflect large payloads or multiline dumps in error text
    first_line = msg.splitlines()[0] if msg else type(exc).__name__
    return first_line[:220]


class GeminiStructuredClient:
    """Thin reusable LangChain wrapper around Gemini Flash with strict timeouts and zero tracing."""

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
                "External GenAI is disabled by default (GENAI_ENABLED=false)."
            )
        if self._chat_model_override is not None:
            return self._chat_model_override
        if not self.settings.has_api_key or self.settings.google_api_key is None:
            raise GenAIConfigurationError(
                "GOOGLE_API_KEY is missing. Configure GOOGLE_API_KEY in local .env without committing it to Git."
            )

        disable_external_tracing_env()
        from langchain_google_genai import ChatGoogleGenerativeAI

        return ChatGoogleGenerativeAI(
            model=self.settings.gemini_model,
            google_api_key=self.settings.google_api_key.get_secret_value(),
            temperature=0.0,
            timeout=self.settings.genai_timeout_seconds,
            max_retries=self.settings.genai_max_retries,
        )

    def invoke_structured(
        self,
        *,
        prompt: ChatPromptTemplate,
        prompt_inputs: dict[str, Any],
        output_schema: type[_TModel],
    ) -> _TModel:
        """Execute `prompt | llm.with_structured_output(schema)` under bounded wall-clock timeout."""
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
            raise GeminiInvocationError(
                f"Failed to construct LangChain structured runnable: {_sanitize_error_text(exc, api_key=api_key_str)}"
            ) from exc

        executor = ThreadPoolExecutor(max_workers=1)
        try:
            future = executor.submit(chain.invoke, prompt_inputs)
            raw = future.result(timeout=float(self.settings.genai_timeout_seconds))
        except FuturesTimeoutError as exc:
            future.cancel()
            raise GeminiInvocationError(
                f"Gemini request timed out after {self.settings.genai_timeout_seconds:.1f}s."
            ) from exc
        except (GenAIDisabledError, GenAIConfigurationError):
            raise
        except Exception as exc:
            raise GeminiInvocationError(
                f"Gemini invocation failed: {_sanitize_error_text(exc, api_key=api_key_str)}"
            ) from exc
        finally:
            executor.shutdown(wait=False, cancel_futures=True)

        if raw is None:
            raise GeminiInvocationError("Gemini returned an empty structured response.")
        if isinstance(raw, output_schema):
            return raw
        try:
            if isinstance(raw, BaseModel):
                return output_schema.model_validate(raw.model_dump())
            return output_schema.model_validate(raw)
        except ValidationError as exc:
            raise GeminiInvocationError(
                f"Gemini response failed schema validation: {_sanitize_error_text(exc, api_key=api_key_str)}"
            ) from exc
