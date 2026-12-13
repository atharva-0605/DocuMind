"""Shared frontend action helpers: API client factory, MIME detection, and session handling."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import streamlit as st

from frontend.components.cards import render_error_box
from frontend.config import MAX_BATCH_FILES, MAX_BATCH_SIZE_BYTES, MAX_FILE_SIZE_BYTES
from frontend.services.api_client import APIResult, DocuSafeAPIClient
from frontend.utils.formatting import format_bytes
from frontend.utils.state import clear_auth_state, get_auth_token, set_active_page


def api_client(*, timeout_seconds: float = 30.0) -> DocuSafeAPIClient:
    """Create a DocuSafeAPIClient configured from current session backend settings."""
    return DocuSafeAPIClient(
        base_url=st.session_state.get("backend_base_url"),
        api_prefix=st.session_state.get("backend_api_prefix"),
        timeout_seconds=timeout_seconds,
    )


def guess_upload_mime(filename: str) -> str:
    """Map supported uploaded filename extensions cleanly to expected MIME types."""
    low = (filename or "").lower()
    if low.endswith(".pdf"):
        return "application/pdf"
    if low.endswith(".png"):
        return "image/png"
    if low.endswith((".jpg", ".jpeg")):
        return "image/jpeg"
    if low.endswith((".tif", ".tiff")):
        return "image/tiff"
    return "application/octet-stream"


def parse_redactions_list(raw: str | None) -> list[str]:
    """Split comma/newline literal caller redaction strings cleanly (max 32)."""
    if not raw or not raw.strip():
        return []
    parts = [seg.strip() for seg in raw.replace("\n", ",").split(",") if seg.strip()]
    return parts[:32]


def handle_api_error(res: APIResult, *, title: str = "Operation Failed") -> None:
    """Handle expired 401/disabled sessions by forcing re-login cleanly; else render error alert."""
    if res.status_code == 401 or res.error_code == "ACCOUNT_DISABLED":
        clear_auth_state(
            notice=res.error_message or "Your session expired or was revoked. Please sign in again."
        )
        set_active_page("auth")
        st.rerun()
        return

    token_auth_code = res.error_code or ""
    tone = "warning" if (res.status_code in (409, 410, 429, 503)) else "error"
    render_error_box(
        title=f"{title} ({token_auth_code})" if token_auth_code else title,
        message=res.error_message or "Unexpected error while communicating with FastAPI.",
        tone=tone,
    )


def require_token() -> str:
    """Return Bearer token or empty string safely."""
    return get_auth_token()


def validate_upload_limits(files: Sequence[Any], *, is_batch: bool = False) -> str | None:
    """Enforce backend-aligned non-empty, per-file 10 MiB, and batch (5 files / 30 MiB) limits client-side."""
    if not files:
        return "Select at least one supported document before submitting."
    if is_batch and len(files) > MAX_BATCH_FILES:
        return f"Batch uploads accept at most {MAX_BATCH_FILES} files per request (selected {len(files)})."
    total_size = 0
    for f in files:
        name = str(getattr(f, "name", "file") or "file")
        size = getattr(f, "size", None)
        if size is None and hasattr(f, "getvalue"):
            size = len(f.getvalue())
        sz = int(size or 0)
        if sz <= 0:
            return f"File '{name}' is empty (0 bytes)."
        if sz > MAX_FILE_SIZE_BYTES:
            return (
                f"File '{name}' ({format_bytes(sz)}) exceeds the {format_bytes(MAX_FILE_SIZE_BYTES)} "
                "per-file upload limit enforced by the backend."
            )
        total_size += sz
    if is_batch and total_size > MAX_BATCH_SIZE_BYTES:
        return (
            f"Combined batch size ({format_bytes(total_size)}) exceeds the "
            f"{format_bytes(MAX_BATCH_SIZE_BYTES)} batch limit enforced by the backend."
        )
    return None
