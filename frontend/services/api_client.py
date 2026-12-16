"""Centralized FastAPI HTTPX client aligned with Stage 1-6 OpenAPI contracts.

Zero auto-retries on mutating/external AI operations, strict operation timeouts,
and Bearer token authentication cleanly kept out of URLs and logs.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

import httpx

from frontend.config import is_trusted_backend_url, resolve_api_prefix, resolve_backend_base_url


@dataclass(frozen=True)
class EndpointDiagnostic:
    """Status snapshot for a single FastAPI readiness or health endpoint."""

    name: str
    path: str
    reachable: bool
    status_code: int | None
    summary: str
    payload: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class BackendReadinessSnapshot:
    """Aggregated backend connectivity and Stage 1-5 readiness diagnostics."""

    base_url: str
    checked_at_utc: str
    backend_online: bool
    overall_status: str
    error_message: str | None
    services: dict[str, EndpointDiagnostic]
    model_info: dict[str, Any] | None = None


@dataclass(frozen=True)
class APIResult:
    """Typed HTTP response envelope from FastAPI backend operations."""

    ok: bool
    status_code: int | None
    data: dict[str, Any] = field(default_factory=dict)
    error_code: str | None = None
    error_message: str | None = None


def _friendly_http_error(status_code: int, data: dict[str, Any]) -> tuple[str, str]:
    err_code = str(data.get("error_code") or f"HTTP_{status_code}")
    raw_msg = str(data.get("message") or data.get("detail") or f"Backend returned HTTP {status_code}.")
    if status_code == 401:
        return err_code, raw_msg
    if status_code == 413:
        return err_code, f"Payload size limit exceeded: {raw_msg}"
    if status_code == 415:
        return err_code, f"Unsupported file format: {raw_msg}"
    if status_code == 429:
        low = raw_msg.lower()
        if "quota" in low or "exhausted" in low:
            return err_code, f"API quota exhausted: {raw_msg}"
        return err_code, f"API rate limit reached or capacity busy: {raw_msg}"
    if status_code in (500, 502, 503):
        return err_code, f"AI or backend service temporarily unavailable: {raw_msg}"
    if status_code == 504:
        return err_code, f"AI request timed out cleanly on backend: {raw_msg}"
    return err_code, raw_msg


class DocuSafeAPIClient:
    """Typed HTTPX client aligned with DocuMind FastAPI Stage 1-6 endpoints."""

    def __init__(
        self,
        *,
        base_url: str | None = None,
        api_prefix: str | None = None,
        timeout_seconds: float = 1.0,
    ) -> None:
        self.base_url = (base_url or resolve_backend_base_url()).rstrip("/")
        prefix = (api_prefix or resolve_api_prefix()).strip()
        if not prefix.startswith("/"):
            prefix = "/" + prefix
        self.api_prefix = prefix.rstrip("/")
        self.timeout_seconds = timeout_seconds

    def _url(self, route_path: str) -> str:
        rel = route_path if route_path.startswith("/") else "/" + route_path
        return f"{self.base_url}{self.api_prefix}{rel}"

    def _get_json(
        self,
        client: httpx.Client,
        route_path: str,
    ) -> tuple[bool, int | None, dict[str, Any], str | None]:
        url = self._url(route_path)
        try:
            resp = client.get(url)
            try:
                data = resp.json()
                if not isinstance(data, dict):
                    data = {"raw": data}
            except ValueError:
                data = {}
            return True, resp.status_code, data, None
        except httpx.TimeoutException:
            return False, None, {}, f"Timed out connecting to {url}"
        except httpx.HTTPError as exc:
            return False, None, {}, f"Connection unavailable ({type(exc).__name__})"

    def _request_json(
        self,
        method: str,
        route_path: str,
        *,
        json_body: dict[str, Any] | None = None,
        auth_token: str | None = None,
        extra_headers: dict[str, str] | None = None,
        op_timeout: float | None = None,
    ) -> APIResult:
        if auth_token or extra_headers:
            trusted, reason = is_trusted_backend_url(self.base_url)
            if not trusted:
                return APIResult(
                    ok=False,
                    status_code=None,
                    error_code="UNTRUSTED_BACKEND_ORIGIN",
                    error_message=reason or "Refused to send credentials to an untrusted backend URL.",
                )
        url = self._url(route_path)
        headers: dict[str, str] = {}
        if auth_token:
            headers["Authorization"] = f"Bearer {auth_token}"
        if extra_headers:
            headers.update(extra_headers)
        eff_timeout = float(op_timeout) if op_timeout is not None else max(self.timeout_seconds, 10.0)

        try:
            with httpx.Client(timeout=eff_timeout) as client:
                resp = client.request(method, url, json=json_body, headers=headers)
            try:
                data = resp.json()
                if not isinstance(data, dict):
                    data = {"raw": data}
            except ValueError:
                data = {}
        except httpx.TimeoutException:
            return APIResult(
                ok=False,
                status_code=None,
                error_code="BACKEND_TIMEOUT",
                error_message="Request to the FastAPI backend timed out. Verify server health before retrying manually.",
            )
        except httpx.HTTPError as exc:
            return APIResult(
                ok=False,
                status_code=None,
                error_code="BACKEND_UNREACHABLE",
                error_message=f"Could not connect to FastAPI backend ({type(exc).__name__}). Start uvicorn locally first.",
            )

        if 200 <= resp.status_code < 300:
            return APIResult(ok=True, status_code=resp.status_code, data=data)

        err_code, err_msg = _friendly_http_error(resp.status_code, data)
        return APIResult(
            ok=False,
            status_code=resp.status_code,
            data=data,
            error_code=err_code,
            error_message=err_msg,
        )

    def _post_multipart(
        self,
        route_path: str,
        *,
        files: Any,
        data: dict[str, str] | None = None,
        auth_token: str | None = None,
        extra_headers: dict[str, str] | None = None,
        op_timeout: float = 60.0,
    ) -> APIResult:
        if auth_token or extra_headers:
            trusted, reason = is_trusted_backend_url(self.base_url)
            if not trusted:
                return APIResult(
                    ok=False,
                    status_code=None,
                    error_code="UNTRUSTED_BACKEND_ORIGIN",
                    error_message=reason or "Refused to send credentials to an untrusted backend URL.",
                )
        url = self._url(route_path)
        headers: dict[str, str] = {}
        if auth_token:
            headers["Authorization"] = f"Bearer {auth_token}"
        if extra_headers:
            headers.update(extra_headers)

        try:
            with httpx.Client(timeout=op_timeout) as client:
                resp = client.post(url, files=files, data=data, headers=headers)
            try:
                parsed = resp.json()
                if not isinstance(parsed, dict):
                    parsed = {"raw": parsed}
            except ValueError:
                parsed = {}
        except httpx.TimeoutException:
            return APIResult(
                ok=False,
                status_code=None,
                error_code="BACKEND_TIMEOUT",
                error_message="Document upload or OCR processing timed out cleanly.",
            )
        except httpx.HTTPError as exc:
            return APIResult(
                ok=False,
                status_code=None,
                error_code="BACKEND_UNREACHABLE",
                error_message=f"Could not connect to FastAPI backend ({type(exc).__name__}).",
            )

        if 200 <= resp.status_code < 300:
            return APIResult(ok=True, status_code=resp.status_code, data=parsed)

        err_code, err_msg = _friendly_http_error(resp.status_code, parsed)
        return APIResult(
            ok=False,
            status_code=resp.status_code,
            data=parsed,
            error_code=err_code,
            error_message=err_msg,
        )

    # ------------------------------------------------------------------
    # Stage 6 Authentication & Real Workspace Statistics Endpoints
    # ------------------------------------------------------------------
    def register(self, *, full_name: str, email: str, password: str) -> APIResult:
        return self._request_json(
            "POST",
            "/auth/register",
            json_body={"full_name": full_name, "email": email, "password": password},
            op_timeout=25.0,
        )

    def login(self, *, email: str, password: str) -> APIResult:
        return self._request_json(
            "POST",
            "/auth/login",
            json_body={"email": email, "password": password},
            op_timeout=25.0,
        )

    def logout(self, *, auth_token: str) -> APIResult:
        return self._request_json("POST", "/auth/logout", auth_token=auth_token, op_timeout=10.0)

    def get_me(self, *, auth_token: str) -> APIResult:
        return self._request_json("GET", "/auth/me", auth_token=auth_token, op_timeout=10.0)

    def update_me(
        self,
        *,
        auth_token: str,
        full_name: str | None = None,
        preferences: dict[str, Any] | None = None,
    ) -> APIResult:
        payload: dict[str, Any] = {}
        if full_name is not None:
            payload["full_name"] = full_name
        if preferences is not None:
            payload["preferences"] = preferences
        return self._request_json(
            "PATCH", "/auth/me", json_body=payload, auth_token=auth_token, op_timeout=10.0
        )

    def change_password(
        self,
        *,
        auth_token: str,
        current_password: str,
        new_password: str,
    ) -> APIResult:
        return self._request_json(
            "POST",
            "/auth/change-password",
            json_body={"current_password": current_password, "new_password": new_password},
            auth_token=auth_token,
            op_timeout=15.0,
        )

    def get_dashboard_summary(self, *, auth_token: str) -> APIResult:
        return self._request_json("GET", "/auth/dashboard", auth_token=auth_token, op_timeout=15.0)

    # ------------------------------------------------------------------
    # Stage 1 Document & Raw Text Classification
    # ------------------------------------------------------------------
    def classify_file(
        self, *, auth_token: str, filename: str, content: bytes, mime_type: str
    ) -> APIResult:
        return self._post_multipart(
            "/classify",
            files={"file": (filename, content, mime_type)},
            auth_token=auth_token,
            op_timeout=60.0,
        )

    def classify_batch(
        self, *, auth_token: str, files: Sequence[tuple[str, bytes, str]]
    ) -> APIResult:
        multi = [("files", (name, data, mime)) for name, data, mime in files]
        return self._post_multipart(
            "/classify/batch",
            files=multi,
            auth_token=auth_token,
            op_timeout=90.0,
        )

    def classify_text(self, *, auth_token: str, text: str) -> APIResult:
        return self._request_json(
            "POST",
            "/classify/text",
            json_body={"text": text},
            auth_token=auth_token,
            op_timeout=30.0,
        )

    # ------------------------------------------------------------------
    # Stage 2 PII Detection, Masking & Unified Document Processing
    # ------------------------------------------------------------------
    def detect_pii(
        self,
        *,
        auth_token: str,
        text: str,
        categories: list[str] | None = None,
        include_indian_pii: bool = True,
        detection_profile: str = "hybrid_document_aware",
        use_neural_fallback: bool = False,
    ) -> APIResult:
        body: dict[str, Any] = {
            "text": text,
            "categories": categories or None,
            "include_indian_pii": include_indian_pii,
            "detection_profile": detection_profile,
            "use_neural_fallback": use_neural_fallback,
        }
        return self._request_json("POST", "/pii/detect", json_body=body, auth_token=auth_token, op_timeout=45.0)

    def mask_pii(
        self,
        *,
        auth_token: str,
        text: str,
        mode: str = "entity_replacement",
        categories: list[str] | None = None,
        include_indian_pii: bool = True,
        preserve_subtype_placeholders: bool = True,
        detection_profile: str = "hybrid_document_aware",
        use_neural_fallback: bool = False,
    ) -> APIResult:
        body: dict[str, Any] = {
            "text": text,
            "mode": mode,
            "categories": categories or None,
            "include_indian_pii": include_indian_pii,
            "preserve_subtype_placeholders": preserve_subtype_placeholders,
            "detection_profile": detection_profile,
            "use_neural_fallback": use_neural_fallback,
        }
        return self._request_json("POST", "/pii/mask", json_body=body, auth_token=auth_token, op_timeout=45.0)

    def process_document(
        self,
        *,
        auth_token: str,
        filename: str,
        content: bytes,
        mime_type: str,
        mode: str = "entity_replacement",
        categories: list[str] | None = None,
        include_indian_pii: bool = True,
        detection_profile: str = "hybrid_document_aware",
        use_neural_fallback: bool = False,
        include_extracted_text: bool = False,
    ) -> APIResult:
        form: dict[str, str] = {
            "mode": mode,
            "include_indian_pii": "true" if include_indian_pii else "false",
            "preserve_subtype_placeholders": "true",
            "detection_profile": detection_profile,
            "use_neural_fallback": "true" if use_neural_fallback else "false",
        }
        if include_extracted_text:
            form["include_extracted_text"] = "true"
        if categories:
            form["categories"] = ",".join(categories)
        return self._post_multipart(
            "/documents/process",
            files={"file": (filename, content, mime_type)},
            data=form,
            auth_token=auth_token,
            op_timeout=75.0,
        )

    def _get_bytes(
        self,
        route_path: str,
        *,
        auth_token: str,
        params: dict[str, Any] | None = None,
        op_timeout: float = 45.0,
    ) -> tuple[bool, int | None, bytes, dict[str, str], str | None]:
        trusted, reason = is_trusted_backend_url(self.base_url)
        if not trusted:
            return False, None, b"", {}, reason or "Untrusted backend origin."
        url = self._url(route_path)
        headers = {"Authorization": f"Bearer {auth_token}"}
        try:
            with httpx.Client(timeout=op_timeout) as client:
                resp = client.get(url, params=params, headers=headers)
            if 200 <= resp.status_code < 300:
                return True, resp.status_code, resp.content, dict(resp.headers), None
            try:
                err_data = resp.json()
            except ValueError:
                err_data = {}
            _, err_msg = _friendly_http_error(resp.status_code, err_data if isinstance(err_data, dict) else {})
            return False, resp.status_code, b"", {}, err_msg
        except httpx.TimeoutException:
            return False, None, b"", {}, "Request timed out fetching document bytes."
        except httpx.HTTPError as exc:
            return False, None, b"", {}, f"Could not connect to FastAPI backend ({type(exc).__name__})."

    def prepare_redaction(
        self,
        *,
        auth_token: str,
        filename: str,
        content: bytes,
        mime_type: str,
        categories: list[str] | None = None,
        include_indian_pii: bool = True,
        detection_profile: str = "hybrid_document_aware",
        use_neural_fallback: bool = False,
    ) -> APIResult:
        form: dict[str, str] = {
            "include_indian_pii": "true" if include_indian_pii else "false",
            "detection_profile": detection_profile,
            "use_neural_fallback": "true" if use_neural_fallback else "false",
        }
        if categories:
            form["categories"] = ",".join(categories)
        return self._post_multipart(
            "/pii/redaction/prepare",
            files={"file": (filename, content, mime_type)},
            data=form,
            auth_token=auth_token,
            op_timeout=90.0,
        )

    def get_redaction_session(self, *, auth_token: str, redaction_id: str) -> APIResult:
        return self._request_json(
            "GET",
            f"/pii/redaction/{redaction_id}",
            auth_token=auth_token,
            op_timeout=15.0,
        )

    def update_redaction_regions(
        self,
        *,
        auth_token: str,
        redaction_id: str,
        selected_region_ids: list[str] | None = None,
        select_all: bool | None = None,
        add_manual_boxes: list[dict[str, Any]] | None = None,
        remove_region_ids: list[str] | None = None,
    ) -> APIResult:
        body: dict[str, Any] = {
            "selected_region_ids": selected_region_ids,
            "select_all": select_all,
            "add_manual_boxes": add_manual_boxes or [],
            "remove_region_ids": remove_region_ids or [],
        }
        return self._request_json(
            "PATCH",
            f"/pii/redaction/{redaction_id}/regions",
            json_body=body,
            auth_token=auth_token,
            op_timeout=20.0,
        )

    def fetch_redaction_preview(
        self,
        *,
        auth_token: str,
        redaction_id: str,
        page: int = 1,
        kind: str = "original",
        show_boxes: bool = True,
    ) -> tuple[bool, bytes, str | None]:
        ok, _, content, _, err = self._get_bytes(
            f"/pii/redaction/{redaction_id}/preview",
            auth_token=auth_token,
            params={"page": int(page), "kind": kind, "show_boxes": "true" if show_boxes else "false"},
            op_timeout=30.0,
        )
        return ok, content, err

    def generate_redacted_document(
        self,
        *,
        auth_token: str,
        redaction_id: str,
        confirmed: bool,
        expected_original_sha256: str,
        expected_plan_sha256: str,
        export_format: str = "auto",
    ) -> APIResult:
        return self._request_json(
            "POST",
            f"/pii/redaction/{redaction_id}/generate",
            json_body={
                "confirmed": confirmed,
                "expected_original_sha256": expected_original_sha256,
                "expected_plan_sha256": expected_plan_sha256,
                "export_format": export_format,
            },
            auth_token=auth_token,
            op_timeout=90.0,
        )

    def download_redacted_document(
        self,
        *,
        auth_token: str,
        redaction_id: str,
    ) -> tuple[bool, bytes, dict[str, str], str | None]:
        ok, _, content, headers, err = self._get_bytes(
            f"/pii/redaction/{redaction_id}/download",
            auth_token=auth_token,
            op_timeout=45.0,
        )
        return ok, content, headers, err

    def delete_redaction_session(self, *, auth_token: str, redaction_id: str) -> APIResult:
        return self._request_json(
            "DELETE",
            f"/pii/redaction/{redaction_id}",
            auth_token=auth_token,
            op_timeout=15.0,
        )

    # ------------------------------------------------------------------
    # Stage 3 Resumable Analysis, Extraction, Validation & HITL
    # ------------------------------------------------------------------
    def start_analysis(
        self,
        *,
        auth_token: str,
        filename: str,
        content: bytes,
        mime_type: str,
        masking_mode: str = "entity_replacement",
        mask_dates: bool = False,
        mask_institution_names: bool = False,
        caller_redactions: str = "",
    ) -> APIResult:
        form: dict[str, str] = {
            "masking_mode": masking_mode,
            "mask_dates": "true" if mask_dates else "false",
            "mask_institution_names": "true" if mask_institution_names else "false",
        }
        if caller_redactions.strip():
            form["caller_redactions"] = caller_redactions.strip()
        return self._post_multipart(
            "/analysis/start",
            files={"file": (filename, content, mime_type)},
            data=form,
            auth_token=auth_token,
            op_timeout=75.0,
        )

    def get_analysis_status(
        self, *, auth_token: str, workflow_id: str, workflow_token: str
    ) -> APIResult:
        return self._request_json(
            "GET",
            f"/analysis/{workflow_id}",
            auth_token=auth_token,
            extra_headers={"X-Workflow-Token": workflow_token},
            op_timeout=15.0,
        )

    def get_analysis_review(
        self, *, auth_token: str, workflow_id: str, workflow_token: str
    ) -> APIResult:
        return self._request_json(
            "GET",
            f"/analysis/{workflow_id}/review",
            auth_token=auth_token,
            extra_headers={"X-Workflow-Token": workflow_token},
            op_timeout=15.0,
        )

    def authorize_analysis(
        self,
        *,
        auth_token: str,
        workflow_id: str,
        workflow_token: str,
        approved: bool,
        expected_payload_sha256: str,
        checkpoint: str | None = None,
        expected_operation: str | None = None,
        additional_redactions: list[str] | None = None,
        manual_document_type: str | None = None,
        confirm_semantic_suggestion: bool = False,
    ) -> APIResult:
        body: dict[str, Any] = {
            "approved": approved,
            "expected_payload_sha256": expected_payload_sha256,
            "additional_redactions": additional_redactions or [],
            "confirm_semantic_suggestion": confirm_semantic_suggestion,
        }
        if checkpoint is not None:
            body["checkpoint"] = checkpoint
        if expected_operation is not None:
            body["expected_operation"] = expected_operation
        if manual_document_type is not None:
            body["manual_document_type"] = manual_document_type
        return self._request_json(
            "POST",
            f"/analysis/{workflow_id}/authorize",
            json_body=body,
            auth_token=auth_token,
            extra_headers={"X-Workflow-Token": workflow_token},
            op_timeout=90.0,
        )

    def confirm_analysis_classification(
        self,
        *,
        auth_token: str,
        workflow_id: str,
        workflow_token: str,
        confirm_suggested_label: bool,
        manual_document_type: str | None = None,
    ) -> APIResult:
        body: dict[str, Any] = {"confirm_suggested_label": confirm_suggested_label}
        if manual_document_type is not None:
            body["manual_document_type"] = manual_document_type
        return self._request_json(
            "POST",
            f"/analysis/{workflow_id}/confirm-classification",
            json_body=body,
            auth_token=auth_token,
            extra_headers={"X-Workflow-Token": workflow_token},
            op_timeout=90.0,
        )

    def delete_analysis(
        self, *, auth_token: str, workflow_id: str, workflow_token: str
    ) -> APIResult:
        return self._request_json(
            "DELETE",
            f"/analysis/{workflow_id}",
            auth_token=auth_token,
            extra_headers={"X-Workflow-Token": workflow_token},
            op_timeout=15.0,
        )

    # ------------------------------------------------------------------
    # Stage 4 Document Library, Semantic Search & Grounded Q&A
    # ------------------------------------------------------------------
    def upload_rag_document(
        self,
        *,
        auth_token: str,
        filename: str,
        content: bytes,
        mime_type: str,
        document_category: str | None = None,
    ) -> APIResult:
        form = {"document_category": document_category} if document_category else None
        return self._post_multipart(
            "/rag/documents",
            files={"file": (filename, content, mime_type)},
            data=form,
            auth_token=auth_token,
            op_timeout=75.0,
        )

    def list_rag_documents(self, *, auth_token: str) -> APIResult:
        return self._request_json("GET", "/rag/documents", auth_token=auth_token, op_timeout=20.0)

    def get_rag_document(self, *, auth_token: str, document_id: str) -> APIResult:
        return self._request_json(
            "GET", f"/rag/documents/{document_id}", auth_token=auth_token, op_timeout=20.0
        )

    def delete_rag_document(self, *, auth_token: str, document_id: str) -> APIResult:
        return self._request_json(
            "DELETE", f"/rag/documents/{document_id}", auth_token=auth_token, op_timeout=20.0
        )

    def search_rag_documents(
        self,
        *,
        auth_token: str,
        query: str,
        top_k: int = 5,
        min_score: float = 0.30,
        max_context_chars: int = 6000,
        document_id: str | None = None,
        document_category: str | None = None,
    ) -> APIResult:
        body: dict[str, Any] = {
            "query": query,
            "top_k": top_k,
            "min_score": min_score,
            "max_context_chars": max_context_chars,
        }
        if document_id:
            body["document_id"] = document_id
        if document_category:
            body["document_category"] = document_category
        return self._request_json(
            "POST", "/rag/search", json_body=body, auth_token=auth_token, op_timeout=30.0
        )

    def prepare_rag_qa(
        self,
        *,
        auth_token: str,
        question: str,
        top_k: int = 5,
        min_score: float = 0.30,
        max_context_chars: int = 6000,
        document_id: str | None = None,
        document_category: str | None = None,
        caller_redactions: list[str] | None = None,
    ) -> APIResult:
        body: dict[str, Any] = {
            "question": question,
            "top_k": top_k,
            "min_score": min_score,
            "max_context_chars": max_context_chars,
            "caller_redactions": caller_redactions or [],
        }
        if document_id:
            body["document_id"] = document_id
        if document_category:
            body["document_category"] = document_category
        return self._request_json(
            "POST", "/rag/qa/prepare", json_body=body, auth_token=auth_token, op_timeout=45.0
        )

    def authorize_rag_qa(
        self,
        *,
        auth_token: str,
        preparation_id: str,
        approved: bool,
        expected_payload_sha256: str,
    ) -> APIResult:
        return self._request_json(
            "POST",
            f"/rag/qa/{preparation_id}/authorize",
            json_body={"approved": approved, "expected_payload_sha256": expected_payload_sha256},
            auth_token=auth_token,
            op_timeout=90.0,
        )

    def cancel_rag_qa(self, *, auth_token: str, preparation_id: str) -> APIResult:
        return self._request_json(
            "DELETE", f"/rag/qa/{preparation_id}", auth_token=auth_token, op_timeout=15.0
        )

    # ------------------------------------------------------------------
    # Stage 5 LangGraph + Google ADK Agent Workflows
    # ------------------------------------------------------------------
    def start_agent_workflow_json(
        self, *, auth_token: str, payload: dict[str, Any]
    ) -> APIResult:
        return self._request_json(
            "POST",
            "/agents/workflows",
            json_body=payload,
            auth_token=auth_token,
            op_timeout=90.0,
        )

    def start_agent_workflow_upload(
        self,
        *,
        auth_token: str,
        filename: str,
        content: bytes,
        mime_type: str,
        form_fields: dict[str, str],
    ) -> APIResult:
        return self._post_multipart(
            "/agents/workflows",
            files={"file": (filename, content, mime_type)},
            data=form_fields,
            auth_token=auth_token,
            op_timeout=90.0,
        )

    def get_agent_workflow_status(self, *, auth_token: str, workflow_id: str) -> APIResult:
        return self._request_json(
            "GET", f"/agents/workflows/{workflow_id}", auth_token=auth_token, op_timeout=20.0
        )

    def get_agent_workflow_review(self, *, auth_token: str, workflow_id: str) -> APIResult:
        return self._request_json(
            "GET",
            f"/agents/workflows/{workflow_id}/review",
            auth_token=auth_token,
            op_timeout=20.0,
        )

    def resume_agent_workflow(
        self,
        *,
        auth_token: str,
        workflow_id: str,
        approved: bool,
        expected_payload_sha256: str,
        manual_category_override: str | None = None,
        confirm_semantic_suggestion: bool = True,
        additional_redactions: list[str] | None = None,
    ) -> APIResult:
        body: dict[str, Any] = {
            "approved": approved,
            "expected_payload_sha256": expected_payload_sha256,
            "confirm_semantic_suggestion": confirm_semantic_suggestion,
            "additional_redactions": additional_redactions or [],
        }
        if manual_category_override is not None:
            body["manual_category_override"] = manual_category_override
        return self._request_json(
            "POST",
            f"/agents/workflows/{workflow_id}/resume",
            json_body=body,
            auth_token=auth_token,
            op_timeout=90.0,
        )

    def cancel_agent_workflow(self, *, auth_token: str, workflow_id: str) -> APIResult:
        return self._request_json(
            "DELETE", f"/agents/workflows/{workflow_id}", auth_token=auth_token, op_timeout=15.0
        )

    # ------------------------------------------------------------------
    # Live Health & Readiness Diagnostics (Unauthenticated Safe Metadata)
    # ------------------------------------------------------------------
    def fetch_readiness_snapshot(self) -> BackendReadinessSnapshot:
        """Query existing non-mutating Stage 1-5 readiness endpoints cleanly (fast offline short-circuit)."""
        checked_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
        probes: tuple[tuple[str, str], ...] = (
            ("health", "/health"),
            ("classification", "/ready"),
            ("pii", "/pii/ready"),
            ("genai", "/genai/ready"),
            ("rag", "/rag/ready"),
            ("agents", "/agents/ready"),
        )
        results: dict[str, EndpointDiagnostic] = {}
        first_error: str | None = None
        any_reachable = False
        model_info_data: dict[str, Any] | None = None

        snap_timeout = httpx.Timeout(
            connect=self.timeout_seconds,
            read=max(self.timeout_seconds, 5.0),
            write=self.timeout_seconds,
            pool=self.timeout_seconds,
        )
        with httpx.Client(timeout=snap_timeout) as client:
            for key, path in probes:
                if key != "health" and not any_reachable:
                    results[key] = EndpointDiagnostic(
                        name=key,
                        path=f"{self.api_prefix}{path}",
                        reachable=False,
                        status_code=None,
                        summary="Unreachable",
                        payload={},
                    )
                    continue

                ok, code, payload, err = self._get_json(client, path)
                if ok:
                    any_reachable = True
                    summary = self._summarize_probe(key, code, payload)
                else:
                    if first_error is None:
                        first_error = err
                    summary = "Unreachable"
                results[key] = EndpointDiagnostic(
                    name=key,
                    path=f"{self.api_prefix}{path}",
                    reachable=ok,
                    status_code=code,
                    summary=summary,
                    payload=payload,
                )

            if any_reachable:
                m_ok, m_code, m_data, _ = self._get_json(client, "/model/info")
                if m_ok and m_code == 200:
                    model_info_data = m_data

        if not any_reachable:
            overall = "Offline"
        elif results["classification"].status_code == 200 and results["pii"].status_code == 200:
            overall = "Connected"
        else:
            overall = "Degraded"

        return BackendReadinessSnapshot(
            base_url=self.base_url,
            checked_at_utc=checked_at,
            backend_online=any_reachable,
            overall_status=overall,
            error_message=first_error if not any_reachable else None,
            services=results,
            model_info=model_info_data,
        )

    @staticmethod
    def _summarize_probe(key: str, code: int | None, payload: dict[str, Any]) -> str:
        if code is None:
            return "Unreachable"
        if key == "health":
            return "Running" if code == 200 and payload.get("running") else f"HTTP {code}"
        if key == "classification":
            return f"Ready ({payload.get('active_model_version', 'v2')})" if payload.get("ready") else "Unavailable"
        if key == "pii":
            return f"Ready ({payload.get('detection_mode', 'hybrid')})" if payload.get("ready") else "Unavailable"
        if key == "genai":
            if not payload.get("genai_enabled"):
                return "Disabled (GENAI_ENABLED=false)"
            if payload.get("api_key_configured") is False:
                return "API Key Missing"
            return "Enabled"
        if key == "rag":
            st_val = str(payload.get("status", "unknown"))
            return "Ready" if st_val == "ready" else ("Disabled (RAG_ENABLED=false)" if st_val == "disabled" else "Degraded")
        if key == "agents":
            st_val = str(payload.get("status", "unknown"))
            if st_val == "ready":
                if "adk_enabled" not in payload:
                    return "Ready"
                if payload.get("adk_enabled"):
                    if payload.get("genai_enabled") and payload.get("api_key_configured") is not False:
                        return "Ready (LangGraph + ADK)"
                    return "Ready (ADK Gated)"
                return "Ready (LangGraph Only)"
            return "Disabled (AGENT_ENABLED=false)" if st_val == "disabled" else "Degraded"
        return f"HTTP {code}"

    # ------------------------------------------------------------------
    # Active OpenAPI Endpoint Map
    # ------------------------------------------------------------------
    @property
    def planned_endpoints(self) -> dict[str, str]:
        """Return OpenAPI endpoint map aligned with existing Stage 1-6 backend routes."""
        return {
            "auth_register": f"{self.api_prefix}/auth/register",
            "auth_login": f"{self.api_prefix}/auth/login",
            "auth_logout": f"{self.api_prefix}/auth/logout",
            "auth_me": f"{self.api_prefix}/auth/me",
            "auth_change_password": f"{self.api_prefix}/auth/change-password",
            "auth_dashboard": f"{self.api_prefix}/auth/dashboard",
            "health": f"{self.api_prefix}/health",
            "ready": f"{self.api_prefix}/ready",
            "model_info": f"{self.api_prefix}/model/info",
            "classify_file": f"{self.api_prefix}/classify",
            "classify_batch": f"{self.api_prefix}/classify/batch",
            "classify_text": f"{self.api_prefix}/classify/text",
            "pii_ready": f"{self.api_prefix}/pii/ready",
            "pii_detect": f"{self.api_prefix}/pii/detect",
            "pii_mask": f"{self.api_prefix}/pii/mask",
            "documents_process": f"{self.api_prefix}/documents/process",
            "genai_ready": f"{self.api_prefix}/genai/ready",
            "analysis_start": f"{self.api_prefix}/analysis/start",
            "analysis_status": f"{self.api_prefix}/analysis/{{workflow_id}}",
            "analysis_review": f"{self.api_prefix}/analysis/{{workflow_id}}/review",
            "analysis_authorize": f"{self.api_prefix}/analysis/{{workflow_id}}/authorize",
            "analysis_confirm": f"{self.api_prefix}/analysis/{{workflow_id}}/confirm-classification",
            "rag_ready": f"{self.api_prefix}/rag/ready",
            "rag_documents": f"{self.api_prefix}/rag/documents",
            "rag_search": f"{self.api_prefix}/rag/search",
            "rag_qa_prepare": f"{self.api_prefix}/rag/qa/prepare",
            "rag_qa_authorize": f"{self.api_prefix}/rag/qa/{{preparation_id}}/authorize",
            "agents_ready": f"{self.api_prefix}/agents/ready",
            "agents_workflows": f"{self.api_prefix}/agents/workflows",
            "agents_review": f"{self.api_prefix}/agents/workflows/{{workflow_id}}/review",
            "agents_resume": f"{self.api_prefix}/agents/workflows/{{workflow_id}}/resume",
        }
