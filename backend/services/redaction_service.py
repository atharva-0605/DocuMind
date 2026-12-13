"""Authenticated local document redaction session manager and verification service."""

from __future__ import annotations

import asyncio
import hashlib
import logging
import secrets
import threading
import time
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from fastapi import UploadFile

from backend.config import Settings
from backend.schemas import (
    RedactionDeleteResponse,
    RedactionGenerateRequest,
    RedactionGenerateResponse,
    RedactionRegionSchema,
    RedactionRegionUpdateRequest,
    RedactionSessionResponse,
    RedactionSummarySchema,
    RedactionVerificationReportSchema,
)
from backend.services.auth_service import AuthenticatedSession, AuthService
from backend.services.document_service import (
    ExtractedDocument,
    stream_and_extract_upload_with_bytes,
)
from backend.services.pii_service import (
    PIIService,
    _detect_sync,
    _require_ready_pii_service,
    run_pii_bounded,
)
from backend.utils.exceptions import (
    APIError,
    InvalidDocumentError,
    ServiceUnavailableError,
)
from ml.pii.redaction import (
    LocalizedRegion,
    RedactionProcessingError,
    _clamp_norm_rect,
    apply_permanent_image_redaction,
    apply_permanent_pdf_redaction,
    compute_plan_sha256,
    is_duplicate_rect,
    localize_pii_entities,
    render_page_preview_png,
    verify_redacted_document,
)

_logger = logging.getLogger("docusafe.api.redaction")


@dataclass
class _RedactionSession:
    """In-memory transient state for one owner-scoped PDF/image redaction workflow."""

    redaction_id: str
    owner_id: str
    auth_session_id: str | None
    filename: str
    file_format: str
    extraction_method: str
    page_count: int
    original_sha256: str
    source_bytes: bytes
    page_localization_data: tuple[dict[str, Any], ...]
    extraction_quality_flags: tuple[str, ...]
    ocr_quality_report: dict[str, Any] | None
    total_detected_entities: int
    regions: list[LocalizedRegion]
    unresolved_entities: list[dict[str, Any]]
    sensitive_values_by_region: dict[str, str]
    warnings: list[str]
    plan_sha256: str
    review_version: int = 1
    manual_seq: int = 0
    created_monotonic: float = field(default_factory=time.monotonic)
    last_accessed_monotonic: float = field(default_factory=time.monotonic)
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    download_ready: bool = False
    verified_plan_sha256: str | None = None
    export_bytes: bytes | None = None
    export_format: str | None = None
    export_filename: str | None = None
    export_mime_type: str | None = None
    export_mode: str | None = None
    verification_report: dict[str, Any] | None = None


def _parse_bool_str(raw: str | None, *, default: bool, field_name: str) -> bool:
    if raw is None or not raw.strip():
        return default
    low = raw.strip().lower()
    if low in ("true", "1", "yes", "on"):
        return True
    if low in ("false", "0", "no", "off"):
        return False
    raise InvalidDocumentError("INVALID_FORM_BOOLEAN", f"Form field {field_name!r} must be true/false.")


def _supported_exports_for(file_format: str, page_count: int) -> tuple[list[str], str]:
    if file_format == "pdf":
        return ["auto", "pdf"], "pdf"
    if file_format == "tiff" or page_count > 1:
        return ["auto", "tiff", "pdf"], ("tiff" if page_count > 1 else "png")
    return ["auto", "png", "pdf"], "png"


def _redacted_download_name(orig_filename: str, actual_ext: str) -> str:
    stem = Path(orig_filename).stem or "document"
    safe_stem = "".join(c if (c.isalnum() or c in "-_.") else "_" for c in stem).strip("._") or "document"
    return f"{safe_stem}_redacted.{actual_ext}"


class DocumentRedactionService:
    """Owner-isolated, bounded local redaction workflow & verification coordinator."""

    def __init__(
        self,
        settings: Settings,
        *,
        pii_service: PIIService,
        auth_service: AuthService | None = None,
    ) -> None:
        self.settings = settings
        self.pii_service = pii_service
        self.auth_service = auth_service
        self._sessions: dict[str, _RedactionSession] = {}
        self._guard = threading.RLock()

    def _ttl_seconds(self) -> float:
        return float(self.settings.analysis_session_ttl_seconds)

    def _max_sessions(self) -> int:
        return int(self.settings.max_analysis_sessions)

    def _wipe_session(self, sess: _RedactionSession) -> None:
        sess.source_bytes = b""
        sess.export_bytes = None
        sess.sensitive_values_by_region.clear()
        sess.regions.clear()
        sess.unresolved_entities.clear()
        sess.download_ready = False

    def _prune_expired_and_cap(self) -> None:
        now = time.monotonic()
        ttl = self._ttl_seconds()
        with self._guard:
            expired_ids = [
                sid for sid, s in self._sessions.items() if (now - s.last_accessed_monotonic) > ttl
            ]
            for sid in expired_ids:
                s = self._sessions.pop(sid, None)
                if s is not None:
                    self._wipe_session(s)
            while len(self._sessions) >= self._max_sessions():
                oldest_id = min(
                    self._sessions.keys(),
                    key=lambda k: self._sessions[k].last_accessed_monotonic,
                )
                s = self._sessions.pop(oldest_id, None)
                if s is not None:
                    self._wipe_session(s)

    def invalidate_auth_session(self, auth_session_id: str, user_id: str) -> None:
        """Purge redaction sessions tied to a revoked/logged-out auth session cleanly."""
        with self._guard:
            to_remove = [
                sid
                for sid, s in self._sessions.items()
                if s.owner_id == user_id and (not auth_session_id or s.auth_session_id == auth_session_id)
            ]
            for sid in to_remove:
                s = self._sessions.pop(sid, None)
                if s is not None:
                    self._wipe_session(s)

    def shutdown_cleanup(self) -> None:
        with self._guard:
            for s in self._sessions.values():
                self._wipe_session(s)
            self._sessions.clear()

    def _get_owned_session(self, redaction_id: str, auth_session: AuthenticatedSession) -> _RedactionSession:
        self._prune_expired_and_cap()
        with self._guard:
            sess = self._sessions.get(redaction_id.strip())
            if sess is None:
                raise APIError(
                    404,
                    "REDACTION_SESSION_NOT_FOUND",
                    "Redaction session was not found, expired, or was cleared.",
                )
            if sess.owner_id != auth_session.user_id:
                raise APIError(
                    403,
                    "CROSS_OWNER_REDACTION_ACCESS",
                    "Access denied: redaction session belongs to another authenticated user.",
                )
            sess.last_accessed_monotonic = time.monotonic()
            return sess

    def _to_session_response(self, request_id: str, sess: _RedactionSession) -> RedactionSessionResponse:
        now = time.monotonic()
        rem_ttl = max(0.0, self._ttl_seconds() - (now - sess.last_accessed_monotonic))
        supported, default_fmt = _supported_exports_for(sess.file_format, sess.page_count)
        sel_cnt = sum(1 for r in sess.regions if r.selected)
        man_cnt = sum(1 for r in sess.regions if r.source == "manual")
        ver_schema = (
            RedactionVerificationReportSchema(**sess.verification_report)
            if sess.verification_report is not None
            else None
        )
        return RedactionSessionResponse(
            request_id=request_id,
            redaction_id=sess.redaction_id,
            filename=sess.filename,
            file_format=sess.file_format,
            extraction_method=sess.extraction_method,
            page_count=sess.page_count,
            original_sha256=sess.original_sha256,
            plan_sha256=sess.plan_sha256,
            review_version=sess.review_version,
            supported_export_formats=supported,
            default_export_format=default_fmt,
            regions=[RedactionRegionSchema(**r.to_public_dict()) for r in sess.regions],
            unresolved_entities=list(sess.unresolved_entities),
            summary=RedactionSummarySchema(
                total_detected_entities=sess.total_detected_entities,
                total_localized_regions=len(sess.regions),
                selected_regions_count=sel_cnt,
                manual_regions_count=man_cnt,
                unresolved_detections_count=len(sess.unresolved_entities),
                pages_processed=sess.page_count,
            ),
            download_ready=sess.download_ready,
            export_format=sess.export_format,
            export_filename=sess.export_filename,
            export_mime_type=sess.export_mime_type,
            export_mode=sess.export_mode,
            verification_report=ver_schema,
            extraction_quality_flags=list(sess.extraction_quality_flags),
            ocr_quality_report=sess.ocr_quality_report,
            warnings=list(sess.warnings),
            expires_in_seconds=round(rem_ttl, 2),
        )

    async def prepare_redaction(
        self,
        *,
        upload: UploadFile,
        form_fields: Mapping[str, str],
        auth_session: AuthenticatedSession,
        request_id: str,
        ocr_semaphore: asyncio.Semaphore,
        pii_semaphore: asyncio.Semaphore,
        active_workers: set[asyncio.Task[Any]] | None = None,
    ) -> RedactionSessionResponse:
        """Extract document once (reusing TSV/PyMuPDF coordinates), detect Stage 2 PII locally, and localize regions."""
        bundle = _require_ready_pii_service(self.pii_service)
        raw_cat = (form_fields.get("categories") or "").strip()
        categories: list[str] | None = None
        if raw_cat:
            categories = [c.strip().upper() for c in raw_cat.split(",") if c.strip()] or None
        include_indian = _parse_bool_str(form_fields.get("include_indian_pii"), default=True, field_name="include_indian_pii")
        use_neural_fallback = _parse_bool_str(form_fields.get("use_neural_fallback"), default=False, field_name="use_neural_fallback")
        det_profile = (form_fields.get("detection_profile") or "hybrid_document_aware").strip() or "hybrid_document_aware"

        extracted, _, source_bytes = await stream_and_extract_upload_with_bytes(
            upload,
            self.settings,
            ocr_semaphore,
            active_workers=active_workers,
        )
        if not extracted.raw_text.strip():
            raise InvalidDocumentError(
                "EMPTY_DOCUMENT_TEXT",
                "No readable text could be extracted from the document; you may inspect pages and draw manual regions if needed, or upload a clearer file.",
            )

        det_out = await run_pii_bounded(
            lambda: _detect_sync(
                bundle,
                text=extracted.raw_text,
                categories=categories,
                include_indian_pii=include_indian,
                detection_profile=det_profile,
                use_neural_fallback=use_neural_fallback,
            ),
            settings=self.settings,
            pii_semaphore=pii_semaphore,
            active_workers=active_workers,
        )

        entities_meta = list(det_out.get("entities") or [])
        regions, unresolved = localize_pii_entities(
            raw_text=extracted.raw_text,
            raw_page_texts=extracted.raw_page_texts,
            page_localization_data=extracted.page_localization_data,
            entities_meta=entities_meta,
            source_bytes=source_bytes,
            file_format=extracted.file_format,
        )

        # Transiently bind literal substrings ONLY in server memory for post-redaction verification
        sens_values: dict[str, str] = {}
        for r in regions:
            if r.char_start is not None and r.char_end is not None:
                sens_values[r.region_id] = extracted.raw_text[r.char_start : r.char_end]

        orig_sha = hashlib.sha256(source_bytes).hexdigest()
        plan_sha = compute_plan_sha256(orig_sha, regions)
        warnings: list[str] = []
        if unresolved:
            warnings.append(
                f"{len(unresolved)} detected span(s) could not be localized to exact coordinates; draw manual box(es) if sensitive."
            )
        if extracted.ocr_quality_report and extracted.ocr_quality_report.get("potentially_unreliable_ocr"):
            warnings.append("OCR quality remained low on part of this document; carefully verify all pages before export.")

        red_id = f"red_{secrets.token_hex(12)}"
        sess = _RedactionSession(
            redaction_id=red_id,
            owner_id=auth_session.user_id,
            auth_session_id=auth_session.session_id,
            filename=extracted.filename,
            file_format=extracted.file_format,
            extraction_method=extracted.extraction_method,
            page_count=extracted.page_count,
            original_sha256=orig_sha,
            source_bytes=source_bytes,
            page_localization_data=extracted.page_localization_data,
            extraction_quality_flags=extracted.extraction_quality_flags,
            ocr_quality_report=extracted.ocr_quality_report,
            total_detected_entities=int(det_out.get("total_detected_entities", 0)),
            regions=regions,
            unresolved_entities=unresolved,
            sensitive_values_by_region=sens_values,
            warnings=warnings,
            plan_sha256=plan_sha,
        )
        self._prune_expired_and_cap()
        with self._guard:
            self._sessions[red_id] = sess

        _logger.info(
            "Prepared local redaction session request_id=%s redaction_id=%s fmt=%s pages=%d regions=%d unresolved=%d",
            request_id,
            red_id,
            extracted.file_format,
            extracted.page_count,
            len(regions),
            len(unresolved),
        )
        return self._to_session_response(request_id, sess)

    def get_session(
        self,
        *,
        redaction_id: str,
        auth_session: AuthenticatedSession,
        request_id: str,
    ) -> RedactionSessionResponse:
        sess = self._get_owned_session(redaction_id, auth_session)
        return self._to_session_response(request_id, sess)

    def update_regions(
        self,
        *,
        redaction_id: str,
        body: RedactionRegionUpdateRequest,
        auth_session: AuthenticatedSession,
        request_id: str,
    ) -> RedactionSessionResponse:
        """Apply selection toggles, manual rectangle additions, or removals, invalidating any prior export."""
        sess = self._get_owned_session(redaction_id, auth_session)
        if sess.lock.locked():
            raise APIError(409, "REDACTION_GENERATION_IN_PROGRESS", "Cannot modify regions while generation is running.")

        # Validate manual inputs BEFORE mutating session state
        remove_set = set(body.remove_region_ids or [])
        surviving_regions = [r for r in sess.regions if r.region_id not in remove_set]
        new_manual_regions: list[LocalizedRegion] = []
        seq = sess.manual_seq
        for mbox in body.add_manual_boxes:
            if mbox.page < 1 or mbox.page > sess.page_count:
                raise InvalidDocumentError(
                    "INVALID_PAGE_NUMBER",
                    f"Manual redaction page {mbox.page} is outside valid range 1..{sess.page_count}.",
                )
            try:
                clamped = _clamp_norm_rect([mbox.x0_norm, mbox.y0_norm, mbox.x1_norm, mbox.y1_norm])
            except ValueError as exc:
                raise InvalidDocumentError("INVALID_BOUNDING_BOX", str(exc)) from exc

            same_page_rects: list[Sequence[float]] = []
            for reg in (*surviving_regions, *new_manual_regions):
                if reg.page == int(mbox.page):
                    same_page_rects.append(reg.bbox_norm)
                    same_page_rects.extend(reg.rects_norm)
            if is_duplicate_rect(clamped, same_page_rects):
                raise APIError(
                    409,
                    "DUPLICATE_REDACTION_REGION",
                    "This redaction region already exists on the selected page.",
                )

            seq += 1
            cat = (mbox.entity_category or "MANUAL_REDACTED").strip().upper()[:40] or "MANUAL_REDACTED"
            new_manual_regions.append(
                LocalizedRegion(
                    region_id=f"man_{seq:03d}",
                    page=int(mbox.page),
                    entity_category=cat,
                    base_label=cat,
                    bbox_norm=clamped,
                    rects_norm=[clamped],
                    source="manual",
                    detection_method="manual_rectangle",
                    confidence=1.0,
                    selected=True,
                    localized=True,
                    note=(mbox.note or "Manual reviewer selection").strip()[:120],
                )
            )

        if remove_set:
            sess.regions = surviving_regions
            for rid in remove_set:
                sess.sensitive_values_by_region.pop(rid, None)

        if body.select_all is not None:
            for r in sess.regions:
                r.selected = bool(body.select_all)

        if body.selected_region_ids is not None:
            wanted = set(body.selected_region_ids)
            known_ids = {r.region_id for r in sess.regions}
            unknown_ids = sorted(wanted - known_ids)
            if unknown_ids:
                raise InvalidDocumentError(
                    "UNKNOWN_REGION_ID",
                    f"Unknown region_id(s): {unknown_ids[:5]}",
                )
            for r in sess.regions:
                r.selected = r.region_id in wanted

        sess.manual_seq = seq
        sess.regions.extend(new_manual_regions)

        # Changing any selection or region strictly invalidates prior approval, verification, and cached file
        sess.plan_sha256 = compute_plan_sha256(sess.original_sha256, sess.regions)
        sess.review_version += 1
        sess.download_ready = False
        sess.verified_plan_sha256 = None
        sess.export_bytes = None
        sess.export_format = None
        sess.export_filename = None
        sess.export_mime_type = None
        sess.export_mode = None
        sess.verification_report = None

        return self._to_session_response(request_id, sess)

    def render_preview(
        self,
        *,
        redaction_id: str,
        page: int,
        kind: Literal["original", "proposed"],
        show_boxes: bool,
        auth_session: AuthenticatedSession,
    ) -> bytes:
        sess = self._get_owned_session(redaction_id, auth_session)
        if page < 1 or page > sess.page_count:
            raise InvalidDocumentError(
                "INVALID_PAGE_NUMBER",
                f"Page {page} is outside valid range 1..{sess.page_count}.",
            )
        return render_page_preview_png(
            source_bytes=sess.source_bytes,
            file_format=sess.file_format,
            page=page,
            regions=sess.regions,
            kind=kind,
            show_boxes=show_boxes,
        )

    async def generate_redacted_document(
        self,
        *,
        redaction_id: str,
        body: RedactionGenerateRequest,
        auth_session: AuthenticatedSession,
        request_id: str,
    ) -> RedactionGenerateResponse:
        """Apply permanent PDF/image redaction and verify before enabling downloads."""
        sess = self._get_owned_session(redaction_id, auth_session)
        if not body.confirmed:
            raise APIError(
                400,
                "REDACTION_CONFIRMATION_REQUIRED",
                "Explicit confirmation (confirmed=true) is required before generating redacted files.",
            )
        if sess.lock.locked():
            raise APIError(
                409,
                "CONCURRENT_REDACTION_GENERATION",
                "Redaction generation is already in progress for this session.",
            )

        async with sess.lock:
            if (
                body.expected_original_sha256 != sess.original_sha256
                or body.expected_plan_sha256 != sess.plan_sha256
            ):
                raise APIError(
                    409,
                    "STALE_REDACTION_APPROVAL",
                    "Document or selected redaction regions changed since review. Refresh and confirm the updated plan.",
                )

            selected_regions = [r for r in sess.regions if r.selected]
            if not selected_regions:
                raise InvalidDocumentError(
                    "NO_REDACTION_REGIONS_SELECTED",
                    "Select at least one detected region or draw a manual box before generating the redacted file.",
                )
            for reg in selected_regions:
                if not reg.localized or not reg.rects_norm:
                    raise InvalidDocumentError(
                        "UNLOCALIZED_SELECTED_REGION",
                        f"Selected region {reg.region_id} lacks verified coordinates and cannot be skipped silently.",
                    )

            t0 = time.perf_counter()

            def _execute_and_verify() -> tuple[bytes, str, str, str, dict[str, Any]]:
                if sess.file_format == "pdf":
                    if body.export_format not in ("auto", "pdf"):
                        raise InvalidDocumentError(
                            "UNSUPPORTED_EXPORT_FORMAT",
                            f"PDF sources export as 'pdf' (got {body.export_format!r}).",
                        )
                    out_bytes, mode_name = apply_permanent_pdf_redaction(
                        source_bytes=sess.source_bytes,
                        regions=sess.regions,
                        page_localization_data=sess.page_localization_data,
                    )
                    report = verify_redacted_document(
                        exported_bytes=out_bytes,
                        export_format="pdf",
                        expected_page_count=sess.page_count,
                        regions=sess.regions,
                        sensitive_values_by_region=sess.sensitive_values_by_region,
                        tesseract_cmd=self.settings.tesseract_cmd,
                    )
                    # Fail-safe automatic escalation to sanitized rasterized PDF if native redaction left residual exposure
                    if not report["verified"] and mode_name != "sanitized_rasterized_pdf":
                        bad_pages = set(report.get("affected_pages_requiring_raster") or range(1, sess.page_count + 1))
                        out_bytes, mode_name = apply_permanent_pdf_redaction(
                            source_bytes=sess.source_bytes,
                            regions=sess.regions,
                            page_localization_data=sess.page_localization_data,
                            force_rasterize_pages=bad_pages,
                        )
                        report = verify_redacted_document(
                            exported_bytes=out_bytes,
                            export_format="pdf",
                            expected_page_count=sess.page_count,
                            regions=sess.regions,
                            sensitive_values_by_region=sess.sensitive_values_by_region,
                            tesseract_cmd=self.settings.tesseract_cmd,
                        )
                    return out_bytes, "pdf", "application/pdf", mode_name, report

                # PNG / JPG / TIFF
                out_bytes, actual_ext, mime, mode_name = apply_permanent_image_redaction(
                    source_bytes=sess.source_bytes,
                    regions=sess.regions,
                    export_format=body.export_format,
                )
                report = verify_redacted_document(
                    exported_bytes=out_bytes,
                    export_format=actual_ext,
                    expected_page_count=sess.page_count,
                    regions=sess.regions,
                    sensitive_values_by_region=sess.sensitive_values_by_region,
                    tesseract_cmd=self.settings.tesseract_cmd,
                )
                return out_bytes, actual_ext, mime, mode_name, report

            try:
                out_bytes, actual_ext, mime, mode_name, report = await asyncio.to_thread(_execute_and_verify)
            except APIError:
                raise
            except RedactionProcessingError as exc:
                raise InvalidDocumentError("REDACTION_EXPORT_FAILED", str(exc)) from exc
            except Exception as exc:
                raise ServiceUnavailableError(
                    "REDACTION_EXECUTION_FAILED",
                    f"Local document redaction failed safely: {type(exc).__name__}",
                ) from exc

            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            sess.verification_report = report

            if not report.get("verified"):
                sess.download_ready = False
                sess.export_bytes = None
                sess.verified_plan_sha256 = None
                failures_txt = "; ".join(report.get("failures") or ["Verification check failed."])
                raise APIError(
                    422,
                    "REDACTION_VERIFICATION_FAILED",
                    f"Post-redaction verification failed and download was blocked: {failures_txt}",
                )

            dl_name = _redacted_download_name(sess.filename, actual_ext)
            sess.export_bytes = out_bytes
            sess.export_format = actual_ext
            sess.export_filename = dl_name
            sess.export_mime_type = mime
            sess.export_mode = mode_name
            sess.verified_plan_sha256 = sess.plan_sha256
            sess.download_ready = True

            if self.auth_service is not None:
                self.auth_service.record_document_history(
                    owner_id=auth_session.user_id,
                    document_name=sess.filename,
                    operation_type="document_redaction",
                    processing_status=f"redacted_{actual_ext}",
                    pii_entities_masked=len(selected_regions),
                )

            _logger.info(
                "Generated verified redacted document request_id=%s redaction_id=%s fmt=%s mode=%s regions=%d ms=%.2f",
                request_id,
                red_id := sess.redaction_id,
                actual_ext,
                mode_name,
                len(selected_regions),
                elapsed_ms,
            )
            return RedactionGenerateResponse(
                request_id=request_id,
                redaction_id=red_id,
                review_version=sess.review_version,
                plan_sha256=sess.plan_sha256,
                download_ready=True,
                export_format=actual_ext,
                export_filename=dl_name,
                export_mime_type=mime,
                export_mode=mode_name,
                export_bytes_len=len(out_bytes),
                verification_report=RedactionVerificationReportSchema(**report),
                processing_time_ms=elapsed_ms,
            )

    def get_download_payload(
        self,
        *,
        redaction_id: str,
        auth_session: AuthenticatedSession,
    ) -> tuple[bytes, str, str]:
        """Return verified redacted bytes ONLY when verification passed for the active plan."""
        sess = self._get_owned_session(redaction_id, auth_session)
        if (
            not sess.download_ready
            or sess.export_bytes is None
            or sess.verified_plan_sha256 != sess.plan_sha256
            or not (sess.verification_report and sess.verification_report.get("verified"))
        ):
            raise APIError(
                409,
                "REDACTION_DOWNLOAD_NOT_VERIFIED",
                "Verified redacted output is not ready for the current region plan. Preview and generate again.",
            )
        return (
            sess.export_bytes,
            sess.export_filename or "redacted_document",
            sess.export_mime_type or "application/octet-stream",
        )

    def delete_session(
        self,
        *,
        redaction_id: str,
        auth_session: AuthenticatedSession,
        request_id: str,
    ) -> RedactionDeleteResponse:
        sess = self._get_owned_session(redaction_id, auth_session)
        with self._guard:
            removed = self._sessions.pop(sess.redaction_id, None)
        if removed is not None:
            self._wipe_session(removed)
        return RedactionDeleteResponse(
            request_id=request_id,
            redaction_id=redaction_id,
            cleared=True,
            message="Temporary redaction source, selections, and generated output were wiped from memory.",
        )
