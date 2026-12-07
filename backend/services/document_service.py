"""Streaming upload validation, safe temporary file lifecycle, and sequential OCR extraction."""

from __future__ import annotations

import asyncio
import gc
import math
import os
import subprocess
import tempfile
import threading
import time
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pymupdf
import pytesseract
from fastapi import UploadFile
from PIL import Image, ImageSequence

from backend.config import Settings
from backend.utils.exceptions import (
    CapacityExceededError,
    InvalidDocumentError,
    PayloadTooLargeError,
    ProcessingTimeoutError,
)
from backend.utils.file_validation import sanitize_filename, validate_upload_signature
from ml.preprocess import (
    PDF_DPI,
    _is_usable_native_text,
    _prepare_image_for_ocr,
    _run_tesseract,
    clean_and_mask_text,
)

_CHUNK_SIZE = 64 * 1024  # 64 KiB streaming read chunks
_DEFAULT_RUN_TESSERACT = _run_tesseract


def _kill_and_reap_process(proc: subprocess.Popen[bytes]) -> None:
    """Terminate/kill an OCR subprocess and reap its exit status cleanly."""
    if proc.poll() is not None:
        return
    try:
        proc.terminate()
        proc.wait(timeout=0.3)
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass
        try:
            proc.wait(timeout=2.0)
        except Exception:
            pass


def _run_tesseract_cancellable(
    img: Image.Image,
    *,
    timeout_sec: float,
    cancel_event: threading.Event | None,
    settings: Settings,
) -> str:
    """Execute OCR, supporting monkeypatched tests and cancellable Tesseract subprocesses."""
    if cancel_event is not None and cancel_event.is_set():
        raise ProcessingTimeoutError("OCR execution was cancelled due to request timeout.")

    # Preserve test monkeypatch compatibility cleanly when _run_tesseract is patched.
    if _run_tesseract is not _DEFAULT_RUN_TESSERACT:
        return _run_tesseract(img, timeout_sec=max(1, int(math.ceil(timeout_sec))))

    tesseract_exe = settings.tesseract_cmd or pytesseract.pytesseract.tesseract_cmd or "tesseract"
    tmp_fd, tmp_png_raw = tempfile.mkstemp(prefix="docusafe_ocr_frame_", suffix=".png")
    os.close(tmp_fd)
    tmp_png = Path(tmp_png_raw)
    proc: subprocess.Popen[bytes] | None = None
    deadline = time.monotonic() + max(0.5, float(timeout_sec))

    try:
        img.save(tmp_png, format="PNG")
        popen_kwargs: dict[str, Any] = {
            "stdout": subprocess.PIPE,
            "stderr": subprocess.PIPE,
        }
        if os.name == "nt":
            popen_kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)

        proc = subprocess.Popen(
            [str(tesseract_exe), str(tmp_png), "stdout", "-l", "eng", "--psm", "3"],
            **popen_kwargs,
        )

        while proc.poll() is None:
            if cancel_event is not None and cancel_event.is_set():
                _kill_and_reap_process(proc)
                raise ProcessingTimeoutError("OCR subprocess cancelled after request timeout.")
            if time.monotonic() >= deadline:
                _kill_and_reap_process(proc)
                raise ProcessingTimeoutError("OCR subprocess exceeded configured processing timeout.")
            time.sleep(0.05)

        stdout_bytes, stderr_bytes = proc.communicate()
        if proc.returncode != 0:
            err_msg = stderr_bytes.decode("utf-8", errors="replace").strip()
            raise pytesseract.TesseractError(proc.returncode or 1, err_msg or "Tesseract exited non-zero.")
        return stdout_bytes.decode("utf-8", errors="replace").strip()
    finally:
        if proc is not None and proc.poll() is None:
            _kill_and_reap_process(proc)
        tmp_png.unlink(missing_ok=True)


@dataclass(frozen=True)
class ExtractedDocument:
    """Cleaned Stage 1 text, raw Stage 2 text, and metadata from a validated document upload."""

    filename: str
    file_format: str
    cleaned_text: str
    extraction_method: str
    page_count: int
    raw_text: str = field(default="", repr=False)
    extraction_quality_flags: tuple[str, ...] = ()
    raw_page_texts: tuple[str, ...] = field(default=(), repr=False)


def _extract_pdf_page_layout_text(page: pymupdf.Page, fallback_raw: str) -> tuple[str, list[str]]:
    """Reconstruct top-to-bottom, left-to-right reading order and column gutters from PyMuPDF words.

    Preserves exact field-label/value relationships on multi-column forms and receipts while
    avoiding unnecessary OCR when native text is already usable.
    """
    words = page.get_text("words")
    if not words:
        sorted_txt = page.get_text("text", sort=True) or fallback_raw
        flags = ["pdf_fallback_sorted_text"] if sorted_txt.strip() != fallback_raw.strip() else []
        return sorted_txt, flags

    # Detect non-monotonic PDF internal stream ordering (large backwards vertical jumps)
    backwards_jumps = sum(
        1 for prev_w, cur_w in zip(words, words[1:]) if float(cur_w[1]) < float(prev_w[1]) - 12.0
    )

    ws = sorted(words, key=lambda w: (float(w[1]), float(w[0])))
    rows: list[list[tuple[Any, ...]]] = []
    cur_row: list[tuple[Any, ...]] = [ws[0]]
    row_anchor_y = float(ws[0][1])
    for w in ws[1:]:
        if abs(float(w[1]) - row_anchor_y) <= 4.5:
            cur_row.append(w)
        else:
            rows.append(cur_row)
            cur_row = [w]
            row_anchor_y = float(w[1])
    rows.append(cur_row)

    out_lines: list[str] = []
    for r in rows:
        r.sort(key=lambda w: float(w[0]))
        parts: list[str] = [str(r[0][4])]
        for prev_w, nxt_w in zip(r, r[1:]):
            gap = float(nxt_w[0]) - float(prev_w[2])
            parts.append((" | " if gap > 12.0 else " ") + str(nxt_w[4]))
        line_txt = "".join(parts).strip()
        if line_txt:
            out_lines.append(line_txt)

    reconstructed = "\n".join(out_lines)
    flags: list[str] = []
    if backwards_jumps >= 2:
        flags.append("pdf_stream_reading_order_repaired")
    return (reconstructed if reconstructed.strip() else fallback_raw), flags


def _extract_from_temp_file_sync(
    temp_path: Path,
    fmt: str,
    safe_filename: str,
    settings: Settings,
    cancel_event: threading.Event | None = None,
) -> ExtractedDocument:
    """Extract and clean text synchronously using ml.preprocess normalization & OCR primitives."""
    start_ts = time.monotonic()
    Image.MAX_IMAGE_PIXELS = settings.max_image_pixels

    def _remaining_timeout() -> float:
        if cancel_event is not None and cancel_event.is_set():
            raise ProcessingTimeoutError("Document processing cancelled due to timeout.")
        elapsed = time.monotonic() - start_ts
        rem = float(settings.max_processing_seconds) - elapsed
        if rem <= 0.0:
            raise ProcessingTimeoutError("Document processing exceeded configured time limit.")
        return rem

    page_texts: list[str] = []
    raw_page_texts: list[str] = []
    quality_flags: list[str] = []
    extraction_method = "none"
    page_count = 0

    try:
        if fmt == "pdf":
            try:
                pdf_bytes = temp_path.read_bytes()
                doc = pymupdf.open(stream=pdf_bytes, filetype="pdf")
            except Exception as exc:
                raise InvalidDocumentError(
                    "CORRUPT_OR_UNREADABLE_PDF",
                    "Uploaded PDF is corrupted or cannot be parsed.",
                ) from exc

            try:
                if doc.needs_pass:
                    raise InvalidDocumentError(
                        "ENCRYPTED_PDF_NOT_SUPPORTED",
                        "Password-protected or encrypted PDFs are not supported.",
                    )
                page_count = len(doc)
                if page_count == 0:
                    raise InvalidDocumentError("EMPTY_PDF", "Uploaded PDF contains zero pages.")
                if page_count > settings.max_document_pages:
                    raise InvalidDocumentError(
                        "EXCESSIVE_PAGE_COUNT",
                        f"Document has {page_count} pages, exceeding maximum limit of {settings.max_document_pages}.",
                    )

                native_pages = 0
                ocr_pages = 0
                for page in doc:
                    rem = _remaining_timeout()
                    native = page.get_text("text") or ""
                    if _is_usable_native_text(native):
                        layout_text, page_flags = _extract_pdf_page_layout_text(page, native)
                        page_texts.append(native)
                        raw_page_texts.append(layout_text)
                        for flg in page_flags:
                            if flg not in quality_flags:
                                quality_flags.append(flg)
                        native_pages += 1
                    else:
                        pix = page.get_pixmap(dpi=PDF_DPI, colorspace=pymupdf.csGRAY)
                        img = Image.frombytes("L", [pix.width, pix.height], pix.samples)
                        ocr_text = _run_tesseract_cancellable(
                            img,
                            timeout_sec=rem,
                            cancel_event=cancel_event,
                            settings=settings,
                        )
                        page_texts.append(ocr_text)
                        raw_page_texts.append(ocr_text)
                        if "ocr_extraction_used" not in quality_flags:
                            quality_flags.append("ocr_extraction_used")
                        ocr_pages += 1

                if ocr_pages == 0:
                    extraction_method = "native_pdf"
                elif native_pages == 0:
                    extraction_method = "ocr_pdf"
                else:
                    extraction_method = "hybrid_pdf"
            finally:
                doc.close()

        elif fmt in ("jpg", "png"):
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("error", Image.DecompressionBombWarning)
                    with Image.open(temp_path) as raw_img:
                        w, h = raw_img.size
                        if (w * h) > settings.max_image_pixels:
                            raise InvalidDocumentError(
                                "EXCESSIVE_IMAGE_PIXELS",
                                f"Image dimensions ({w}x{h}) exceed maximum {settings.max_image_pixels:,} pixels.",
                            )
                        rem = _remaining_timeout()
                        prepared = _prepare_image_for_ocr(raw_img)
                        page_texts.append(
                            _run_tesseract_cancellable(
                                prepared,
                                timeout_sec=rem,
                                cancel_event=cancel_event,
                                settings=settings,
                            )
                        )
                        page_count = 1
                        extraction_method = "ocr_image"
            except (InvalidDocumentError, ProcessingTimeoutError):
                raise
            except (Image.DecompressionBombError, Image.DecompressionBombWarning) as exc:
                raise InvalidDocumentError(
                    "EXCESSIVE_IMAGE_PIXELS",
                    "Image exceeds safe decompression pixel limits.",
                ) from exc
            except (pytesseract.TesseractError, RuntimeError) as exc:
                if "timeout" in str(exc).lower():
                    raise ProcessingTimeoutError("OCR timed out while processing image.") from exc
                raise InvalidDocumentError(
                    "OCR_PROCESSING_FAILED",
                    "Failed to run OCR on uploaded image.",
                ) from exc
            except Exception as exc:
                raise InvalidDocumentError(
                    "CORRUPT_OR_UNREADABLE_IMAGE",
                    "Uploaded image is corrupted or unreadable.",
                ) from exc

        elif fmt == "tiff":
            try:
                with Image.open(temp_path) as raw_img:
                    n_frames = int(getattr(raw_img, "n_frames", 1))
                    if n_frames > settings.max_document_pages:
                        raise InvalidDocumentError(
                            "EXCESSIVE_PAGE_COUNT",
                            f"TIFF document has {n_frames} pages, exceeding limit of {settings.max_document_pages}.",
                        )
                    frame_idx = 0
                    for frame in ImageSequence.Iterator(raw_img):
                        frame_idx += 1
                        if frame_idx > settings.max_document_pages:
                            raise InvalidDocumentError(
                                "EXCESSIVE_PAGE_COUNT",
                                f"TIFF page count exceeds limit of {settings.max_document_pages}.",
                            )
                        w, h = frame.size
                        if (w * h) > settings.max_image_pixels:
                            raise InvalidDocumentError(
                                "EXCESSIVE_IMAGE_PIXELS",
                                f"TIFF page {frame_idx} ({w}x{h}) exceeds pixel limit.",
                            )
                        rem = _remaining_timeout()
                        prepared = _prepare_image_for_ocr(frame)
                        page_texts.append(
                            _run_tesseract_cancellable(
                                prepared,
                                timeout_sec=rem,
                                cancel_event=cancel_event,
                                settings=settings,
                            )
                        )
                    page_count = frame_idx
                    extraction_method = "ocr_tiff"
            except (InvalidDocumentError, ProcessingTimeoutError):
                raise
            except Image.DecompressionBombError as exc:
                raise InvalidDocumentError(
                    "EXCESSIVE_IMAGE_PIXELS",
                    "TIFF image exceeds safe decompression pixel limits.",
                ) from exc
            except (pytesseract.TesseractError, RuntimeError) as exc:
                if "timeout" in str(exc).lower():
                    raise ProcessingTimeoutError("OCR timed out while processing TIFF page.") from exc
                raise InvalidDocumentError(
                    "OCR_PROCESSING_FAILED",
                    "Failed to run OCR on uploaded TIFF document.",
                ) from exc
            except Exception as exc:
                raise InvalidDocumentError(
                    "CORRUPT_OR_UNREADABLE_IMAGE",
                    "Uploaded TIFF document is corrupted or unreadable.",
                ) from exc
        else:  # pragma: no cover - guarded by signature validator
            raise InvalidDocumentError("UNSUPPORTED_FILE_TYPE", f"Unsupported format: {fmt}")

    except ProcessingTimeoutError:
        raise
    except (pytesseract.TesseractError, RuntimeError) as exc:
        if "timeout" in str(exc).lower():
            raise ProcessingTimeoutError("OCR timed out during PDF page extraction.") from exc
        raise InvalidDocumentError("OCR_PROCESSING_FAILED", "OCR extraction failed.") from exc

    combined = "\n\n".join(page_texts)
    raw_combined = "\n\n".join(raw_page_texts) if raw_page_texts else combined
    if fmt in ("jpg", "png", "tiff") and "ocr_extraction_used" not in quality_flags:
        quality_flags.append("ocr_extraction_used")
    if len(combined) > settings.max_extracted_text_chars or len(raw_combined) > settings.max_extracted_text_chars:
        raise PayloadTooLargeError(
            "EXTRACTED_TEXT_LIMIT_EXCEEDED",
            f"Extracted document text exceeds maximum {settings.max_extracted_text_chars:,} characters.",
        )

    cleaned = clean_and_mask_text(combined)
    if len(cleaned) > settings.max_extracted_text_chars:
        raise PayloadTooLargeError(
            "EXTRACTED_TEXT_LIMIT_EXCEEDED",
            f"Cleaned document text exceeds maximum {settings.max_extracted_text_chars:,} characters.",
        )

    return ExtractedDocument(
        filename=safe_filename,
        file_format=fmt,
        cleaned_text=cleaned,
        extraction_method=extraction_method,
        page_count=page_count,
        raw_text=raw_combined,
        extraction_quality_flags=tuple(quality_flags),
        raw_page_texts=tuple(raw_page_texts if raw_page_texts else page_texts),
    )


def _unlink_temp_with_retry(temp_path: Path | None) -> None:
    """Safely remove temporary file with bounded GC retry for Windows file handle release."""
    if temp_path is None:
        return
    for attempt in range(3):
        try:
            temp_path.unlink(missing_ok=True)
            return
        except PermissionError:
            gc.collect()
            if attempt == 2:
                return


async def _await_worker_then_cleanup(
    worker_task: asyncio.Task[ExtractedDocument],
    ocr_semaphore: asyncio.Semaphore,
    temp_path: Path | None,
    active_workers: set[asyncio.Task[Any]] | None,
) -> None:
    """Ensure semaphore release and temp cleanup never happen before worker thread actually exits."""
    current = asyncio.current_task()
    try:
        try:
            await asyncio.shield(worker_task)
        except BaseException:
            pass
        _unlink_temp_with_retry(temp_path)
    finally:
        ocr_semaphore.release()
        if active_workers is not None and current is not None:
            active_workers.discard(current)


async def stream_and_extract_upload(
    upload: UploadFile,
    settings: Settings,
    ocr_semaphore: asyncio.Semaphore,
    *,
    remaining_batch_bytes: int | None = None,
    active_workers: set[asyncio.Task[Any]] | None = None,
) -> tuple[ExtractedDocument, int]:
    """Stream upload enforcing size/signature limits, extract text under bounded concurrency, and delete temp file.

    Returns (ExtractedDocument, bytes_read).
    """
    safe_name = sanitize_filename(upload.filename)
    tmp_path: Path | None = None
    bytes_read = 0
    cleanup_handed_off = False

    try:
        first_chunk = await upload.read(_CHUNK_SIZE)
        bytes_read = len(first_chunk)
        if bytes_read > settings.max_file_size_bytes:
            raise PayloadTooLargeError(
                "FILE_SIZE_LIMIT_EXCEEDED",
                f"Uploaded file exceeds maximum {settings.max_file_size_bytes:,} bytes.",
            )
        if remaining_batch_bytes is not None and bytes_read > remaining_batch_bytes:
            raise PayloadTooLargeError(
                "BATCH_SIZE_LIMIT_EXCEEDED",
                f"Total batch upload exceeds maximum {settings.max_batch_size_bytes:,} bytes.",
            )

        detected_fmt = validate_upload_signature(safe_name, first_chunk)

        fd, raw_tmp = tempfile.mkstemp(prefix="docusafe_", suffix=f".{detected_fmt}")
        tmp_path = Path(raw_tmp)
        with os.fdopen(fd, "wb") as tmp_f:
            tmp_f.write(first_chunk)
            while True:
                chunk = await upload.read(_CHUNK_SIZE)
                if not chunk:
                    break
                bytes_read += len(chunk)
                if bytes_read > settings.max_file_size_bytes:
                    raise PayloadTooLargeError(
                        "FILE_SIZE_LIMIT_EXCEEDED",
                        f"Uploaded file exceeds maximum {settings.max_file_size_bytes:,} bytes.",
                    )
                if remaining_batch_bytes is not None and bytes_read > remaining_batch_bytes:
                    raise PayloadTooLargeError(
                        "BATCH_SIZE_LIMIT_EXCEEDED",
                        f"Total batch upload exceeds maximum {settings.max_batch_size_bytes:,} bytes.",
                    )
                tmp_f.write(chunk)

        try:
            await asyncio.wait_for(
                ocr_semaphore.acquire(),
                timeout=settings.ocr_acquire_timeout_seconds,
            )
        except TimeoutError as exc:
            raise CapacityExceededError() from exc

        cancel_event = threading.Event()
        worker_task = asyncio.create_task(
            asyncio.to_thread(
                _extract_from_temp_file_sync,
                tmp_path,
                detected_fmt,
                safe_name,
                settings,
                cancel_event,
            )
        )
        sem_released = False
        try:
            extracted = await asyncio.wait_for(
                asyncio.shield(worker_task),
                timeout=float(settings.max_processing_seconds) + 0.5,
            )
            return extracted, bytes_read
        except TimeoutError as exc:
            cancel_event.set()
            if not worker_task.done():
                try:
                    await asyncio.wait_for(asyncio.shield(worker_task), timeout=0.5)
                except BaseException:
                    pass
            if not worker_task.done():
                cleanup_handed_off = True
                sem_released = True
                reaper = asyncio.create_task(
                    _await_worker_then_cleanup(worker_task, ocr_semaphore, tmp_path, active_workers)
                )
                if active_workers is not None:
                    active_workers.add(reaper)
            raise ProcessingTimeoutError("Document extraction timed out.") from exc
        except asyncio.CancelledError:
            cancel_event.set()
            if not worker_task.done():
                try:
                    await asyncio.wait_for(asyncio.shield(worker_task), timeout=0.5)
                except BaseException:
                    pass
            if not worker_task.done():
                cleanup_handed_off = True
                sem_released = True
                reaper = asyncio.create_task(
                    _await_worker_then_cleanup(worker_task, ocr_semaphore, tmp_path, active_workers)
                )
                if active_workers is not None:
                    active_workers.add(reaper)
            raise
        finally:
            if not sem_released:
                ocr_semaphore.release()
    finally:
        if not cleanup_handed_off:
            _unlink_temp_with_retry(tmp_path)
        await upload.close()
