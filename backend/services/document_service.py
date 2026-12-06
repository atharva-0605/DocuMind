"""Streaming upload validation, safe temporary file lifecycle, and sequential OCR extraction."""

from __future__ import annotations

import asyncio
import gc
import os
import tempfile
import time
import warnings
from dataclasses import dataclass
from pathlib import Path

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


@dataclass(frozen=True)
class ExtractedDocument:
    """Cleaned text and metadata returned from a validated document upload."""

    filename: str
    file_format: str
    cleaned_text: str
    extraction_method: str
    page_count: int


def _extract_from_temp_file_sync(
    temp_path: Path,
    fmt: str,
    safe_filename: str,
    settings: Settings,
) -> ExtractedDocument:
    """Extract and clean text synchronously using ml.preprocess normalization & OCR primitives."""
    start_ts = time.monotonic()
    Image.MAX_IMAGE_PIXELS = settings.max_image_pixels

    def _remaining_timeout() -> int:
        elapsed = time.monotonic() - start_ts
        rem = settings.max_processing_seconds - elapsed
        if rem <= 0.0:
            raise ProcessingTimeoutError("Document processing exceeded configured time limit.")
        return max(1, int(rem))

    page_texts: list[str] = []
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
                        page_texts.append(native)
                        native_pages += 1
                    else:
                        pix = page.get_pixmap(dpi=PDF_DPI, colorspace=pymupdf.csGRAY)
                        img = Image.frombytes("L", [pix.width, pix.height], pix.samples)
                        ocr_text = _run_tesseract(img, timeout_sec=rem)
                        page_texts.append(ocr_text)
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
                        page_texts.append(_run_tesseract(prepared, timeout_sec=rem))
                        page_count = 1
                        extraction_method = "ocr_image"
            except InvalidDocumentError:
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
                        page_texts.append(_run_tesseract(prepared, timeout_sec=rem))
                    page_count = frame_idx
                    extraction_method = "ocr_tiff"
            except InvalidDocumentError:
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

    except (pytesseract.TesseractError, RuntimeError) as exc:
        if "timeout" in str(exc).lower():
            raise ProcessingTimeoutError("OCR timed out during PDF page extraction.") from exc
        raise InvalidDocumentError("OCR_PROCESSING_FAILED", "OCR extraction failed.") from exc

    combined = "\n\n".join(page_texts)
    if len(combined) > settings.max_extracted_text_chars:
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
    )


async def stream_and_extract_upload(
    upload: UploadFile,
    settings: Settings,
    ocr_semaphore: asyncio.Semaphore,
    *,
    remaining_batch_bytes: int | None = None,
) -> tuple[ExtractedDocument, int]:
    """Stream upload enforcing size/signature limits, extract text under bounded concurrency, and delete temp file.

    Returns (ExtractedDocument, bytes_read).
    """
    safe_name = sanitize_filename(upload.filename)
    tmp_path: Path | None = None
    bytes_read = 0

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

        try:
            extracted = await asyncio.wait_for(
                asyncio.to_thread(
                    _extract_from_temp_file_sync,
                    tmp_path,
                    detected_fmt,
                    safe_name,
                    settings,
                ),
                timeout=float(settings.max_processing_seconds) + 2.0,
            )
            return extracted, bytes_read
        except TimeoutError as exc:
            raise ProcessingTimeoutError("Document extraction timed out.") from exc
        finally:
            ocr_semaphore.release()
    finally:
        if tmp_path is not None:
            for attempt in range(3):
                try:
                    tmp_path.unlink(missing_ok=True)
                    break
                except PermissionError:
                    gc.collect()
                    if attempt == 2:
                        break
        await upload.close()
