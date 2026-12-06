"""Upload filename sanitization and magic-byte file signature validation."""

from __future__ import annotations

import re
from pathlib import Path

from backend.utils.exceptions import InvalidDocumentError, UnsupportedMediaFormatError

SUPPORTED_FORMATS: tuple[str, ...] = ("pdf", "png", "jpg", "jpeg", "tiff")

_EXTENSION_TO_CANONICAL: dict[str, str] = {
    ".pdf": "pdf",
    ".png": "png",
    ".jpg": "jpg",
    ".jpeg": "jpg",
    ".tif": "tiff",
    ".tiff": "tiff",
}

_DISALLOWED_ARCHIVE_OR_BIN: tuple[tuple[bytes, str], ...] = (
    (b"PK\x03\x04", "ZIP archive uploads are not supported."),
    (b"PK\x05\x06", "ZIP archive uploads are not supported."),
    (b"MZ", "Executable file uploads are not supported."),
    (b"\x7fELF", "Executable binary uploads are not supported."),
    (b"Rar!\x1a\x07", "Archive uploads are not supported."),
)


def sanitize_filename(raw_name: str | None) -> str:
    """Return a display-safe basename without path traversal sequences or control characters."""
    if not raw_name:
        return "uploaded_document"
    # Normalize slashes across Windows/POSIX and drop directory components
    base = Path(raw_name.replace("\\", "/")).name
    cleaned = re.sub(r"[\x00-\x1f\x7f<>:\"|?*]", "_", base).strip()
    if not cleaned or cleaned in (".", ".."):
        return "uploaded_document"
    return cleaned[:120]


def detect_magic_format(header: bytes) -> str | None:
    """Detect supported document format ('pdf', 'png', 'jpg', 'tiff') from leading magic bytes."""
    if header.startswith(b"%PDF"):
        return "pdf"
    if header.startswith(b"\x89PNG\r\n\x1a\n"):
        return "png"
    if header.startswith(b"\xff\xd8\xff"):
        return "jpg"
    if header.startswith(b"II*\x00") or header.startswith(b"MM\x00*"):
        return "tiff"
    return None


def validate_upload_signature(filename: str, head_bytes: bytes) -> str:
    """Validate non-empty upload magic signature and check for extension-content mismatches."""
    if not head_bytes:
        raise InvalidDocumentError("EMPTY_FILE", "Uploaded file is empty.")

    for sig, msg in _DISALLOWED_ARCHIVE_OR_BIN:
        if head_bytes.startswith(sig):
            raise UnsupportedMediaFormatError("UNSUPPORTED_FILE_TYPE", msg)

    detected = detect_magic_format(head_bytes)
    if detected is None:
        raise UnsupportedMediaFormatError(
            "UNSUPPORTED_FILE_TYPE",
            "Unsupported file format. Supported formats: PDF, PNG, JPG, JPEG, TIFF.",
        )

    ext = Path(filename).suffix.lower()
    if ext:
        expected = _EXTENSION_TO_CANONICAL.get(ext)
        if expected is None:
            raise UnsupportedMediaFormatError(
                "UNSUPPORTED_FILE_EXTENSION",
                f"File extension '{ext}' is not supported. Supported formats: PDF, PNG, JPG, JPEG, TIFF.",
            )
        if expected != detected:
            raise InvalidDocumentError(
                "FILE_EXTENSION_CONTENT_MISMATCH",
                f"File extension '{ext}' does not match detected file signature ({detected.upper()}).",
            )

    return detected
