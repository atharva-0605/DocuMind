"""Typed HTTP API exceptions for standardized safe error responses."""

from __future__ import annotations


class APIError(Exception):
    """Base application exception carrying HTTP status code and machine-readable error_code."""

    def __init__(self, status_code: int, error_code: str, message: str) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.error_code = error_code
        self.message = message


class InvalidDocumentError(APIError):
    """HTTP 400 error for empty, malformed, encrypted, or limit-exceeding document content."""

    def __init__(self, error_code: str, message: str) -> None:
        super().__init__(400, error_code, message)


class PayloadTooLargeError(APIError):
    """HTTP 413 error when file, batch, or extracted text size limits are exceeded."""

    def __init__(self, error_code: str, message: str) -> None:
        super().__init__(413, error_code, message)


class UnsupportedMediaFormatError(APIError):
    """HTTP 415 error when file magic bytes indicate an unsupported format."""

    def __init__(self, error_code: str, message: str) -> None:
        super().__init__(415, error_code, message)


class CapacityExceededError(APIError):
    """HTTP 429 error when bounded OCR concurrency slots are saturated."""

    def __init__(self, message: str = "OCR processing capacity is currently busy. Please retry shortly.") -> None:
        super().__init__(429, "PROCESSING_CAPACITY_EXCEEDED", message)


class ServiceUnavailableError(APIError):
    """HTTP 503 error when the verified model or OCR dependency is unavailable."""

    def __init__(self, error_code: str, message: str) -> None:
        super().__init__(503, error_code, message)


class ProcessingTimeoutError(APIError):
    """HTTP 504 error when document extraction or OCR exceeds configured timeout."""

    def __init__(self, message: str = "Document processing timed out.") -> None:
        super().__init__(504, "PROCESSING_TIMEOUT", message)
