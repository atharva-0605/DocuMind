"""Centralized frontend design tokens, navigation definitions, and backend configuration."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlparse

FRONTEND_DIR = Path(__file__).resolve().parent
ASSETS_DIR = FRONTEND_DIR / "assets"
STYLES_DIR = ASSETS_DIR / "styles"
ICONS_DIR = ASSETS_DIR / "icons"
ANIMATIONS_DIR = ASSETS_DIR / "animations"
IMAGES_DIR = ASSETS_DIR / "images"

APP_NAME = "DocuMind"
APP_FULL_TITLE = "DocuMind — Intelligent Document Management & Privacy Protection"
APP_TAGLINE = "Understand. Protect. Analyze. Automate."
APP_SIDEBAR_SUBTITLE = "Intelligent Document Suite"
APP_VERSION = "0.6.1-preview"

COLORS: dict[str, str] = {
    "bg_main": "#F8FAFC",
    "bg_card": "#FFFFFF",
    "primary": "#6366F1",
    "secondary": "#8B5CF6",
    "accent": "#0EA5E9",
    "text_primary": "#0F172A",
    "text_secondary": "#64748B",
    "border": "#E2E8F0",
    "success": "#10B981",
    "warning": "#F59E0B",
    "error": "#EF4444",
}

SUPPORTED_DOCUMENT_CLASSES: tuple[str, ...] = (
    "Invoice",
    "Receipt",
    "Resume",
    "Letter",
    "Form",
)
CLASSIFICATION_OUTCOMES: tuple[str, ...] = (*SUPPORTED_DOCUMENT_CLASSES, "Unknown")
SUPPORTED_UPLOAD_EXTENSIONS: tuple[str, ...] = ("pdf", "png", "jpg", "jpeg", "tiff", "tif")
MAX_FILE_SIZE_BYTES: int = 10 * 1024 * 1024  # 10 MiB per file (matches backend Settings.max_file_size_bytes)
MAX_BATCH_FILES: int = 5
MAX_BATCH_SIZE_BYTES: int = 30 * 1024 * 1024  # 30 MiB batch total (matches backend Settings.max_batch_size_bytes)

PII_CANONICAL_CATEGORIES: tuple[str, ...] = (
    "PERSON",
    "EMAIL",
    "PHONE",
    "ADDRESS",
    "DOB",
    "ID_NUMBER",
    "PASSPORT",
    "BANK_ACCOUNT",
    "CREDIT_CARD",
)
PII_INDIAN_SUBTYPES: tuple[str, ...] = ("AADHAAR", "PAN", "UPI_ID")
MASKING_MODES: tuple[tuple[str, str, str], ...] = (
    ("entity_replacement", "Entity Replacement", "Replaces detected spans with typed placeholders like [PERSON] and [EMAIL]."),
    ("partial_masking", "Partial Masking", "Preserves limited trailing/domain characters; not full anonymization."),
    ("complete_redaction", "Complete Redaction", "Replaces every sensitive character with uniform redaction blocks."),
)

WORKFLOW_INTENTS: tuple[tuple[str, str, str], ...] = (
    ("document_classification", "Document Classification", "Local Stage 1 V2 sorting into 5 classes or Unknown."),
    ("privacy_inspection_and_masking", "Privacy Inspection & Masking", "Stage 2 DistilBERT hybrid detection + masking."),
    ("privacy_inspection", "Privacy Inspection Only", "Scan offsets & entity counts without modifying text."),
    ("privacy_masking", "Privacy Masking", "Mask sensitive entities across selected categories."),
    ("document_analysis_and_validation", "Document Analysis & Validation", "Privacy-gated Stage 3 extraction and Decimal validation."),
    ("document_indexing", "Document Indexing", "Chunk, embed (384-D MiniLM), and index into pgvector."),
    ("document_search", "Semantic Search", "Owner-scoped exact cosine search across indexed chunks."),
    ("grounded_question_answering", "Grounded Question Answering", "Two-step privacy-authorized RAG Q&A with citations."),
    ("combined_document_analysis", "Combined End-to-End Analysis", "Classification, PII scan, and multi-checkpoint extraction/summary."),
)


@dataclass(frozen=True)
class NavPage:
    """Metadata describing a registered DocuMind page."""

    key: str
    title: str
    subtitle: str
    icon: str
    breadcrumb: str
    badge: str | None = None


NAV_PAGES: tuple[NavPage, ...] = (
    NavPage(
        key="dashboard",
        title="Dashboard",
        subtitle="Workspace overview, privacy posture, and live Stage 1–5 service diagnostics.",
        icon="layout-dashboard",
        breadcrumb="Workspace / Overview",
    ),
    NavPage(
        key="classification",
        title="Document Classification",
        subtitle="Sort PDFs and scans into Invoice, Receipt, Resume, Letter, Form, or Unknown.",
        icon="file-check",
        breadcrumb="Workspace / Classification",
    ),
    NavPage(
        key="privacy",
        title="Privacy Protection",
        subtitle="Detect and apply reversible text-level PII masking across canonical and Indian entities.",
        icon="shield-check",
        breadcrumb="Workspace / Privacy Protection",
    ),
    NavPage(
        key="analysis",
        title="Document Analysis",
        subtitle="Resumable structured extraction, deterministic validation, and two-checkpoint privacy review.",
        icon="sparkles",
        breadcrumb="Workspace / Document Analysis",
    ),
    NavPage(
        key="library",
        title="Document Library",
        subtitle="Browse, inspect, filter, search, and delete owner-scoped pgvector documents.",
        icon="folder-search",
        breadcrumb="Workspace / Document Library",
    ),
    NavPage(
        key="chatbot",
        title="AI Chatbot",
        subtitle="Citation-grounded RAG Q&A with explicit outbound payload review before Gemini dispatch.",
        icon="message-square",
        breadcrumb="Workspace / AI Chatbot",
    ),
    NavPage(
        key="agent",
        title="AI Agent",
        subtitle="LangGraph orchestration and bounded Google ADK intent workflow with HITL checkpoints.",
        icon="workflow",
        breadcrumb="Workspace / AI Agent",
    ),
    NavPage(
        key="settings",
        title="Settings",
        subtitle="Profile overview, privacy preferences, live readiness, and session controls.",
        icon="settings",
        breadcrumb="Workspace / Settings",
    ),
    NavPage(
        key="auth",
        title="Sign In & Register",
        subtitle="Sign in to your secure document intelligence workspace or create an account to get started.",
        icon="lock",
        breadcrumb="Account / Authentication",
    ),
)

PAGE_MAP: dict[str, NavPage] = {p.key: p for p in NAV_PAGES}


def resolve_backend_base_url() -> str:
    """Resolve configurable local FastAPI base URL without hardcoded production secrets."""
    raw = os.getenv("DOCUSAFE_BACKEND_URL", "http://127.0.0.1:8000").strip()
    return raw.rstrip("/") or "http://127.0.0.1:8000"


_LOCAL_TRUSTED_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})


def is_trusted_backend_url(url: str | None) -> tuple[bool, str | None]:
    """Restrict backend endpoint overrides to localhost/configured dev origins so tokens never leak externally."""
    cleaned = str(url or "").strip().rstrip("/")
    if not cleaned:
        return False, "Backend URL cannot be empty."
    parsed = urlparse(cleaned)
    if parsed.scheme not in ("http", "https"):
        return False, "Backend URL must start with http:// or https://."
    if parsed.username or parsed.password:
        return False, "Backend URL must not include embedded credentials."
    if parsed.query or parsed.fragment or (parsed.path and parsed.path != "/"):
        return False, "Backend URL must be an origin only (scheme://host:port) without path or query."
    host = (parsed.hostname or "").lower()
    if not host:
        return False, "Backend URL missing host name."
    if host in _LOCAL_TRUSTED_HOSTS:
        return True, None
    if host == "testserver" and "PYTEST_CURRENT_TEST" in os.environ:
        return True, None
    configured_base = urlparse(resolve_backend_base_url())
    configured_netloc = f"{configured_base.scheme}://{configured_base.netloc}".lower()
    extra_trusted = {
        item.strip().rstrip("/").lower()
        for item in os.getenv("DOCUSAFE_TRUSTED_BACKEND_ORIGINS", "").split(",")
        if item.strip()
    }
    candidate_origin = f"{parsed.scheme}://{parsed.netloc}".lower()
    if candidate_origin == configured_netloc or candidate_origin in extra_trusted:
        return True, None
    return (
        False,
        f"Untrusted backend origin '{host}'. Overrides are restricted to localhost (127.0.0.1 / localhost) "
        "or operator-configured DOCUSAFE_TRUSTED_BACKEND_ORIGINS.",
    )


def resolve_api_prefix() -> str:
    """Resolve FastAPI versioned prefix."""
    raw = os.getenv("DOCUSAFE_API_PREFIX", "/api/v1").strip()
    if not raw.startswith("/"):
        raw = "/" + raw
    return raw.rstrip("/")


_TRUTHY_VALUES = frozenset({"1", "true", "yes", "on"})


def is_embedded_backend_enabled() -> bool:
    """Return True when opt-in managed FastAPI background launch is enabled."""
    raw = os.getenv("DOCUSAFE_EMBEDDED_BACKEND", "false").strip().lower()
    return raw in _TRUTHY_VALUES


def resolve_backend_startup_timeout_seconds() -> float:
    """Return bounded timeout in seconds for embedded FastAPI startup readiness."""
    raw = os.getenv("DOCUSAFE_BACKEND_STARTUP_TIMEOUT_SECONDS", "").strip()
    if not raw:
        return 90.0
    try:
        parsed = float(raw)
    except ValueError:
        return 90.0
    return max(5.0, min(180.0, parsed))
