"""Phase 1 Core UI/UX Refinement focused verification tests."""

from __future__ import annotations

import json
import os
from io import BytesIO
from typing import Any

import pymupdf
import pytest
from PIL import Image, ImageDraw
from streamlit.testing.v1 import AppTest

from frontend.services.api_client import BackendReadinessSnapshot, EndpointDiagnostic
from frontend.utils.formatting import format_ist_timestamp, format_timestamp


def _make_snapshot() -> BackendReadinessSnapshot:
    return BackendReadinessSnapshot(
        base_url="http://127.0.0.1:8000",
        checked_at_utc="2026-12-15 05:50:35 UTC",
        backend_online=True,
        overall_status="Connected",
        error_message=None,
        services={
            "health": EndpointDiagnostic("health", "/api/v1/health", True, 200, "Running", {"running": True}),
            "classification": EndpointDiagnostic(
                "classification",
                "/api/v1/ready",
                True,
                200,
                "Ready (v2)",
                {"ready": True, "active_model_version": "v2"},
            ),
            "pii": EndpointDiagnostic(
                "pii",
                "/api/v1/pii/ready",
                True,
                200,
                "Ready (hybrid_document_aware)",
                {"ready": True, "detection_mode": "hybrid_document_aware"},
            ),
            "genai": EndpointDiagnostic(
                "genai",
                "/api/v1/genai/ready",
                True,
                200,
                "Enabled",
                {"genai_enabled": True, "api_key_configured": True, "configured_model": "gemini-3.5-flash-lite"},
            ),
            "rag": EndpointDiagnostic(
                "rag",
                "/api/v1/rag/ready",
                True,
                200,
                "Ready",
                {"status": "ready", "embedding_model": "sentence-transformers/all-MiniLM-L6-v2"},
            ),
            "agents": EndpointDiagnostic(
                "agents",
                "/api/v1/agents/ready",
                True,
                200,
                "Ready (LangGraph + ADK)",
                {"status": "ready", "agent_enabled": True, "adk_enabled": True, "genai_enabled": True, "api_key_configured": True},
            ),
        },
        model_info={"active_model_version": "v2"},
    )


def test_ist_formatting_helper_preserves_backend_utc_helper() -> None:
    """Verify IST conversion for ISO-8601 and snapshot timestamps without altering backend UTC helper."""
    assert format_ist_timestamp("2026-12-15T05:50:35Z", include_seconds=True) == "15 Dec 2026, 11:20:35 AM IST"
    assert format_ist_timestamp("2026-12-15 05:50:35 UTC") == "15 Dec 2026, 11:20 AM IST"
    assert format_timestamp("2026-12-15T05:50:35Z") == "2026-12-15 05:50 UTC"


def _dashboard_runner() -> None:
    import streamlit as st
    from frontend.services.api_client import BackendReadinessSnapshot
    from frontend.utils.state import init_session_state
    from frontend.views.dashboard import render_dashboard_view

    init_session_state()
    st.session_state["auth_token"] = "mock-tok"
    st.session_state["auth_user"] = {"user_id": "u1", "full_name": "Riya Sharma", "email": "riya@example.edu"}
    st.session_state["dashboard_summary"] = {
        "total_documents": 4,
        "total_chunks": 18,
        "total_history_events": 3,
        "total_pii_entities_masked": 9,
        "categories": [{"category": "Invoice", "document_count": 3}, {"category": "Letter", "document_count": 1}],
        "recent_history": [
            {
                "document_name": "sample_invoice.pdf",
                "operation_type": "pii_masking",
                "document_category": "Invoice",
                "processing_status": "masked_entity_replacement",
                "created_at": "2026-12-15T05:50:35Z",
            }
        ],
        "recent_documents": [],
    }
    snap = BackendReadinessSnapshot(
        base_url="http://127.0.0.1:8000",
        checked_at_utc="2026-12-15 05:50:35 UTC",
        backend_online=True,
        overall_status="Connected",
        error_message=None,
        services={},
    )
    render_dashboard_view(snap)


def test_dashboard_ist_metrics_and_removed_readiness() -> None:
    """Verify Dashboard displays IST timestamps, 3 metric cards, expanded activity, and no service panel."""
    at = AppTest.from_function(_dashboard_runner, default_timeout=20)
    at.run()
    assert not at.exception
    md = "\n".join(str(m.value) for m in at.markdown)
    assert "Last Check: 15 Dec 2026, 11:20:35 AM IST" in md
    assert "15 Dec 2026, 11:20 AM IST" in md
    assert "Documents Indexed" in md
    assert "Sensitive Items Masked" in md
    assert "Document Categories" in md
    assert "Backend Connectivity" not in md
    assert "AI Service Readiness" not in md


def _classification_runner() -> None:
    import streamlit as st
    from frontend.services.api_client import BackendReadinessSnapshot, EndpointDiagnostic
    from frontend.utils.state import init_session_state
    from frontend.views.classification import render_classification_view

    init_session_state()
    st.session_state["auth_token"] = "mock-tok"
    st.session_state["cls_single_result"] = {
        "predicted_label": "Letter",
        "accepted": True,
        "manual_review_recommended": True,
        "review_status": "Review Recommended",
        "candidate_known_class": "Letter",
        "confidence": 0.78,
        "probability_margin": 0.14,
        "page_count": 1,
        "extraction_method": "native_pdf",
        "rejection_reasons": ["borderline_confidence"],
        "structural_conflict_detected": True,
        "structural_advisory_note": "Mixed layout cues detected; confirm category manually.",
        "ocr_quality_report": {"potentially_unreliable_ocr": False},
        "confidence_disclaimer": "Estimated score only.",
    }
    snap = BackendReadinessSnapshot(
        base_url="http://127.0.0.1:8000",
        checked_at_utc="2026-12-15 05:50:35 UTC",
        backend_online=True,
        overall_status="Connected",
        error_message=None,
        services={
            "classification": EndpointDiagnostic(
                "classification", "/api/v1/ready", True, 200, "Ready (v2)", {"ready": True, "active_model_version": "v2"}
            )
        },
        model_info={"active_model_version": "v2"},
    )
    render_classification_view(snap)


def test_classification_removes_technical_dropdown_and_keeps_letter_and_override() -> None:
    """Verify Classification hides technical details & metadata footer while preserving Letter & overrides."""
    at = AppTest.from_function(_classification_runner, default_timeout=20)
    at.run()
    assert not at.exception
    md = "\n".join(str(m.value) for m in at.markdown)
    captions = "\n".join(str(c.value) for c in at.caption)
    assert "Letter" in md
    assert "Technical Quality & Classification Details" not in md
    assert "Active Stage 1 classifier metadata" not in captions
    assert "Confidence scores are relative model indicators" in captions
    assert not any("Technical Quality" in getattr(e, "label", "") for e in at.expander)
    ovr_sb = [s for s in at.selectbox if s.key == "cls_manual_override_select"][0]
    assert "Letter" in ovr_sb.options


def _text_privacy_runner() -> None:
    import streamlit as st
    from frontend.services.api_client import BackendReadinessSnapshot, EndpointDiagnostic
    from frontend.utils.state import init_session_state
    from frontend.views.privacy import render_privacy_view

    init_session_state()
    st.session_state["auth_token"] = "mock-tok"
    st.session_state["privacy_mode_selector"] = "Text Privacy Protection"
    st.session_state["pii_last_input_text"] = "Contact Aarav Verma at aarav@example.edu"
    st.session_state["pii_process_result"] = {
        "request_id": "req_p1_001",
        "filename": "notice_letter.pdf",
        "classification": {"predicted_label": "Letter"},
        "pii_masking": {
            "total_detected_entities": 2,
            "total_masked_entities": 2,
            "mode": "entity_replacement",
            "review_required": True,
            "review_reasons": [
                "uncertain_or_low_confidence_detections",
                "ambiguous_person_near_fee_context_retained",
            ],
            "entity_counts_by_category": {"PERSON": 1, "EMAIL": 1},
            "supplemental_indian_pii_counts": {},
            "entities_metadata": [
                {"label": "PERSON", "masked_start": 8, "masked_end": 16, "review_required": True},
                {"label": "EMAIL", "masked_start": 20, "masked_end": 27, "review_required": False},
            ],
            "masked_text": "Contact [PERSON] at [EMAIL]",
        },
        "ocr_quality_report": {"mean_ocr_confidence": 85.0},
    }
    snap = BackendReadinessSnapshot(
        base_url="http://127.0.0.1:8000",
        checked_at_utc="2026-12-15 05:50:35 UTC",
        backend_online=True,
        overall_status="Connected",
        error_message=None,
        services={"pii": EndpointDiagnostic("pii", "/api/v1/pii/ready", True, 200, "Ready", {"ready": True})},
    )
    render_privacy_view(snap)


def test_text_privacy_simplified_controls_metrics_and_review_messages() -> None:
    """Verify Text Masking removes Detection Profile & metadata tab and translates reason codes."""
    at = AppTest.from_function(_text_privacy_runner, default_timeout=20)
    at.run()
    assert not at.exception
    assert not any(s.key == "privacy_profile_select" for s in at.selectbox)
    exp_labels = [e.label for e in at.expander]
    assert "Entity Categories" in exp_labels
    assert "Entity Categories & Detector Profile" not in exp_labels
    assert "Technical OCR & Classification Details" not in exp_labels

    tab_labels = [t.label for t in at.tabs]
    assert tab_labels == [
        "Raw Text Input",
        "Upload Document",
        "Masked Output & Export",
        "Highlighted Spans",
        "Category Breakdown",
    ]
    assert "Warnings & Span Metadata" not in tab_labels

    md = "\n".join(str(m.value) for m in at.markdown)
    assert "notice_letter.pdf" in md
    assert "Sensitive Info Detected:" in md
    assert "Sensitive Info Masked:" in md
    assert "Entity Replacement" in md
    assert "Some detected items had low confidence and should be checked manually." in md
    assert "uncertain_or_low_confidence_detections" not in md
    assert "Profile:" not in md
    assert "Latency:" not in md


def _settings_runner() -> None:
    import streamlit as st
    from frontend.services.api_client import BackendReadinessSnapshot, EndpointDiagnostic
    from frontend.utils.state import apply_auth_session, init_session_state
    from frontend.views.settings import render_settings_view

    init_session_state()
    apply_auth_session(
        {
            "access_token": "tok_settings",
            "session_id": "sess_1",
            "expires_at": "2026-12-15T12:00:00Z",
            "user": {
                "user_id": "usr_1",
                "full_name": "Existing Account User",
                "email": "existing@example.edu",
                "preferences": {
                    "default_masking_mode": "partial_masking",
                    "detection_profile": "hybrid_default",
                    "include_indian_pii": True,
                },
            },
        }
    )
    render_settings_view(
        BackendReadinessSnapshot(
            base_url="http://127.0.0.1:8000",
            checked_at_utc="2026-12-15 05:50:35 UTC",
            backend_online=True,
            overall_status="Connected",
            error_message=None,
            services={
                "classification": EndpointDiagnostic("classification", "/api/v1/ready", True, 200, "Ready (v2)", {}),
                "pii": EndpointDiagnostic("pii", "/api/v1/pii/ready", True, 200, "Ready", {}),
                "genai": EndpointDiagnostic("genai", "/api/v1/genai/ready", True, 200, "Enabled", {}),
                "rag": EndpointDiagnostic("rag", "/api/v1/rag/ready", True, 200, "Ready", {}),
                "agents": EndpointDiagnostic("agents", "/api/v1/agents/ready", True, 200, "Ready (LangGraph + ADK)", {}),
            },
            model_info={"active_model_version": "v2"},
        )
    )


def test_settings_normalizes_profile_uses_readable_masking_labels_and_renames_heading() -> None:
    """Verify Settings drops hybrid profile selector, upgrades legacy accounts, and uses readable labels."""
    at = AppTest.from_function(_settings_runner, default_timeout=20)
    at.run()
    assert not at.exception
    assert at.session_state["privacy_preferences"]["detection_profile"] == "hybrid_document_aware"

    sb_labels = [s.label for s in at.selectbox]
    assert "Preferred Masking Mode" in sb_labels
    assert "Preferred Hybrid PII Profile" not in sb_labels
    mode_sb = [s for s in at.selectbox if s.label == "Preferred Masking Mode"][0]
    assert mode_sb.format_func("entity_replacement") == "Entity Replacement"
    assert mode_sb.format_func("partial_masking") == "Partial Masking"
    assert mode_sb.format_func("complete_redaction") == "Complete Redaction"

    md = "\n".join(str(m.value) for m in at.markdown)
    assert "Service Availability" in md
    assert "AI Service Availability" not in md


def test_redaction_image_always_exports_verified_pdf_and_hides_hashes(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify Permanent Redaction hides hashes/coords/format dropdown and outputs verified PDF for PNG."""
    from fastapi.testclient import TestClient

    from backend.config import Settings
    from backend.main import create_app
    from frontend.services.api_client import DocuSafeAPIClient
    from ml.rag.database import get_db_connection

    app = create_app(Settings())
    test_email = f"p1_img_{os.urandom(4).hex()}@example.edu"
    with TestClient(app) as tc:
        class _TCShim:
            def __init__(self, *_a: Any, **_k: Any) -> None:
                pass

            def __enter__(self) -> TestClient:
                return tc

            def __exit__(self, *_a: Any) -> None:
                return None

        monkeypatch.setattr("frontend.services.api_client.httpx.Client", _TCShim)

        r_reg = tc.post(
            "/api/v1/auth/register",
            json={
                "full_name": "Phase1 Image Redactor",
                "email": test_email,
                "password": "StrongPassword!1234",
            },
        )
        assert r_reg.status_code in (200, 201)
        user_id = r_reg.json()["user"]["user_id"]
        token = r_reg.json()["access_token"]
        try:
            img = Image.new("RGB", (900, 420), (255, 255, 255))
            draw = ImageDraw.Draw(img)
            draw.text((60, 70), "Applicant: Aarav Verma\nEmail: aarav.verma@example.org", fill=(10, 10, 10))
            img_buf = BytesIO()
            img.save(img_buf, format="PNG")

            api = DocuSafeAPIClient(base_url="http://testserver", timeout_seconds=5.0)
            prep = api.prepare_redaction(
                auth_token=token,
                filename="scan_note.png",
                content=img_buf.getvalue(),
                mime_type="image/png",
            )
            assert prep.ok, prep.error_message
            sess = prep.data

            def _img_redaction_runner() -> None:
                import json
                import os
                import streamlit as st
                from frontend.services.api_client import BackendReadinessSnapshot, EndpointDiagnostic
                from frontend.utils.state import init_session_state
                from frontend.views.privacy import render_privacy_view

                ctx = json.loads(os.environ["_PHASE1_IMG_RED_CTX"])
                init_session_state()
                if not st.session_state.get("_seeded_img_red"):
                    st.session_state["_seeded_img_red"] = True
                    st.session_state["auth_token"] = ctx["token"]
                    st.session_state["privacy_mode_selector"] = "Document Redaction (PDF & Image)"
                    st.session_state["redaction_session"] = ctx["session"]
                    st.session_state["redaction_pending_draw"] = {
                        "redaction_id": ctx["session"]["redaction_id"],
                        "page": 1,
                        "box_seq": 1.0,
                        "x0": 0.05,
                        "y0": 0.12,
                        "x1": 0.55,
                        "y1": 0.35,
                    }

                render_privacy_view(
                    BackendReadinessSnapshot(
                        base_url="http://testserver",
                        checked_at_utc="2026-12-15 05:50:35 UTC",
                        backend_online=True,
                        overall_status="Connected",
                        error_message=None,
                        services={"pii": EndpointDiagnostic("pii", "/api/v1/pii/ready", True, 200, "Ready", {"ready": True})},
                    )
                )

            monkeypatch.setenv("_PHASE1_IMG_RED_CTX", json.dumps({"token": token, "session": sess}))
            at = AppTest.from_function(_img_redaction_runner, default_timeout=20)
            at.run()
            assert not at.exception
            at.button(key="redaction_add_drawn_btn").click().run()
            assert not at.exception

            md_all = "\n".join(str(m.value) for m in at.markdown)
            captions_all = "\n".join(str(c.value) for c in at.caption)
            exp_labels = [e.label for e in at.expander]
            chk_labels = [c.label for c in at.checkbox if c.key.startswith("red_chk_")]
            assert "Category Filters" in exp_labels
            assert "Advanced Coordinate Entry" not in exp_labels
            assert "Plan Binding" not in md_all and "Plan Binding" not in captions_all
            assert "Selected regions to permanently redact as PDF:" in captions_all
            assert all("->" not in lbl and "conf=" not in lbl for lbl in chk_labels)

            at.checkbox(key="redaction_confirm_check").check().run()
            at.button(key="redaction_generate_btn").click().run()
            assert not at.exception

            gen = at.session_state["redaction_generate_result"]
            dl_bytes = at.session_state["redaction_download_bytes"]
            dl_meta = at.session_state["redaction_download_meta"]
            assert gen is not None and gen["export_format"] == "pdf"
            assert dl_meta["filename"].endswith(".pdf")
            assert bytes(dl_bytes).startswith(b"%PDF")

            pdf_out = pymupdf.open(stream=dl_bytes, filetype="pdf")
            assert len(pdf_out) == 1
            pdf_out.close()

            at.button(key="redaction_clear_btn").click().run()
            assert at.session_state["redaction_session"] is None
        finally:
            with get_db_connection(register_pgvector=False) as conn:
                with conn.cursor() as cur:
                    cur.execute("DELETE FROM auth_sessions WHERE user_id = %s;", (user_id,))
                    cur.execute("DELETE FROM document_history WHERE user_id = %s;", (user_id,))
                    cur.execute("DELETE FROM users WHERE user_id = %s;", (user_id,))
