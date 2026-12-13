"""Stage 6 Phase 6.1 automated navigation, render, boundary, and API-client checks for Streamlit frontend."""

from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

from frontend.config import NAV_PAGES
from frontend.services.api_client import DocuSafeAPIClient


def test_frontend_has_no_backend_ml_or_model_imports() -> None:
    """Verify strict separation: frontend never loads local ML, DistilBERT, or embedding dependencies."""
    frontend_root = Path("frontend")
    forbidden_tokens = (
        "from ml.",
        "import ml.",
        "import torch",
        "from transformers",
        "import transformers",
        "from sentence_transformers",
        "import sentence_transformers",
        "from sklearn",
        "import sklearn",
        "GOOGLE_API_KEY",
        "RAG_DATABASE_URL",
    )
    for py_file in frontend_root.rglob("*.py"):
        text = py_file.read_text(encoding="utf-8")
        for tok in forbidden_tokens:
            assert tok not in text, f"Forbidden backend/secret token {tok!r} found in {py_file}"


def test_api_client_offline_short_circuit_and_contract_map() -> None:
    """Verify DocuSafeAPIClient handles offline FastAPI cleanly without fabricating data."""
    client = DocuSafeAPIClient(base_url="http://127.0.0.1:59998", timeout_seconds=0.4)
    snap = client.fetch_readiness_snapshot()
    assert snap.backend_online is False
    assert snap.overall_status == "Offline"
    assert snap.services["health"].reachable is False
    assert snap.services["classification"].summary == "Unreachable"
    assert "/api/v1/classify" in client.planned_endpoints.values()
    assert "/api/v1/agents/workflows" in client.planned_endpoints.values()


def test_streamlit_app_renders_all_nine_pages_cleanly() -> None:
    """Verify initial Dashboard render and sidebar button navigation across all 9 pages without exceptions."""
    app_path = Path(__file__).resolve().parent.parent / "frontend" / "app.py"
    at = AppTest.from_file(app_path, default_timeout=20)
    at.run()
    assert not at.exception, f"Initial render failed: {at.exception}"
    assert at.session_state["active_page"] == "dashboard"

    for page in NAV_PAGES:
        btn_key = f"nav_btn_{page.key}"
        matching = [b for b in at.sidebar.button if b.key == btn_key]
        assert len(matching) == 1, f"Missing sidebar button {btn_key}"
        matching[0].click()
        at.run()
        assert not at.exception, f"Render failed on page {page.key}: {at.exception}"
        assert at.session_state["active_page"] == page.key


def test_phase652_no_deprecated_use_container_width_and_components_smoke() -> None:
    """Verify no deprecated use_container_width remains and structured UI helpers execute cleanly."""
    frontend_root = Path("frontend")
    for py_file in frontend_root.rglob("*.py"):
        text = py_file.read_text(encoding="utf-8")
        assert "use_container_width" not in text, f"Deprecated use_container_width found in {py_file}"

    from frontend.components import (
        category_icon_style,
        entity_category_tone,
        render_consolidated_notices,
        render_entity_breakdown_pills,
        render_hitl_approval_panel,
        render_key_value_grid,
        render_summary_showcase_card,
        render_validation_results_panel,
    )

    assert category_icon_style("Invoice")[0] == "file-text"
    assert category_icon_style("Receipt")[0] == "receipt"
    assert entity_category_tone("PAN") == "error"
    assert entity_category_tone("EMAIL") == "accent"
    assert callable(render_consolidated_notices)
    assert callable(render_entity_breakdown_pills)
    assert callable(render_hitl_approval_panel)
    assert callable(render_key_value_grid)
    assert callable(render_summary_showcase_card)
    assert callable(render_validation_results_panel)


def test_phase652_refinements_collapsible_sidebar_placeholders_and_settings() -> None:
    """Verify collapsible icon-rail sidebar toggle, Auth placeholders, and Settings buffer removal."""
    app_path = Path(__file__).resolve().parent.parent / "frontend" / "app.py"
    at = AppTest.from_file(app_path, default_timeout=20)
    at.run()
    assert not at.exception
    assert at.session_state["sidebar_collapsed"] is False

    # Collapse sidebar -> compact rail keeps all 9 nav_btn_* widgets
    tog_btn = [b for b in at.sidebar.button if b.key == "sidebar_toggle_btn"][0]
    tog_btn.click()
    at.run()
    assert not at.exception
    assert at.session_state["sidebar_collapsed"] is True
    for page in NAV_PAGES:
        matching = [b for b in at.sidebar.button if b.key == f"nav_btn_{page.key}"]
        assert len(matching) == 1, f"Missing collapsed rail icon button {page.key}"

    # Verify Auth placeholders and removal of redundant reveal checkboxes & dev copy
    placeholders = [ti.placeholder for ti in at.text_input]
    assert "Enter your email address" in placeholders
    assert "Enter your password" in placeholders
    assert "Enter your full name" in placeholders
    assert "Create your password" in placeholders
    assert "Confirm your password" in placeholders
    assert not any(c.key in {"auth_login_reveal", "auth_reg_reveal"} for c in at.checkbox)

    # Expand sidebar back cleanly
    tog_btn2 = [b for b in at.sidebar.button if b.key == "sidebar_toggle_btn"][0]
    tog_btn2.click()
    at.run()
    assert at.session_state["sidebar_collapsed"] is False

    # Settings view must not render Local Session Buffers / settings_clear_btn
    settings_src = Path("frontend/views/settings.py").read_text(encoding="utf-8")
    assert "Local Session Buffers" not in settings_src
    assert "settings_clear_btn" not in settings_src
