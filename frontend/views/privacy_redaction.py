"""Document Redaction (PDF & Image) workflow tab inside the DocuMind Privacy Protection workspace."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import streamlit as st

from frontend.components import (
    render_empty_state,
    render_error_box,
    render_quality_and_structural_advisories,
    render_redaction_drawing_canvas,
    render_stat_cards,
    render_upload_area,
    status_badge_html,
)
from frontend.config import PII_CANONICAL_CATEGORIES, PII_INDIAN_SUBTYPES
from frontend.services.api_client import BackendReadinessSnapshot
from frontend.utils.actions import (
    api_client,
    guess_upload_mime,
    handle_api_error,
    require_token,
    validate_upload_limits,
)
from frontend.utils.formatting import clean_html, escape_html
from frontend.utils.state import invalidate_dashboard_cache

_MANUAL_CATEGORY_OPTIONS = (
    "MANUAL_REDACTED",
    "PERSON",
    "EMAIL",
    "PHONE",
    "ADDRESS",
    "DOB",
    "ID_NUMBER",
    "PASSPORT",
    "BANK_ACCOUNT",
    "CREDIT_CARD",
    "AADHAAR",
    "PAN",
    "UPI_ID",
)

# Mirrors ml/pii/redaction.py tolerance constants without importing ml.* into frontend
_DUPLICATE_COORD_TOLERANCE = 0.004
_DUPLICATE_MIN_IOU = 0.92


def _rect_iou(rect_a: Sequence[float], rect_b: Sequence[float]) -> float:
    ax0, ay0, ax1, ay1 = (float(rect_a[0]), float(rect_a[1]), float(rect_a[2]), float(rect_a[3]))
    bx0, by0, bx1, by1 = (float(rect_b[0]), float(rect_b[1]), float(rect_b[2]), float(rect_b[3]))
    ix0 = max(ax0, bx0)
    iy0 = max(ay0, by0)
    ix1 = min(ax1, bx1)
    iy1 = min(ay1, by1)
    if ix1 <= ix0 or iy1 <= iy0:
        return 0.0
    inter = (ix1 - ix0) * (iy1 - iy0)
    area_a = max(0.0, ax1 - ax0) * max(0.0, ay1 - ay0)
    area_b = max(0.0, bx1 - bx0) * max(0.0, by1 - by0)
    union = area_a + area_b - inter
    return (inter / union) if union > 0.0 else 0.0


def _is_duplicate_region_local(candidate: Sequence[float], page_regions: Sequence[dict[str, Any]]) -> bool:
    """Detect identical or effectively identical boxes on the same page while permitting intentional overlap."""
    cx0, cy0, cx1, cy1 = (float(candidate[0]), float(candidate[1]), float(candidate[2]), float(candidate[3]))
    for reg in page_regions:
        candidates_on_reg: list[Sequence[float]] = []
        if isinstance(reg.get("bbox_norm"), Sequence) and len(reg["bbox_norm"]) == 4:
            candidates_on_reg.append(reg["bbox_norm"])
        for sub_r in reg.get("rects_norm") or []:
            if isinstance(sub_r, Sequence) and len(sub_r) == 4:
                candidates_on_reg.append(sub_r)
        for ex in candidates_on_reg:
            ex0, ey0, ex1, ey1 = (float(ex[0]), float(ex[1]), float(ex[2]), float(ex[3]))
            max_delta = max(abs(cx0 - ex0), abs(cy0 - ey0), abs(cx1 - ex1), abs(cy1 - ey1))
            if max_delta <= _DUPLICATE_COORD_TOLERANCE:
                return True
            if _rect_iou((cx0, cy0, cx1, cy1), (ex0, ey0, ex1, ey1)) >= _DUPLICATE_MIN_IOU and max_delta <= 0.012:
                return True
    return False


def clear_redaction_working_state(*, call_backend_delete: bool = True) -> None:
    """Purge server redaction buffers (if active) and wipe all frontend redaction working state."""
    sess = st.session_state.get("redaction_session")
    if call_backend_delete and isinstance(sess, dict) and sess.get("redaction_id"):
        tok = st.session_state.get("auth_token")
        if isinstance(tok, str) and tok.strip():
            try:
                api_client().delete_redaction_session(
                    auth_token=tok,
                    redaction_id=str(sess["redaction_id"]),
                )
            except Exception:
                pass
    st.session_state["redaction_session"] = None
    st.session_state["redaction_page"] = 1
    st.session_state["redaction_draw_mode"] = True
    st.session_state["redaction_pending_draw"] = None
    st.session_state["_redaction_last_box_seq"] = None
    st.session_state["redaction_feedback"] = None
    st.session_state["redaction_generate_result"] = None
    st.session_state["redaction_download_bytes"] = None
    st.session_state["redaction_download_meta"] = None
    st.session_state["redaction_confirm_check"] = False
    st.session_state["redaction_upload_nonce"] = int(st.session_state.get("redaction_upload_nonce", 0)) + 1


def _sync_redaction_session(updated: dict[str, Any]) -> None:
    """Update active redaction session state and invalidate cached export payloads when plan changes."""
    prev = st.session_state.get("redaction_session") or {}
    if prev.get("plan_sha256") != updated.get("plan_sha256") or not updated.get("download_ready"):
        st.session_state["redaction_generate_result"] = None
        st.session_state["redaction_download_bytes"] = None
        st.session_state["redaction_download_meta"] = None
        st.session_state["redaction_confirm_check"] = False
    st.session_state["redaction_session"] = updated
    max_p = max(1, int(updated.get("page_count") or 1))
    cur_p = int(st.session_state.get("redaction_page") or 1)
    st.session_state["redaction_page"] = max(1, min(max_p, cur_p))


def _submit_manual_box(
    *,
    sess: dict[str, Any],
    page: int,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    category: str,
    note: str | None,
    clear_pending_draw: bool,
) -> None:
    """Validate bounds & duplicate check cleanly before committing a manual box via FastAPI."""
    nx0, nx1 = min(float(x0), float(x1)), max(float(x0), float(x1))
    ny0, ny1 = min(float(y0), float(y1)), max(float(y0), float(y1))
    if nx0 < 0.0 or ny0 < 0.0 or nx1 > 1.0 or ny1 > 1.0 or (nx1 - nx0) < 0.004 or (ny1 - ny0) < 0.004:
        st.session_state["redaction_feedback"] = (
            "warning",
            "Invalid Selection Box",
            "Select a valid non-zero rectangle inside page boundaries (width and height >= 0.004).",
        )
        st.rerun()
        return

    page_regs = [r for r in (sess.get("regions") or []) if int(r.get("page", 1)) == int(page)]
    if _is_duplicate_region_local([nx0, ny0, nx1, ny1], page_regs):
        if clear_pending_draw:
            st.session_state["redaction_pending_draw"] = None
        st.session_state["redaction_feedback"] = (
            "warning",
            "Duplicate Redaction Region",
            "This redaction region already exists.",
        )
        st.rerun()
        return

    r_add = api_client().update_redaction_regions(
        auth_token=require_token(),
        redaction_id=str(sess["redaction_id"]),
        add_manual_boxes=[
            {
                "page": int(page),
                "x0_norm": round(nx0, 5),
                "y0_norm": round(ny0, 5),
                "x1_norm": round(nx1, 5),
                "y1_norm": round(ny1, 5),
                "entity_category": category,
                "note": (note or "").strip() or None,
            }
        ],
    )
    if r_add.ok:
        if clear_pending_draw:
            st.session_state["redaction_pending_draw"] = None
        _sync_redaction_session(r_add.data)
        st.session_state["redaction_page"] = int(page)
        st.session_state["redaction_feedback"] = (
            "success",
            "Manual Redaction Region Added",
            f"Added [{category}] on Page {int(page)} ({nx0:.2f}, {ny0:.2f} -> {nx1:.2f}, {ny1:.2f}).",
        )
        st.rerun()
    elif r_add.error_code == "DUPLICATE_REDACTION_REGION":
        if clear_pending_draw:
            st.session_state["redaction_pending_draw"] = None
        st.session_state["redaction_feedback"] = (
            "warning",
            "Duplicate Redaction Region",
            "This redaction region already exists.",
        )
        st.rerun()
    else:
        handle_api_error(r_add, title="Invalid Manual Box")


def render_document_redaction_workspace(snapshot: BackendReadinessSnapshot, pii_ready: bool) -> None:
    """Render local upload, PII localization, mouse-drawing & region editing, preview, verify & download."""
    render_error_box(
        title="Local Permanent Redaction & Human Verification Guarantee",
        message=(
            "All PDF/image extraction, localization, black-box scrubbing, and integrity verification run strictly "
            "locally with zero external AI calls. Automatic detection may miss sensitive items—review every page "
            "and inspect previews before generating and sharing your protected document."
        ),
        tone="info",
        icon="shield-check",
    )

    feedback = st.session_state.pop("redaction_feedback", None)
    if isinstance(feedback, (tuple, list)) and len(feedback) == 3:
        fb_tone, fb_title, fb_msg = feedback
        render_error_box(title=str(fb_title), message=str(fb_msg), tone=str(fb_tone))

    sess = st.session_state.get("redaction_session")
    gen_res = st.session_state.get("redaction_generate_result")

    if isinstance(sess, dict):
        summary = sess.get("summary") or {}
        ver = (gen_res or {}).get("verification_report") or sess.get("verification_report") or {}
        ver_status_txt = "Verified" if ver.get("verified") else ("Failed" if ver else "Pending")
        render_stat_cards(
            [
                {"label": "Detected PII", "value": int(summary.get("total_detected_entities", 0)), "icon": "scan-search", "tone": "primary"},
                {"label": "Selected Regions", "value": int(summary.get("selected_regions_count", 0)), "icon": "check-square", "tone": "accent"},
                {"label": "Manual Boxes", "value": int(summary.get("manual_regions_count", 0)), "icon": "square-pen", "tone": "secondary"},
                {"label": "Unresolved", "value": int(summary.get("unresolved_detections_count", 0)), "icon": "alert-triangle", "tone": "warning"},
                {"label": "Pages", "value": int(summary.get("pages_processed", 1)), "icon": "files", "tone": "neutral"},
                {"label": "Verification", "value": ver_status_txt, "icon": "shield-check", "tone": "success" if ver.get("verified") else "warning"},
            ]
        )
        st.markdown("<div style='height:0.65rem;'></div>", unsafe_allow_html=True)

    col_ctrl, col_prev = st.columns([0.92, 1.32], gap="large")

    with col_ctrl:
        st.markdown("#### 1. Upload & Local PII Detection")
        red_nonce = int(st.session_state.get("redaction_upload_nonce", 0))
        up_file = render_upload_area(
            key=f"redaction_upload_file_{red_nonce}",
            label="Upload PDF, PNG, JPG, JPEG, or TIFF for permanent redaction",
        )
        with st.expander("Detector Profile & Category Filters", expanded=False):
            prefs = st.session_state.get("privacy_preferences") or {}
            prof_opts = ["hybrid_document_aware", "hybrid_default", "neural_fallback"]
            def_prof = str(prefs.get("detection_profile", "hybrid_document_aware"))
            prof_idx = prof_opts.index(def_prof) if def_prof in prof_opts else 0
            det_prof = st.selectbox("Detection Profile", options=prof_opts, index=prof_idx, key="redaction_profile_select")
            cat_filter = st.multiselect(
                "Categories & Indian Subtypes (empty = all)",
                options=[*PII_CANONICAL_CATEGORIES, *PII_INDIAN_SUBTYPES],
                key="redaction_cat_filter",
            )
            inc_indian = st.checkbox(
                "Enable Indian PII Rules (AADHAAR, PAN, UPI_ID)",
                value=bool(prefs.get("include_indian_pii", True)),
                key="redaction_indian_toggle",
            )

        b_prep, b_clr = st.columns([1.4, 1.0])
        with b_prep:
            if st.button(
                "Prepare & Localize PII",
                key="redaction_prepare_btn",
                type="primary",
                width="stretch",
                disabled=(up_file is None or not pii_ready),
            ):
                up_err = validate_upload_limits([up_file])
                if up_err:
                    render_error_box(title="Upload Validation Failed", message=up_err, tone="error")
                else:
                    eff_prof = "hybrid_document_aware" if det_prof == "neural_fallback" else det_prof
                    with st.spinner("Extracting coordinates, detecting Stage 2 PII, and mapping boxes locally..."):
                        r_prep = api_client().prepare_redaction(
                            auth_token=require_token(),
                            filename=up_file.name,
                            content=up_file.getvalue(),
                            mime_type=up_file.type or guess_upload_mime(up_file.name),
                            categories=cat_filter or None,
                            include_indian_pii=inc_indian,
                            detection_profile=eff_prof,
                            use_neural_fallback=(det_prof == "neural_fallback"),
                        )
                    if r_prep.ok:
                        clear_redaction_working_state(call_backend_delete=True)
                        _sync_redaction_session(r_prep.data)
                        st.rerun()
                    else:
                        handle_api_error(r_prep, title="Redaction Preparation Failed")
        with b_clr:
            if st.button(
                "Clear & Purge",
                key="redaction_clear_btn",
                type="secondary",
                width="stretch",
                disabled=(sess is None),
            ):
                clear_redaction_working_state(call_backend_delete=True)
                st.rerun()

        if isinstance(sess, dict):
            red_id = str(sess["redaction_id"])
            regions = list(sess.get("regions") or [])
            unresolved = list(sess.get("unresolved_entities") or [])
            page_count = max(1, int(sess.get("page_count") or 1))
            cur_page = max(1, min(page_count, int(st.session_state.get("redaction_page") or 1)))

            render_quality_and_structural_advisories(
                ocr_quality_report=sess.get("ocr_quality_report"),
                extraction_quality_flags=sess.get("extraction_quality_flags"),
                manual_review_recommended=bool(unresolved),
                expander_title="Technical OCR & Localization Details",
            )
            for w in sess.get("warnings") or []:
                render_error_box(title="Localization Advisory", message=str(w), tone="warning")

            if unresolved:
                with st.expander(f"Unresolved PII Detections ({len(unresolved)} item(s) require manual review)", expanded=True):
                    for item in unresolved:
                        st.markdown(
                            f"- **Page {item.get('page')}** • `{item.get('entity_category')}` ({item.get('detection_method')}) — "
                            f"{escape_html(str(item.get('reason') or 'Draw a manual redaction box on preview.'))}"
                        )

            st.markdown("#### 2. Review & Select Regions")
            sa1, sa2 = st.columns(2)
            with sa1:
                if st.button("Select All Regions", key="redaction_select_all_btn", width="stretch", disabled=(not regions)):
                    r_upd = api_client().update_redaction_regions(
                        auth_token=require_token(),
                        redaction_id=red_id,
                        select_all=True,
                    )
                    if r_upd.ok:
                        _sync_redaction_session(r_upd.data)
                        st.rerun()
                    else:
                        handle_api_error(r_upd, title="Region Update Failed")
            with sa2:
                if st.button("Deselect All Regions", key="redaction_deselect_all_btn", width="stretch", disabled=(not regions)):
                    r_upd = api_client().update_redaction_regions(
                        auth_token=require_token(),
                        redaction_id=red_id,
                        select_all=False,
                    )
                    if r_upd.ok:
                        _sync_redaction_session(r_upd.data)
                        st.rerun()
                    else:
                        handle_api_error(r_upd, title="Region Update Failed")

            page_regions = [r for r in regions if int(r.get("page", 1)) == cur_page]
            other_selected_ids = [
                str(r["region_id"])
                for r in regions
                if int(r.get("page", 1)) != cur_page and bool(r.get("selected"))
            ]

            if page_regions:
                st.caption(f"Showing {len(page_regions)} region(s) on Page {cur_page}:")
                selected_on_page: list[str] = []
                remove_ids: list[str] = []
                rev_ver = int(sess.get("review_version") or 1)
                for idx_r, reg in enumerate(page_regions, start=1):
                    rid = str(reg["region_id"])
                    tag = "M" if reg.get("source") == "manual" else "R"
                    box = reg.get("bbox_norm") or [0, 0, 0, 0]
                    conf_v = reg.get("confidence")
                    conf_str = f"conf={float(conf_v):.2f}" if conf_v is not None else reg.get("detection_method", "")
                    lbl = (
                        f"{tag}{idx_r} [{reg.get('entity_category')}] • "
                        f"({box[0]:.2f}, {box[1]:.2f} -> {box[2]:.2f}, {box[3]:.2f}) • {conf_str}"
                    )
                    c_chk, c_del = st.columns([4.2, 1.0])
                    with c_chk:
                        checked = st.checkbox(
                            lbl,
                            value=bool(reg.get("selected")),
                            key=f"red_chk_{red_id}_v{rev_ver}_{rid}",
                        )
                        if checked:
                            selected_on_page.append(rid)
                    with c_del:
                        if st.checkbox(
                            "Del",
                            value=False,
                            key=f"red_del_{red_id}_v{rev_ver}_{rid}",
                            help="Remove this region from the review list",
                        ):
                            remove_ids.append(rid)

                if st.button("Apply Region Selection / Removals", key="redaction_apply_sel_btn", type="secondary", width="stretch"):
                    final_selected = [x for x in (other_selected_ids + selected_on_page) if x not in set(remove_ids)]
                    r_upd = api_client().update_redaction_regions(
                        auth_token=require_token(),
                        redaction_id=red_id,
                        selected_region_ids=final_selected,
                        remove_region_ids=remove_ids,
                    )
                    if r_upd.ok:
                        _sync_redaction_session(r_upd.data)
                        st.rerun()
                    else:
                        handle_api_error(r_upd, title="Failed to Update Regions")
            else:
                st.caption(f"No localized regions on Page {cur_page}. Draw directly on the preview on the right to add one.")

            with st.expander("Advanced Coordinate Entry", expanded=False):
                st.caption("Alternative precise normalized entry in [0.00, 1.00] (x=left..right, y=top..bottom):")
                mc1, mc2 = st.columns(2)
                with mc1:
                    m_cat = st.selectbox("Entity Category", options=list(_MANUAL_CATEGORY_OPTIONS), key="red_manual_cat")
                    m_x0 = st.number_input("Left (x0)", min_value=0.0, max_value=0.99, value=0.10, step=0.02, format="%.3f", key="red_manual_x0")
                    m_x1 = st.number_input("Right (x1)", min_value=0.01, max_value=1.0, value=0.55, step=0.02, format="%.3f", key="red_manual_x1")
                with mc2:
                    m_page = st.number_input("Page", min_value=1, max_value=page_count, value=cur_page, step=1, key="red_manual_page")
                    m_y0 = st.number_input("Top (y0)", min_value=0.0, max_value=0.99, value=0.18, step=0.02, format="%.3f", key="red_manual_y0")
                    m_y1 = st.number_input("Bottom (y1)", min_value=0.01, max_value=1.0, value=0.26, step=0.02, format="%.3f", key="red_manual_y1")
                m_note = st.text_input("Optional note (Advanced)", placeholder="e.g. Missed handwritten ID or signature", key="red_manual_note")
                if st.button("Add Manual Redaction Box", key="redaction_add_manual_btn", type="secondary", width="stretch"):
                    _submit_manual_box(
                        sess=sess,
                        page=int(m_page),
                        x0=float(m_x0),
                        y0=float(m_y0),
                        x1=float(m_x1),
                        y1=float(m_y1),
                        category=str(m_cat),
                        note=m_note,
                        clear_pending_draw=False,
                    )

    with col_prev:
        st.markdown("#### 3. Page Previews, Drawing & Verification")
        if not isinstance(sess, dict):
            render_empty_state(
                title="No Document Prepared for Redaction",
                description=(
                    "Upload a PDF, PNG, JPG, or TIFF file on the left and click Prepare & Localize PII "
                    "to review detected bounding boxes, draw manual regions directly on the preview, and download."
                ),
                icon="shield-check",
                badge="Local Permanent Redaction",
            )
            return

        red_id = str(sess["redaction_id"])
        regions = list(sess.get("regions") or [])
        page_count = max(1, int(sess.get("page_count") or 1))
        cur_page = max(1, min(page_count, int(st.session_state.get("redaction_page") or 1)))
        page_regions = [r for r in regions if int(r.get("page", 1)) == cur_page]
        manual_on_page = [r for r in page_regions if r.get("source") == "manual"]

        # Drop stale pending drawings if user switched pages or documents
        raw_draft = st.session_state.get("redaction_pending_draw")
        if not (
            isinstance(raw_draft, dict)
            and str(raw_draft.get("redaction_id") or "") == red_id
            and int(raw_draft.get("page") or 0) == cur_page
        ):
            st.session_state["redaction_pending_draw"] = None
            raw_draft = None

        nav1, nav2, nav3 = st.columns([0.9, 1.4, 0.9])
        with nav1:
            if st.button("Previous Page", key="redaction_prev_page_btn", width="stretch", disabled=(cur_page <= 1)):
                st.session_state["redaction_pending_draw"] = None
                st.session_state["redaction_page"] = cur_page - 1
                st.rerun()
        with nav2:
            st.markdown(
                clean_html(
                    f"""
                    <div style="text-align:center;padding:0.42rem 0.6rem;border-radius:10px;
                    background:var(--ds-card-bg);border:1px solid var(--ds-border);font-size:0.84rem;font-weight:700;">
                      Page {cur_page} of {page_count} • Review v{int(sess.get('review_version') or 1)}
                    </div>
                    """
                ),
                unsafe_allow_html=True,
            )
        with nav3:
            if st.button("Next Page", key="redaction_next_page_btn", width="stretch", disabled=(cur_page >= page_count)):
                st.session_state["redaction_pending_draw"] = None
                st.session_state["redaction_page"] = cur_page + 1
                st.rerun()

        d_tog, d_hint = st.columns([1.05, 1.55], vertical_alignment="center")
        with d_tog:
            draw_enabled = st.checkbox(
                "Enable Manual Redaction Drawing Mode",
                value=bool(st.session_state.get("redaction_draw_mode", True)),
                key="redaction_draw_mode_chk",
            )
            st.session_state["redaction_draw_mode"] = bool(draw_enabled)
        with d_hint:
            st.caption("Click and drag over any sensitive information that was missed by automatic detection.")

        tok = require_token()
        ok_orig, orig_png, err_orig = api_client().fetch_redaction_preview(
            auth_token=tok, redaction_id=red_id, page=cur_page, kind="original", show_boxes=True
        )
        ok_prop, prop_png, err_prop = api_client().fetch_redaction_preview(
            auth_token=tok, redaction_id=red_id, page=cur_page, kind="proposed", show_boxes=False
        )

        p_left, p_right = st.columns(2, gap="medium")
        with p_left:
            st.caption("Original Page (Teal = Selected, Amber = Deselected, Indigo = Manual, Coral Dashed = New Selection)")
            if ok_orig and orig_png:
                drawn_rect = render_redaction_drawing_canvas(
                    image_bytes=orig_png,
                    redaction_id=red_id,
                    page=cur_page,
                    draw_enabled=draw_enabled,
                    draft_box=raw_draft,
                    key=f"redaction_canvas_{red_id}_p{cur_page}",
                )
                if (
                    isinstance(drawn_rect, dict)
                    and str(drawn_rect.get("redaction_id") or "") == red_id
                    and int(drawn_rect.get("page") or 0) == cur_page
                    and drawn_rect.get("box_seq") != st.session_state.get("_redaction_last_box_seq")
                ):
                    st.session_state["_redaction_last_box_seq"] = drawn_rect.get("box_seq")
                    st.session_state["redaction_pending_draw"] = drawn_rect
                    raw_draft = drawn_rect
            else:
                render_error_box(title="Original Preview Unavailable", message=err_orig or "Preview failed.", tone="warning")

        with p_right:
            st.caption("Proposed Redacted Output Preview")
            if ok_prop and prop_png:
                st.image(
                    prop_png,
                    width="stretch",
                    alt=f"Proposed redacted preview for Page {cur_page} showing black boxes over selected regions",
                )
            else:
                render_error_box(title="Proposed Preview Unavailable", message=err_prop or "Preview failed.", tone="warning")

        # Mouse selection review & confirmation bar directly beneath previews
        with st.container(border=True):
            if isinstance(raw_draft, dict):
                st.markdown(
                    f"**Proposed Manual Region (Page {cur_page}):** "
                    f"`({float(raw_draft['x0']):.3f}, {float(raw_draft['y0']):.3f}) -> "
                    f"({float(raw_draft['x1']):.3f}, {float(raw_draft['y1']):.3f})`"
                )
            else:
                st.caption("No temporary box drawn on this page yet. Drag a rectangle on the Original Page preview above.")

            dc1, dc2 = st.columns([1.0, 1.35])
            with dc1:
                draw_cat = st.selectbox(
                    "Entity Category",
                    options=list(_MANUAL_CATEGORY_OPTIONS),
                    index=0,
                    key="redaction_draw_cat",
                )
            with dc2:
                draw_note = st.text_input(
                    "Optional note",
                    placeholder="e.g. Missed project code or address continuation",
                    key="redaction_draw_note",
                )

            da1, da2, da3 = st.columns(3)
            with da1:
                if st.button(
                    "Add Selected Region",
                    key="redaction_add_drawn_btn",
                    type="primary",
                    width="stretch",
                    disabled=(not isinstance(raw_draft, dict)),
                ):
                    assert isinstance(raw_draft, dict)
                    _submit_manual_box(
                        sess=sess,
                        page=cur_page,
                        x0=float(raw_draft["x0"]),
                        y0=float(raw_draft["y0"]),
                        x1=float(raw_draft["x1"]),
                        y1=float(raw_draft["y1"]),
                        category=str(draw_cat),
                        note=draw_note,
                        clear_pending_draw=True,
                    )
            with da2:
                if st.button(
                    "Cancel Selection",
                    key="redaction_cancel_drawn_btn",
                    type="secondary",
                    width="stretch",
                    disabled=(not isinstance(raw_draft, dict)),
                ):
                    st.session_state["redaction_pending_draw"] = None
                    st.rerun()
            with da3:
                last_manual_id = str(manual_on_page[-1]["region_id"]) if manual_on_page else None
                if st.button(
                    "Undo Last Manual",
                    key="redaction_undo_manual_btn",
                    type="secondary",
                    width="stretch",
                    disabled=(last_manual_id is None),
                ):
                    assert last_manual_id is not None
                    r_undo = api_client().update_redaction_regions(
                        auth_token=tok,
                        redaction_id=red_id,
                        remove_region_ids=[last_manual_id],
                    )
                    if r_undo.ok:
                        _sync_redaction_session(r_undo.data)
                        st.session_state["redaction_feedback"] = (
                            "info",
                            "Manual Region Removed",
                            f"Removed last manual region ({last_manual_id}) on Page {cur_page}.",
                        )
                        st.rerun()
                    else:
                        handle_api_error(r_undo, title="Undo Manual Region Failed")

        st.markdown("#### 4. Confirm, Generate & Verify")
        supported_fmts = list(sess.get("supported_export_formats") or ["auto"])
        def_fmt = str(sess.get("default_export_format") or "pdf")
        sel_count = int((sess.get("summary") or {}).get("selected_regions_count", 0))

        c_fmt, c_hash = st.columns([1.0, 1.3])
        with c_fmt:
            export_choice = st.selectbox(
                f"Output Format (default resolves to .{def_fmt})",
                options=supported_fmts,
                key="redaction_export_fmt_select",
            )
        with c_hash:
            st.caption(
                f"Plan Binding: `{str(sess.get('plan_sha256') or '')[:16]}...` | "
                f"Selected Regions: **{sel_count}**"
            )

        confirmed = st.checkbox(
            "I confirm permanent redaction of the selected regions after reviewing every page.",
            key="redaction_confirm_check",
        )
        if st.button(
            "Confirm, Redact & Verify Protected Document",
            key="redaction_generate_btn",
            type="primary",
            width="stretch",
            disabled=(not confirmed or sel_count == 0 or not pii_ready),
        ):
            with st.spinner("Applying permanent redactions and running independent integrity verification..."):
                r_gen = api_client().generate_redacted_document(
                    auth_token=tok,
                    redaction_id=red_id,
                    confirmed=True,
                    expected_original_sha256=str(sess["original_sha256"]),
                    expected_plan_sha256=str(sess["plan_sha256"]),
                    export_format=export_choice,
                )
            if r_gen.ok:
                st.session_state["redaction_generate_result"] = r_gen.data
                ok_dl, dl_bytes, _, err_dl = api_client().download_redacted_document(
                    auth_token=tok, redaction_id=red_id
                )
                if ok_dl and dl_bytes:
                    st.session_state["redaction_download_bytes"] = dl_bytes
                    st.session_state["redaction_download_meta"] = {
                        "filename": r_gen.data.get("export_filename", "redacted_document"),
                        "mime": r_gen.data.get("export_mime_type", "application/octet-stream"),
                    }
                    r_ref = api_client().get_redaction_session(auth_token=tok, redaction_id=red_id)
                    if r_ref.ok:
                        st.session_state["redaction_session"] = r_ref.data
                    invalidate_dashboard_cache()
                    st.rerun()
                else:
                    render_error_box(
                        title="Protected Download Retrieval Failed",
                        message=err_dl or "Verification passed, but downloading the binary payload failed.",
                        tone="error",
                    )
            else:
                st.session_state["redaction_download_bytes"] = None
                st.session_state["redaction_download_meta"] = None
                handle_api_error(r_gen, title="Redaction Generation or Verification Blocked")

        dl_bytes = st.session_state.get("redaction_download_bytes")
        dl_meta = st.session_state.get("redaction_download_meta")
        if isinstance(gen_res, dict) and gen_res.get("download_ready") and isinstance(dl_bytes, (bytes, bytearray)) and dl_meta:
            ver = gen_res.get("verification_report") or {}
            checks = ver.get("checks") or {}
            st.markdown(
                clean_html(
                    f"""
                    <div class="ds-card" style="margin:0.65rem 0;">
                      <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:0.5rem;margin-bottom:0.45rem;">
                        <strong>Protected Document Ready: {escape_html(str(dl_meta.get('filename')))}</strong>
                        {status_badge_html("Verification Passed (Selected Regions)", tone="success", dot=True)}
                      </div>
                      <div style="font-size:0.80rem;color:var(--ds-text-secondary);line-height:1.5;">
                        <strong>Mode:</strong> {escape_html(str(gen_res.get('export_mode', 'n/a')))} •
                        <strong>Format:</strong> .{escape_html(str(gen_res.get('export_format', 'pdf')))} •
                        <strong>Size:</strong> {len(dl_bytes):,} bytes •
                        <strong>Latency:</strong> {gen_res.get('processing_time_ms', 0)} ms<br>
                        <strong>Verified Checks:</strong> Metadata Scrubbed ({bool(checks.get('metadata_scrubbed'))}),
                        Opaque Black Regions ({bool(checks.get('redacted_regions_opaque_black'))}),
                        Text Cleared ({checks.get('redacted_regions_text_clear', 'n/a')})<br>
                        <em>{escape_html(str(ver.get('guarantee_notice') or ''))}</em>
                      </div>
                    </div>
                    """
                ),
                unsafe_allow_html=True,
            )
            st.download_button(
                f"Download Protected File ({dl_meta['filename']})",
                data=bytes(dl_bytes),
                file_name=str(dl_meta["filename"]),
                mime=str(dl_meta["mime"]),
                type="primary",
                width="stretch",
                key=f"redaction_download_btn_{red_id}_v{gen_res.get('review_version', 1)}",
            )
