"""Page D: Privacy Protection & Text-Level PII Masking workspace connected to Stage 2 APIs."""

from __future__ import annotations

from typing import Any

import streamlit as st

from frontend.components import (
    render_empty_state,
    render_entity_breakdown_pills,
    render_error_box,
    render_page_header,
    render_pii_breakdown_chart,
    render_upload_area,
    status_badge_html,
)
from frontend.config import (
    MASKING_MODES,
    PAGE_MAP,
    PII_CANONICAL_CATEGORIES,
    PII_INDIAN_SUBTYPES,
)
from frontend.services.api_client import BackendReadinessSnapshot
from frontend.utils.actions import (
    api_client,
    guess_upload_mime,
    handle_api_error,
    require_token,
    validate_upload_limits,
)
from frontend.utils.formatting import build_highlighted_pii_html, clean_html, escape_html
from frontend.utils.state import invalidate_dashboard_cache
from frontend.views.privacy_redaction import (
    clear_redaction_working_state,
    render_document_redaction_workspace,
)


_REVIEW_REASON_MESSAGES: dict[str, str] = {
    "uncertain_or_low_confidence_detections": "Some detected items had low confidence and should be checked manually.",
    "neural_only_fallback_mode": "Rule-based checks were skipped; please review sensitive details manually.",
    "partial_masking_not_anonymization": "Partial masking hides parts of each value and does not fully anonymize data.",
    "stage1_classification_manual_review": "The document type was uncertain and may need manual verification.",
    "ambiguous_person_near_fee_context_retained": "A possible person name appeared near payment text; please review before sharing.",
    "unresolved_person_field": "A name field was found, but the name value could not be confirmed automatically.",
    "unresolved_id_number_field": "An ID number label was found, but the number could not be confirmed automatically.",
}


def _format_pii_review_reason(raw_reason: str) -> str:
    """Translate backend PII review codes into plain, user-friendly guidance."""
    cleaned = str(raw_reason or "").strip()
    if cleaned in _REVIEW_REASON_MESSAGES:
        return _REVIEW_REASON_MESSAGES[cleaned]
    if cleaned.startswith("suppressed_"):
        return ""
    return cleaned.replace("_", " ").capitalize() + "." if cleaned else ""


def render_privacy_view(snapshot: BackendReadinessSnapshot) -> None:
    """Render Text Privacy Protection and Local PDF/Image Permanent Redaction."""
    pii_diag = snapshot.services.get("pii")
    pii_ready = bool(pii_diag and pii_diag.reachable and pii_diag.status_code == 200)
    render_page_header(
        PAGE_MAP["privacy"],
        right_badge_label="Privacy Service Ready" if pii_ready else "Privacy Service Unavailable",
        right_badge_tone="success" if pii_ready else "warning",
    )

    seg_kwargs: dict[str, Any] = {}
    if "privacy_mode_selector" not in st.session_state:
        seg_kwargs["default"] = "Text Privacy Protection"
    mode_view = (
        st.segmented_control(
            "Privacy Protection Mode",
            options=["Text Privacy Protection", "Document Redaction (PDF & Image)"],
            key="privacy_mode_selector",
            **seg_kwargs,
        )
        or "Text Privacy Protection"
    )
    st.markdown("<div style='height:0.35rem;'></div>", unsafe_allow_html=True)

    if mode_view == "Document Redaction (PDF & Image)":
        render_document_redaction_workspace(snapshot, pii_ready)
        return

    st.caption(
        "Text Privacy Protection masks extracted text only without editing source files. "
        "Switch to Document Redaction (PDF & Image) above to permanently redact files."
    )

    col_left, col_right = st.columns([1.0, 1.05], gap="large")

    # Reset widget-bound inputs cleanly BEFORE instantiating text_area / file_uploader
    if st.session_state.pop("_privacy_clear_requested", False):
        st.session_state["privacy_text_draft"] = ""
        st.session_state["privacy_upload_nonce"] = int(st.session_state.get("privacy_upload_nonce", 0)) + 1

    with col_left:
        st.markdown("#### Input Source & Masking Configuration")
        tab_text, tab_upload = st.tabs(["Raw Text Input", "Upload Document"])
        with tab_text:
            text_val = st.text_area(
                "Text to scan and mask",
                height=170,
                max_chars=100_000,
                placeholder="Paste text containing personal names, emails, phones, Aadhaar, PAN, or UPI IDs...",
                key="privacy_text_draft",
            )
        with tab_upload:
            upload_nonce = int(st.session_state.get("privacy_upload_nonce", 0))
            uploaded = render_upload_area(
                key=f"privacy_upload_file_{upload_nonce}",
                label="Upload PDF, PNG, JPG, JPEG, or TIFF to extract and mask sensitive information",
            )

        mode_options = [m[0] for m in MASKING_MODES]
        mode_labels = {m[0]: m[1] for m in MASKING_MODES}
        mode_descs = {m[0]: m[2] for m in MASKING_MODES}
        selected_mode = st.selectbox(
            "Masking Method",
            options=mode_options,
            format_func=lambda k: mode_labels[k],
            key="privacy_mask_mode",
        )
        st.caption(mode_descs[selected_mode])

        with st.expander("Entity Categories", expanded=False):
            prefs = st.session_state.get("privacy_preferences") or {}
            cat_filter = st.multiselect(
                "Sensitive Information Categories (empty = all)",
                options=[*PII_CANONICAL_CATEGORIES, *PII_INDIAN_SUBTYPES],
                key="privacy_cat_filter",
            )
            include_indian = st.checkbox(
                "Enable Indian ID & Payment Rules (Aadhaar, PAN, UPI ID)",
                value=bool(prefs.get("include_indian_pii", True)),
                key="privacy_indian_toggle",
            )

        eff_profile = "hybrid_document_aware"
        use_neural_only = False

        st.markdown(
            clean_html(
                f"""
                <div style="display:flex;gap:0.35rem;flex-wrap:wrap;margin:0.5rem 0 0.85rem;">
                  {"".join(status_badge_html(c, tone="secondary") for c in PII_INDIAN_SUBTYPES)}
                  {status_badge_html("9 Canonical Types", tone="primary")}
                </div>
                """
            ),
            unsafe_allow_html=True,
        )

        has_text = bool((text_val or "").strip())
        if st.button(
            "Mask Sensitive Text",
            key="privacy_mask_btn",
            type="primary",
            width="stretch",
            wrap=True,
            disabled=(not pii_ready),
        ):
            if not has_text:
                render_error_box(title="Text Required", message="Enter text in Raw Text Input before masking.", tone="warning")
            else:
                st.session_state["pii_detect_result"] = None
                st.session_state["pii_mask_result"] = None
                st.session_state["pii_process_result"] = None
                with st.spinner(f"Applying {selected_mode} masking on Stage 2 DistilBERT + hybrid detector..."):
                    res = api_client().mask_pii(
                        auth_token=require_token(),
                        text=text_val,
                        mode=selected_mode,
                        categories=cat_filter or None,
                        include_indian_pii=include_indian,
                        detection_profile=eff_profile,
                        use_neural_fallback=use_neural_only,
                    )
                if res.ok:
                    st.session_state["pii_mask_result"] = res.data
                    st.session_state["pii_detect_result"] = None
                    st.session_state["pii_process_result"] = None
                    st.session_state["pii_last_input_text"] = text_val
                    invalidate_dashboard_cache()
                    st.rerun()
                else:
                    handle_api_error(res, title="PII Masking Failed")
        if st.button(
            "Detect Sensitive Information Only",
            key="privacy_detect_btn",
            type="secondary",
            width="stretch",
            wrap=True,
            disabled=(not pii_ready),
        ):
            if not has_text:
                render_error_box(title="Text Required", message="Enter text in Raw Text Input before scanning.", tone="warning")
            else:
                st.session_state["pii_detect_result"] = None
                st.session_state["pii_mask_result"] = None
                st.session_state["pii_process_result"] = None
                with st.spinner("Scanning text for sensitive information..."):
                    res = api_client().detect_pii(
                        auth_token=require_token(),
                        text=text_val,
                        categories=cat_filter or None,
                        include_indian_pii=include_indian,
                        detection_profile=eff_profile,
                        use_neural_fallback=use_neural_only,
                    )
                if res.ok:
                    st.session_state["pii_detect_result"] = res.data
                    st.session_state["pii_mask_result"] = None
                    st.session_state["pii_process_result"] = None
                    st.session_state["pii_last_input_text"] = text_val
                    invalidate_dashboard_cache()
                    st.rerun()
                else:
                    handle_api_error(res, title="PII Detection Failed")
        st.caption("Detection-only mode identifies sensitive items without modifying the original text.")

        if st.button(
            "Extract, Classify & Mask Uploaded Document",
            key="privacy_process_doc_btn",
            type="primary",
            width="stretch",
            disabled=(uploaded is None or not pii_ready),
        ):
            up_err = validate_upload_limits([uploaded])
            if up_err:
                render_error_box(title="Upload Limit Validation", message=up_err, tone="error")
            else:
                st.session_state["pii_process_result"] = None
                st.session_state["pii_mask_result"] = None
                st.session_state["pii_detect_result"] = None
                st.session_state["pii_last_input_text"] = ""
                with st.spinner("Extracting document text, classifying (Stage 1), and masking PII (Stage 2)..."):
                    res = api_client().process_document(
                        auth_token=require_token(),
                        filename=uploaded.name,
                        content=uploaded.getvalue(),
                        mime_type=uploaded.type or guess_upload_mime(uploaded.name),
                        mode=selected_mode,
                        categories=cat_filter or None,
                        include_indian_pii=include_indian,
                        detection_profile=eff_profile,
                        use_neural_fallback=use_neural_only,
                        include_extracted_text=True,
                    )
                if res.ok:
                    st.session_state["pii_process_result"] = res.data
                    st.session_state["pii_mask_result"] = None
                    st.session_state["pii_detect_result"] = None
                    st.session_state["pii_last_input_text"] = str(res.data.get("extracted_text") or "")
                    invalidate_dashboard_cache()
                    st.rerun()
                else:
                    handle_api_error(res, title="Document PII Processing Failed")

        if st.button(
            "Clear Sensitive Working Text & Results",
            key="privacy_clear_all_btn",
            type="secondary",
            width="stretch",
        ):
            st.session_state["_privacy_clear_requested"] = True
            st.session_state["pii_detect_result"] = None
            st.session_state["pii_mask_result"] = None
            st.session_state["pii_process_result"] = None
            st.session_state["pii_last_input_text"] = ""
            clear_redaction_working_state(call_backend_delete=True)
            st.rerun()

    with col_right:
        st.markdown("#### PII Detection & Comparison Panel")
        det_res = st.session_state.get("pii_detect_result")
        mask_res = st.session_state.get("pii_mask_result")
        proc_res = st.session_state.get("pii_process_result")

        active_pii = None
        cls_summary = None
        if proc_res:
            active_pii = proc_res.get("pii_masking") or {}
            cls_summary = proc_res.get("classification")
        elif mask_res:
            active_pii = mask_res
        elif det_res:
            active_pii = det_res

        if active_pii:
            total_det = int(active_pii.get("total_detected_entities", 0))
            total_masked = int(active_pii.get("total_masked_entities", total_det if (mask_res or proc_res) else 0)) if (mask_res or proc_res) else 0
            review_req = bool(active_pii.get("review_required", False))
            raw_reasons = list(active_pii.get("review_reasons") or [])
            friendly_reasons = [
                msg for msg in (_format_pii_review_reason(r) for r in raw_reasons) if msg
            ]
            # Deduplicate while preserving order
            friendly_reasons = list(dict.fromkeys(friendly_reasons))
            counts = dict(active_pii.get("entity_counts_by_category") or {})
            indian_counts = {
                k: int(v)
                for k, v in (active_pii.get("supplemental_indian_pii_counts") or {}).items()
                if int(v) > 0
            }
            entities_meta = list(active_pii.get("entities_metadata") or active_pii.get("entities") or [])
            masked_text = active_pii.get("masked_text")

            raw_mode = str(active_pii.get("mode") or ("detect_only" if det_res else selected_mode))
            method_display = "Scan Only (No Masking)" if raw_mode == "detect_only" else mode_labels.get(raw_mode, raw_mode.replace("_", " ").title())
            review_status_label = "Manual Review Recommended" if review_req else "No Review Flags"

            if proc_res:
                doc_name = str(proc_res.get("filename") or "Uploaded Document")
                doc_cat = str((cls_summary or {}).get("predicted_label") or "Unknown")
            else:
                doc_name = "Raw Text Input"
                doc_cat = "Pasted Text"

            reason_block = (
                "<div style='margin-top:0.55rem;font-size:0.80rem;color:#B45309;line-height:1.45;'>"
                + "<br>".join(f"• {escape_html(m)}" for m in friendly_reasons)
                + "</div>"
                if friendly_reasons
                else ""
            )

            st.markdown(
                clean_html(
                    f"""
                    <div class="ds-card" style="margin-bottom:0.85rem;">
                      <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:0.5rem;margin-bottom:0.65rem;">
                        <div>
                          <div style="font-size:0.74rem;font-weight:700;color:var(--ds-text-secondary);">DOCUMENT &amp; CATEGORY</div>
                          <div style="font-weight:800;font-size:1.0rem;">{escape_html(doc_name)} • {escape_html(doc_cat)}</div>
                        </div>
                        {status_badge_html(review_status_label, tone="warning" if review_req else "success", dot=True)}
                      </div>
                      <div style="display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:0.5rem;font-size:0.82rem;">
                        <div><strong>Sensitive Info Detected:</strong> {total_det}</div>
                        <div><strong>Sensitive Info Masked:</strong> {total_masked}</div>
                        <div><strong>Masking Method:</strong> {escape_html(method_display)}</div>
                        <div><strong>Manual Review Status:</strong> {escape_html(review_status_label)}</div>
                      </div>
                      {reason_block}
                    </div>
                    """
                ),
                unsafe_allow_html=True,
            )

            render_entity_breakdown_pills(entities_meta)
            if review_req:
                render_error_box(
                    title="Manual Review Notice",
                    message="Automated detection may miss or misclassify sensitive details. Verify the masked output before sharing.",
                    tone="warning",
                )
            else:
                st.caption("Review the masked output below before copying or exporting.")

            tab_comp, tab_hi, tab_chart = st.tabs(
                ["Masked Output & Export", "Highlighted Spans", "Category Breakdown"]
            )

            with tab_comp:
                last_src = st.session_state.get("pii_last_input_text") or ""
                req_tag = str(
                    (proc_res or mask_res or det_res or {}).get("request_id") or "active"
                )[:16]
                if proc_res:
                    orig_label = "Original Extracted Text"
                    masked_label = "Masked Document Text"
                    cmp_options = [
                        "Side-by-Side",
                        "Full-Width Stacked",
                        "Original Extracted Text",
                        "Masked Document Text",
                    ]
                else:
                    orig_label = "Original Working Text"
                    masked_label = "Masked Output Text"
                    cmp_options = [
                        "Side-by-Side",
                        "Full-Width Stacked",
                        "Original Working Text",
                        "Masked Output Text",
                    ]
                orig_display = (
                    last_src
                    if last_src
                    else "(Original extracted text is transient and not available for this response.)"
                )
                masked_display = (
                    masked_text
                    if masked_text is not None
                    else "(Detection-only scan; run Mask Sensitive Text to generate masked output.)"
                )
                if last_src or masked_text is not None:
                    view_mode = (
                        st.segmented_control(
                            "Comparison View Layout",
                            options=cmp_options,
                            default="Side-by-Side" if last_src else masked_label,
                            key=f"privacy_cmp_layout_{req_tag}",
                        )
                        or ("Side-by-Side" if last_src else masked_label)
                    )
                    if view_mode == "Full-Width Stacked":
                        st.text_area(
                            orig_label,
                            value=orig_display,
                            height=150,
                            disabled=True,
                            key=f"privacy_orig_preview_{req_tag}",
                        )
                        st.text_area(
                            masked_label,
                            value=masked_display,
                            height=150,
                            disabled=True,
                            key=f"privacy_masked_preview_{req_tag}",
                        )
                    elif view_mode == orig_label:
                        st.text_area(
                            orig_label,
                            value=orig_display,
                            height=210,
                            disabled=True,
                            key=f"privacy_orig_only_preview_{req_tag}",
                        )
                    elif view_mode == masked_label:
                        st.text_area(
                            masked_label,
                            value=masked_display,
                            height=210,
                            disabled=True,
                            key=f"privacy_masked_doc_preview_{req_tag}",
                        )
                    else:
                        c_orig, c_mask = st.columns(2)
                        with c_orig:
                            st.text_area(
                                orig_label,
                                value=orig_display,
                                height=180,
                                disabled=True,
                                key=f"privacy_orig_preview_{req_tag}",
                            )
                        with c_mask:
                            st.text_area(
                                masked_label,
                                value=masked_display,
                                height=180,
                                disabled=True,
                                key=f"privacy_masked_preview_{req_tag}",
                            )

                if masked_text is not None:
                    with st.expander("Copyable Masked Text Block", expanded=False):
                        st.code(masked_text, language="text")
                    dl_stem = str((proc_res or {}).get("filename") or "masked_output")
                    st.download_button(
                        "Download Masked Text (.txt)",
                        data=masked_text.encode("utf-8"),
                        file_name=f"{dl_stem}_masked.txt" if proc_res else "masked_output.txt",
                        mime="text/plain",
                        width="stretch",
                        key=f"privacy_download_btn_{req_tag}",
                    )

            with tab_hi:
                last_src = st.session_state.get("pii_last_input_text") or ""
                if last_src and entities_meta:
                    st.caption("Original text with detected sensitive item positions highlighted safely:")
                    st.markdown(build_highlighted_pii_html(last_src, entities_meta, use_masked_offsets=False), unsafe_allow_html=True)
                elif masked_text is not None:
                    st.caption("Masked output with replacement offsets highlighted safely:")
                    st.markdown(build_highlighted_pii_html(masked_text, entities_meta, use_masked_offsets=True), unsafe_allow_html=True)
                else:
                    render_empty_state(
                        title="No Highlight Spans Available",
                        description="Submit raw text or upload a document to highlight entity positions.",
                        icon="shield-check",
                    )

            with tab_chart:
                chart_counts: dict[str, int] = {}
                for ent in entities_meta:
                    etype = str(
                        ent.get("subtype")
                        or ent.get("label")
                        or ent.get("entity_type")
                        or ent.get("category")
                        or "UNKNOWN"
                    )
                    chart_counts[etype] = chart_counts.get(etype, 0) + 1
                if not chart_counts:
                    reconciled_counts = dict(counts)
                    sub_id_total = sum(int(indian_counts.get(k, 0)) for k in ("AADHAAR", "PAN"))
                    if sub_id_total > 0 and "ID_NUMBER" in reconciled_counts:
                        rem_id = int(reconciled_counts["ID_NUMBER"]) - sub_id_total
                        if rem_id > 0:
                            reconciled_counts["ID_NUMBER"] = rem_id
                        else:
                            reconciled_counts.pop("ID_NUMBER", None)
                    for k, v in indian_counts.items():
                        if v > 0:
                            reconciled_counts[k] = v
                    chart_counts = reconciled_counts
                render_pii_breakdown_chart(chart_counts)
        else:
            render_empty_state(
                title="No PII Scan Results Loaded",
                description="Run text detection, text masking, or uploaded document processing to view actual entity counts and masked text.",
                icon="shield-check",
                badge="Zero Spans Processed",
            )
            st.markdown("<div style='height:0.65rem;'></div>", unsafe_allow_html=True)
            render_pii_breakdown_chart(None)
