"""Reusable DocuMind card, banner, badge, skeleton, and structured result components."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from typing import Any

import streamlit as st

from frontend.components.icons import category_icon_style, lucide_icon
from frontend.config import ANIMATIONS_DIR
from frontend.utils.formatting import clean_html, escape_html


def render_hero_banner(
    *,
    eyebrow: str,
    title: str,
    description: str,
    eyebrow_icon: str = "sparkles",
    right_badge: str | None = None,
) -> None:
    """Render an animated light-gradient SaaS hero banner."""
    badge_html = (
        f'<div style="margin-top:0.85rem;">{status_badge_html(right_badge, tone="primary")}</div>'
        if right_badge
        else ""
    )
    st.markdown(
        clean_html(
            f"""
            <div class="ds-hero">
              <div class="ds-hero-eyebrow">
                {lucide_icon(eyebrow_icon, size=14, color="#6366F1")}
                <span>{escape_html(eyebrow)}</span>
              </div>
              <h2 class="ds-hero-title">{escape_html(title)}</h2>
              <p class="ds-hero-desc">{escape_html(description)}</p>
              {badge_html}
            </div>
            """
        ),
        unsafe_allow_html=True,
    )


def status_badge_html(label: str, *, tone: str = "neutral", dot: bool = False) -> str:
    """Build a crisp pill status badge using centralized palette classes."""
    tone_cls = (
        tone
        if tone in {"primary", "secondary", "accent", "success", "warning", "error", "neutral"}
        else "neutral"
    )
    dot_cls = tone if tone in {"success", "warning", "error"} else "neutral"
    dot_html = f'<span class="ds-dot ds-dot-{dot_cls}"></span>' if dot else ""
    return f'<span class="ds-badge ds-badge-{tone_cls}">{dot_html}{escape_html(label)}</span>'


def render_status_badge(label: str, *, tone: str = "neutral", dot: bool = False) -> None:
    """Render a standalone status pill badge."""
    st.markdown(status_badge_html(label, tone=tone, dot=dot), unsafe_allow_html=True)


def render_section_heading(
    title: str,
    *,
    icon: str = "layers",
    badge: str | None = None,
    badge_tone: str = "neutral",
) -> None:
    """Render a compact SaaS section heading with optional status pill."""
    badge_html = status_badge_html(badge, tone=badge_tone) if badge else ""
    st.markdown(
        clean_html(
            f"""
            <div class="ds-section-head">
              <div class="ds-section-title">
                {lucide_icon(icon, size=17, color="#6366F1")}
                <span>{escape_html(title)}</span>
              </div>
              {badge_html}
            </div>
            """
        ),
        unsafe_allow_html=True,
    )


def render_stat_cards(items: Sequence[dict[str, Any]]) -> None:
    """Render responsive metric cards in equal columns."""
    if not items:
        return
    cols = st.columns(len(items))
    tone_colors = {
        "primary": ("rgba(99,102,241,0.12)", "#6366F1"),
        "secondary": ("rgba(139,92,246,0.12)", "#8B5CF6"),
        "accent": ("rgba(14,165,233,0.12)", "#0EA5E9"),
        "success": ("rgba(16,185,129,0.12)", "#10B981"),
        "warning": ("rgba(245,158,11,0.12)", "#F59E0B"),
        "error": ("rgba(239,68,68,0.12)", "#EF4444"),
    }
    for col, item in zip(cols, items):
        tone = str(item.get("tone", "primary"))
        bg, fg = tone_colors.get(tone, tone_colors["primary"])
        icon_name = str(item.get("icon", "activity"))
        with col:
            st.markdown(
                clean_html(
                    f"""
                    <div class="ds-stat-card">
                      <div class="ds-stat-top">
                        <span class="ds-stat-label">{escape_html(item.get("label", ""))}</span>
                        <span class="ds-stat-icon" style="background:{bg};">
                          {lucide_icon(icon_name, size=17, color=fg)}
                        </span>
                      </div>
                      <div class="ds-stat-value">{escape_html(item.get("value", "0"))}</div>
                      <div class="ds-stat-caption">{escape_html(item.get("caption", ""))}</div>
                    </div>
                    """
                ),
                unsafe_allow_html=True,
            )


def render_feature_card(
    *,
    title: str,
    description: str,
    icon: str = "sparkles",
    badge: str | None = None,
    badge_tone: str = "neutral",
    accent_color: str = "#6366F1",
) -> None:
    """Render a layered feature card with icon, title, description, and optional badge."""
    badge_block = f'<div style="margin-top:0.75rem;">{status_badge_html(badge, tone=badge_tone)}</div>' if badge else ""
    st.markdown(
        clean_html(
            f"""
            <div class="ds-card" style="height:100%;">
              <div style="display:flex;align-items:center;gap:0.65rem;margin-bottom:0.55rem;">
                <span class="ds-stat-icon" style="background:rgba(99,102,241,0.10);">
                  {lucide_icon(icon, size=18, color=accent_color)}
                </span>
                <h4 style="margin:0;font-size:1.0rem;font-weight:700;">{escape_html(title)}</h4>
              </div>
              <p style="margin:0;font-size:0.86rem;color:var(--ds-text-secondary);line-height:1.5;">
                {escape_html(description)}
              </p>
              {badge_block}
            </div>
            """
        ),
        unsafe_allow_html=True,
    )


def render_empty_state(
    *,
    title: str,
    description: str,
    icon: str = "folder-search",
    badge: str | None = None,
) -> None:
    """Render a polished empty state without fabricating sample data."""
    badge_html = f'<div style="margin-top:0.85rem;">{status_badge_html(badge, tone="neutral")}</div>' if badge else ""
    st.markdown(
        clean_html(
            f"""
            <div class="ds-empty-state">
              <div class="ds-empty-icon">{lucide_icon(icon, size=22, color="#6366F1")}</div>
              <h4 class="ds-empty-title">{escape_html(title)}</h4>
              <p class="ds-empty-desc">{escape_html(description)}</p>
              {badge_html}
            </div>
            """
        ),
        unsafe_allow_html=True,
    )


def render_error_box(
    *,
    title: str,
    message: str,
    tone: str = "error",
    icon: str | None = None,
) -> None:
    """Render an accessible styled error, warning, info, or success callout."""
    default_icons = {
        "error": ("x-circle", "#DC2626"),
        "warning": ("alert-triangle", "#D97706"),
        "info": ("info", "#0284C7"),
        "success": ("check-circle", "#059669"),
    }
    eff_icon, fg = default_icons.get(tone, default_icons["info"])
    chosen_icon = icon or eff_icon
    st.markdown(
        clean_html(
            f"""
            <div class="ds-alert ds-alert-{escape_html(tone)}">
              <div style="margin-top:1px;">{lucide_icon(chosen_icon, size=18, color=fg)}</div>
              <div style="min-width:0;flex:1;">
                <div style="font-weight:700;margin-bottom:0.15rem;">{escape_html(title)}</div>
                <div style="overflow-wrap:anywhere;">{escape_html(message)}</div>
              </div>
            </div>
            """
        ),
        unsafe_allow_html=True,
    )


def render_consolidated_notices(
    notices: Iterable[Any],
    *,
    title: str = "Privacy & Grounding Notices",
    tone: str = "warning",
) -> None:
    """Deduplicate repeated notices and render them once in a clean consolidated callout."""
    seen: list[str] = []
    for raw in notices:
        txt = str(raw or "").strip()
        if txt and txt not in seen:
            seen.append(txt)
    if not seen:
        return
    if len(seen) == 1:
        render_error_box(title=title, message=seen[0], tone=tone)
        return
    bullets = "".join(f"<li style='margin-bottom:0.25rem;'>{escape_html(item)}</li>" for item in seen)
    icon_name = "alert-triangle" if tone == "warning" else "info"
    fg = "#D97706" if tone == "warning" else "#0284C7"
    st.markdown(
        clean_html(
            f"""
            <div class="ds-alert ds-alert-{escape_html(tone)}">
              <div style="margin-top:1px;">{lucide_icon(icon_name, size=18, color=fg)}</div>
              <div style="min-width:0;flex:1;">
                <div style="font-weight:700;margin-bottom:0.35rem;">{escape_html(title)}</div>
                <ul style="margin:0;padding-left:1.15rem;line-height:1.45;">{bullets}</ul>
              </div>
            </div>
            """
        ),
        unsafe_allow_html=True,
    )


def render_skeleton_block(*, lines: int = 3) -> None:
    """Render lightweight CSS shimmer skeleton lines for async UI states."""
    widths = ["42%", "88%", "74%", "92%", "60%"]
    rows = "".join(
        f'<div class="ds-skeleton" style="height:13px;width:{widths[i % len(widths)]};margin-bottom:0.55rem;"></div>'
        for i in range(max(1, lines))
    )
    st.markdown(
        f'<div class="ds-card">{rows}</div>',
        unsafe_allow_html=True,
    )


def render_ai_processing_indicator(
    *,
    label: str = "Pipeline Ready (Standby)",
    progress_percent: int = 0,
) -> None:
    """Render lightweight animated SVG pulse + gradient progress track."""
    svg_path = ANIMATIONS_DIR / "pipeline_pulse.svg"
    pulse_svg = svg_path.read_text(encoding="utf-8").strip() if svg_path.is_file() else ""
    pct = max(0, min(100, int(progress_percent)))
    st.markdown(
        clean_html(
            f"""
            <div class="ds-card-glass">
              <div style="display:flex;justify-content:space-between;align-items:center;gap:0.75rem;flex-wrap:wrap;margin-bottom:0.55rem;">
                <div style="display:flex;align-items:center;gap:0.5rem;">
                  {lucide_icon("cpu", size=17, color="#6366F1")}
                  <span style="font-weight:700;font-size:0.86rem;">{escape_html(label)}</span>
                </div>
                <div style="display:flex;align-items:center;gap:0.55rem;">
                  <span style="font-size:0.76rem;font-weight:700;color:var(--ds-primary);">{pct}%</span>
                  <div style="max-width:155px;">{pulse_svg}</div>
                </div>
              </div>
              <div class="ds-progress-track">
                <div class="ds-progress-fill" style="width:{pct}%;"></div>
              </div>
            </div>
            """
        ),
        unsafe_allow_html=True,
    )


def render_document_card(
    *,
    title: str,
    category: str,
    subtitle: str,
    status_label: str = "Indexed",
    status_tone: str = "success",
    extra_badges: Sequence[tuple[str, str]] = (),
    selected: bool = False,
) -> None:
    """Render a consistent document summary card with category icon and metadata pills."""
    icon_name, accent = category_icon_style(category)
    border_style = "border:1.5px solid #6366F1;box-shadow:var(--ds-shadow-md);" if selected else ""
    extra_html = "".join(status_badge_html(lbl, tone=tn) for lbl, tn in extra_badges if lbl)
    st.markdown(
        clean_html(
            f"""
            <div class="ds-card" style="{border_style}">
              <div style="display:flex;justify-content:space-between;align-items:flex-start;gap:0.5rem;flex-wrap:wrap;">
                <div style="display:flex;align-items:center;gap:0.65rem;min-width:0;flex:1;">
                  <span class="ds-stat-icon" style="background:rgba(99,102,241,0.10);">
                    {lucide_icon(icon_name, size=17, color=accent)}
                  </span>
                  <div style="min-width:0;flex:1;">
                    <div style="font-weight:700;font-size:0.93rem;overflow-wrap:anywhere;">{escape_html(title)}</div>
                    <div style="font-size:0.78rem;color:var(--ds-text-secondary);overflow-wrap:anywhere;">{escape_html(subtitle)}</div>
                  </div>
                </div>
                {status_badge_html(status_label, tone=status_tone)}
              </div>
              <div style="margin-top:0.75rem;display:flex;flex-wrap:wrap;gap:0.35rem;">
                {status_badge_html(category, tone="primary")}
                {extra_html}
              </div>
            </div>
            """
        ),
        unsafe_allow_html=True,
    )


def entity_category_tone(entity_type: str | None) -> str:
    """Map PII entity categories to consistent visual badge tones."""
    norm = str(entity_type or "").upper()
    if any(k in norm for k in ("PAN", "AADHAAR", "PASSPORT", "SSN", "TAX", "GOV", "LICENSE")):
        return "error"
    if any(k in norm for k in ("CARD", "BANK", "ACCOUNT", "IBAN", "IFSC", "UPI", "FINANC")):
        return "warning"
    if any(k in norm for k in ("EMAIL", "PHONE", "URL", "IP")):
        return "accent"
    if any(k in norm for k in ("PERSON", "NAME")):
        return "primary"
    if any(k in norm for k in ("ORG", "LOCATION", "ADDRESS", "DATE")):
        return "secondary"
    return "neutral"


def render_entity_breakdown_pills(
    entities_metadata: Sequence[Mapping[str, Any]],
    *,
    title: str = "Detected Entity Breakdown",
) -> None:
    """Summarize real detected PII entities as color-coded category pills."""
    if not entities_metadata:
        return
    counts: dict[str, int] = {}
    masked_counts: dict[str, int] = {}
    for ent in entities_metadata:
        etype = str(
            ent.get("subtype")
            or ent.get("label")
            or ent.get("entity_type")
            or ent.get("category")
            or "UNKNOWN"
        )
        counts[etype] = counts.get(etype, 0) + 1
        if ent.get("masked", True):
            masked_counts[etype] = masked_counts.get(etype, 0) + 1
    pills = []
    for etype, cnt in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])):
        tone = entity_category_tone(etype)
        mc = masked_counts.get(etype, 0)
        label = f"{etype}: {cnt}" if mc == cnt else f"{etype}: {mc}/{cnt} masked"
        pills.append(status_badge_html(label, tone=tone))
    st.markdown(
        clean_html(
            f"""
            <div class="ds-card-static" style="margin-bottom:0.75rem;">
              <div style="font-weight:700;font-size:0.84rem;margin-bottom:0.5rem;color:var(--ds-text-primary);">
                {escape_html(title)}
              </div>
              <div style="display:flex;flex-wrap:wrap;gap:0.4rem;">
                {"".join(pills)}
              </div>
            </div>
            """
        ),
        unsafe_allow_html=True,
    )


def _format_field_value(val: Any) -> str:
    """Format extracted values cleanly for structured cards without fabricating content."""
    if val is None or val == "" or val == []:
        return "—"
    if isinstance(val, bool):
        return "Yes" if val else "No"
    if isinstance(val, (int, float)):
        return str(val)
    if isinstance(val, list):
        formatted_items: list[str] = []
        for item in val:
            if isinstance(item, Mapping):
                parts = [f"{k.replace('_', ' ').title()}: {v}" for k, v in item.items() if v not in (None, "")]
                if parts:
                    formatted_items.append(" | ".join(parts))
            else:
                formatted_items.append(str(item))
        return "; ".join(formatted_items) if formatted_items else "—"
    if isinstance(val, Mapping):
        parts = [f"{str(k).replace('_', ' ').title()}: {v}" for k, v in val.items() if v not in (None, "")]
        return " | ".join(parts) if parts else "—"
    return str(val)


def render_key_value_grid(
    *,
    title: str,
    data: Mapping[str, Any] | None,
    icon: str = "file-text",
    badge: str | None = None,
    badge_tone: str = "primary",
    skip_keys: Sequence[str] = ("supporting_evidence",),
) -> None:
    """Render extracted structured data as clean readable SaaS cards instead of raw JSON."""
    if not data:
        return
    skip_set = set(skip_keys)
    cells: list[str] = []
    for k, v in data.items():
        if str(k) in skip_set:
            continue
        label = str(k).replace("_", " ").strip().title()
        formatted = _format_field_value(v)
        cells.append(
            f'<div class="ds-kv-item">'
            f'<div class="ds-kv-label">{escape_html(label)}</div>'
            f'<div class="ds-kv-val">{escape_html(formatted)}</div>'
            f"</div>"
        )
    if not cells:
        return
    badge_html = status_badge_html(badge, tone=badge_tone) if badge else ""
    st.markdown(
        clean_html(
            f"""
            <div class="ds-card-static" style="margin-bottom:0.85rem;">
              <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:0.5rem;">
                <div style="display:flex;align-items:center;gap:0.45rem;font-weight:700;font-size:0.95rem;">
                  {lucide_icon(icon, size=17, color="#6366F1")}
                  <span>{escape_html(title)}</span>
                </div>
                {badge_html}
              </div>
              <div class="ds-kv-grid">{"".join(cells)}</div>
            </div>
            """
        ),
        unsafe_allow_html=True,
    )

    evidence = data.get("supporting_evidence") if isinstance(data, Mapping) else None
    if isinstance(evidence, Sequence) and not isinstance(evidence, (str, bytes)) and evidence:
        with st.expander(f"Supporting Field Evidence ({len(evidence)})", expanded=False):
            for ev in evidence:
                if isinstance(ev, Mapping):
                    fname = str(ev.get("field_name") or "Field").replace("_", " ").title()
                    quote = str(ev.get("evidence_quote") or "")
                    st.markdown(f"- **{escape_html(fname)}:** `{escape_html(quote)}`")


def render_validation_results_panel(validation: Mapping[str, Any] | None) -> None:
    """Display deterministic validation results grouped clearly into Passed, Warnings/Not Checkable, and Failed."""
    if not validation:
        return

    overall = str(
        validation.get("validation_status")
        or validation.get("status")
        or "unknown"
    )
    overall_tone = {
        "consistent": "success",
        "passed": "success",
        "valid": "success",
        "warning": "warning",
        "needs_review": "warning",
        "partial": "warning",
        "inconsistent": "error",
        "failed": "error",
        "error": "error",
    }.get(overall.lower(), "neutral")

    passed_items: list[tuple[str, str]] = []
    warning_items: list[tuple[str, str]] = []
    failed_items: list[tuple[str, str]] = []

    checks = validation.get("checks")
    if isinstance(checks, Sequence) and not isinstance(checks, (str, bytes)):
        for idx, ch in enumerate(checks, start=1):
            if not isinstance(ch, Mapping):
                continue
            cname = str(ch.get("check_name") or ch.get("rule_name") or ch.get("name") or f"Check {idx}")
            cst = str(ch.get("status") or ch.get("result") or "unknown").lower()
            detail = str(ch.get("detail") or ch.get("message") or ch.get("reason") or cst.replace("_", " ").title())
            entry = (cname.replace("_", " ").title(), detail)
            if cst in {"passed", "pass", "ok", "valid", "consistent", "true"}:
                passed_items.append(entry)
            elif cst in {"failed", "fail", "error", "inconsistent", "invalid", "mismatch"}:
                failed_items.append(entry)
            else:
                warning_items.append(entry)
    elif isinstance(checks, Mapping):
        for k, v in checks.items():
            label = str(k).replace("_", " ").title()
            if isinstance(v, Mapping):
                cst = str(v.get("status") or "unknown").lower()
                detail = str(v.get("message") or v.get("detail") or cst)
            else:
                cst = str(v).lower()
                detail = str(v)
            if cst in {"passed", "pass", "ok", "true", "consistent"}:
                passed_items.append((label, detail))
            elif cst in {"failed", "fail", "error", "false", "inconsistent"}:
                failed_items.append((label, detail))
            else:
                warning_items.append((label, detail))

    for key_name, bucket in (
        ("warnings", warning_items),
        ("not_checkable", warning_items),
        ("issues", failed_items),
        ("errors", failed_items),
        ("discrepancies", failed_items),
    ):
        seq = validation.get(key_name)
        if isinstance(seq, Sequence) and not isinstance(seq, (str, bytes)):
            for item in seq:
                bucket.append((key_name.replace("_", " ").title(), str(item)))

    render_section_heading(
        "Deterministic Validation Checks",
        icon="check-circle",
        badge=f"Status: {overall.replace('_', ' ').title()}",
        badge_tone=overall_tone,
    )

    def _render_group(title: str, rows: list[tuple[str, str]], icon: str, color: str, badge_tone: str) -> None:
        if not rows:
            return
        items_html = "".join(
            f'<div class="ds-val-item">'
            f'{lucide_icon(icon, size=15, color=color)}'
            f'<div style="min-width:0;flex:1;"><strong>{escape_html(name)}:</strong> {escape_html(msg)}</div>'
            f"</div>"
            for name, msg in rows
        )
        st.markdown(
            clean_html(
                f"""
                <div class="ds-val-group">
                  <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:0.5rem;">
                    <span style="font-weight:700;font-size:0.86rem;">{escape_html(title)}</span>
                    {status_badge_html(str(len(rows)), tone=badge_tone)}
                  </div>
                  {items_html}
                </div>
                """
            ),
            unsafe_allow_html=True,
        )

    _render_group("Passed Checks", passed_items, "check-circle", "#059669", "success")
    _render_group("Warnings / Not Checkable", warning_items, "alert-triangle", "#D97706", "warning")
    _render_group("Failed Checks", failed_items, "x-circle", "#DC2626", "error")

    if not passed_items and not warning_items and not failed_items:
        render_key_value_grid(
            title="Validation Summary",
            data=validation,
            icon="check-circle",
            badge=overall.replace("_", " ").title(),
            badge_tone=overall_tone,
        )


def render_summary_showcase_card(summary_doc: Mapping[str, Any]) -> None:
    """Render completed AI Summary cleanly (title, concise summary, key info, actions, warnings, dates)."""
    if not summary_doc:
        return
    sum_status = str(summary_doc.get("summarization_status") or "unknown")
    ai_summary = summary_doc.get("ai_summary")
    if isinstance(ai_summary, Mapping) and ai_summary:
        doc_title = str(ai_summary.get("document_title") or "Generated Document Summary")
        concise = str(ai_summary.get("concise_summary") or "")
        key_info = [str(x) for x in (ai_summary.get("key_information") or []) if x]
        dates = [str(x) for x in (ai_summary.get("important_dates") or []) if x]
        warnings = [str(x) for x in (ai_summary.get("contextual_warnings") or []) if x]
        actions = [str(x) for x in (ai_summary.get("recommended_review_actions") or []) if x]

        key_list = "".join(f"<li>{escape_html(x)}</li>" for x in key_info) or "<li>No additional highlights reported.</li>"
        act_list = "".join(f"<li>{escape_html(x)}</li>" for x in actions) or "<li>Standard human verification completed.</li>"
        date_pills = "".join(status_badge_html(d, tone="accent") for d in dates)
        warn_html = "".join(f"<li>{escape_html(w)}</li>" for w in warnings)

        dates_block = (
            f'<div style="margin-top:0.85rem;">'
            f'<div style="font-size:0.75rem;font-weight:700;text-transform:uppercase;color:var(--ds-text-secondary);margin-bottom:0.35rem;">Important Dates</div>'
            f'<div style="display:flex;flex-wrap:wrap;gap:0.35rem;">{date_pills}</div></div>'
            if date_pills
            else ""
        )
        warnings_block = (
            f'<div class="ds-alert ds-alert-warning" style="margin-top:0.85rem;margin-bottom:0;">'
            f'<div style="margin-top:1px;">{lucide_icon("alert-triangle", size=17, color="#D97706")}</div>'
            f'<div><div style="font-weight:700;margin-bottom:0.2rem;">Contextual Warnings</div>'
            f'<ul style="margin:0;padding-left:1.15rem;">{warn_html}</ul></div></div>'
            if warn_html
            else ""
        )

        st.markdown(
            clean_html(
                f"""
                <div class="ds-summary-card">
                  <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:0.5rem;margin-bottom:0.65rem;">
                    <div style="display:flex;align-items:center;gap:0.5rem;">
                      {lucide_icon("sparkles", size=18, color="#6366F1")}
                      <span style="font-family:var(--ds-font-display);font-size:1.08rem;font-weight:800;">
                        {escape_html(doc_title)}
                      </span>
                    </div>
                    {status_badge_html(f"AI Summary: {sum_status.replace('_', ' ').title()}", tone="success")}
                  </div>
                  <p style="font-size:0.94rem;color:var(--ds-text-primary);line-height:1.6;margin:0 0 0.9rem;">
                    {escape_html(concise)}
                  </p>
                  <div class="ds-kv-grid">
                    <div class="ds-kv-item">
                      <div class="ds-kv-label">Key Information</div>
                      <ul style="margin:0.2rem 0 0;padding-left:1.1rem;font-size:0.85rem;line-height:1.5;">{key_list}</ul>
                    </div>
                    <div class="ds-kv-item">
                      <div class="ds-kv-label">Recommended Review Actions</div>
                      <ul style="margin:0.2rem 0 0;padding-left:1.1rem;font-size:0.85rem;line-height:1.5;">{act_list}</ul>
                    </div>
                  </div>
                  {dates_block}
                  {warnings_block}
                </div>
                """
            ),
            unsafe_allow_html=True,
        )
    else:
        reason = summary_doc.get("blocker_reason") or "Summary unavailable or awaiting authorization."
        render_error_box(
            title=f"AI Summary Unavailable ({sum_status})",
            message=f"{reason} Source facts remain visible below without fabricated prose.",
            tone="warning",
        )
        facts = summary_doc.get("source_facts")
        if isinstance(facts, Mapping) and facts:
            render_key_value_grid(
                title="Verified Source Facts (No External AI Prose)",
                data=facts,
                icon="database",
                badge="Local Grounded Facts",
                badge_tone="neutral",
            )


def render_quality_and_structural_advisories(
    *,
    ocr_quality_report: Mapping[str, Any] | None = None,
    extraction_quality_flags: Sequence[str] | None = None,
    structural_conflict_detected: bool = False,
    conflicting_evidence: Sequence[str] | None = None,
    structural_advisory_note: str | None = None,
    structural_assessment: Mapping[str, Any] | None = None,
    manual_review_recommended: bool = False,
    expander_title: str = "Technical Quality & Structural Details",
) -> None:
    """Render concise quality/structural badges, optional warning notice, and collapsed diagnostics."""
    flags_set = {str(f) for f in (extraction_quality_flags or []) if str(f).strip()}
    ocr_rep = dict(ocr_quality_report) if isinstance(ocr_quality_report, Mapping) else {}
    low_quality = bool(ocr_rep.get("low_document_quality")) or ("low_document_quality" in flags_set)
    preproc_applied = bool(ocr_rep.get("ocr_preprocessing_applied")) or ("ocr_preprocessing_applied" in flags_set)
    unreliable_ocr = bool(ocr_rep.get("potentially_unreliable_ocr")) or ("potentially_unreliable_ocr" in flags_set)
    conflicts = [str(c) for c in (conflicting_evidence or []) if str(c).strip()]
    conflict_active = bool(structural_conflict_detected or conflicts or structural_advisory_note)

    has_any_details = bool(ocr_rep or flags_set or conflict_active or structural_assessment)
    if not has_any_details:
        return

    badges: list[str] = []
    if low_quality:
        badges.append(status_badge_html("Low Document Quality", tone="warning", dot=True))
    if preproc_applied:
        badges.append(status_badge_html("OCR Preprocessing Applied", tone="accent", dot=True))
    if unreliable_ocr:
        badges.append(status_badge_html("Potentially Unreliable OCR", tone="error", dot=True))
    if conflict_active:
        badges.append(status_badge_html("Conflicting Structural Evidence", tone="warning", dot=True))
    if manual_review_recommended and (low_quality or unreliable_ocr or conflict_active):
        badges.append(status_badge_html("Manual Review Recommended", tone="warning"))

    if badges:
        st.markdown(
            f"<div style='display:flex;flex-wrap:wrap;gap:0.45rem;margin:0.35rem 0 0.55rem;'>{''.join(badges)}</div>",
            unsafe_allow_html=True,
        )

    if conflict_active:
        render_error_box(
            title="Conflicting Classification Structural Evidence",
            message=structural_advisory_note
            or "Document formatting/section cues conflict with the model prediction; manual confirmation is recommended.",
            tone="warning",
        )
    if unreliable_ocr:
        render_error_box(
            title="Potentially Unreliable Text Extraction",
            message=(
                "OCR confidence or readable text density remained low even after quality inspection. "
                "Please inspect extracted content or upload a clearer scan."
            ),
            tone="warning",
        )
    elif low_quality and not preproc_applied:
        render_error_box(
            title="Low Document Image Quality Detected",
            message="Quality checks detected scan degradation (blur, low resolution, low contrast, skew, or noise).",
            tone="warning",
        )

    if ocr_rep or conflict_active or structural_assessment:
        with st.expander(expander_title, expanded=False):
            if ocr_rep:
                st.caption(
                    f"OCR Quality Summary • Mean Confidence: {ocr_rep.get('mean_ocr_confidence', 'n/a')} • "
                    f"Image Flags: {', '.join(ocr_rep.get('image_quality_flags') or []) or 'None'} • "
                    f"Applied Preprocessing: {', '.join(ocr_rep.get('applied_operations') or []) or 'None'}"
                )
            if conflicts:
                st.caption(f"Conflicting Structural Cues: {', '.join(conflicts)}")
            details_payload: dict[str, Any] = {}
            if ocr_rep:
                details_payload["ocr_quality_report"] = ocr_rep
            if flags_set:
                details_payload["extraction_quality_flags"] = sorted(flags_set)
            if structural_assessment:
                details_payload["structural_assessment"] = dict(structural_assessment)
            if conflicts:
                details_payload["conflicting_evidence"] = conflicts
            st.json(details_payload)
