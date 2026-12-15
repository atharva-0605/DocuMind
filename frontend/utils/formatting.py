"""Safe formatting, escaping, highlighting, and display helpers for DocuMind."""

from __future__ import annotations

import html
from collections.abc import Mapping, Sequence
from datetime import datetime, timedelta, timezone, tzinfo
from typing import Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

try:
    _IST_TZ: tzinfo = ZoneInfo("Asia/Kolkata")
except ZoneInfoNotFoundError:  # pragma: no cover - defensive fallback if tzdata is absent
    _IST_TZ = timezone(timedelta(hours=5, minutes=30))


def escape_html(value: object) -> str:
    """Safely HTML-escape arbitrary user or backend text before rendering."""
    return html.escape("" if value is None else str(value), quote=True)


def clean_html(raw_html: str) -> str:
    """Strip line-leading indentation so Streamlit's CommonMark parser never emits <pre><code> blocks."""
    return "\n".join(line.lstrip() for line in raw_html.splitlines() if line.strip())


def format_bytes(num_bytes: int | float | None) -> str:
    """Format byte sizes cleanly for upload and document previews."""
    if num_bytes is None or num_bytes < 0:
        return "0 B"
    val = float(num_bytes)
    for unit in ("B", "KB", "MB", "GB"):
        if val < 1024.0 or unit == "GB":
            return f"{val:.1f} {unit}" if unit != "B" else f"{int(val)} B"
        val /= 1024.0
    return f"{val:.1f} GB"


def _parse_utc_datetime(raw_ts: str) -> datetime | None:
    """Parse ISO-8601 or formatted UTC timestamps into a timezone-aware UTC datetime."""
    cleaned = raw_ts.strip()
    if not cleaned:
        return None
    if cleaned.endswith(" UTC"):
        cleaned_no_tz = cleaned[:-4].strip()
        for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M"):
            try:
                return datetime.strptime(cleaned_no_tz, fmt).replace(tzinfo=timezone.utc)
            except ValueError:
                continue
    try:
        dt = datetime.fromisoformat(cleaned.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt
    except ValueError:
        return None


def format_timestamp(raw_iso: str | None) -> str:
    """Format ISO-8601 timestamps cleanly for metadata cards."""
    if not raw_iso:
        return "Not recorded"
    dt = _parse_utc_datetime(str(raw_iso))
    if dt is None:
        return str(raw_iso)
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")


def format_ist_timestamp(raw_ts: str | None, *, include_seconds: bool = False) -> str:
    """Convert backend UTC or ISO-8601 timestamps cleanly to IST (Asia/Kolkata) for display."""
    if not raw_ts:
        return "Not recorded"
    dt = _parse_utc_datetime(str(raw_ts))
    if dt is None:
        return str(raw_ts)
    ist_dt = dt.astimezone(_IST_TZ)
    fmt = "%d %b %Y, %I:%M:%S %p IST" if include_seconds else "%d %b %Y, %I:%M %p IST"
    return ist_dt.strftime(fmt)


def truncate_text(text: str, *, max_chars: int = 180) -> str:
    """Truncate display snippets cleanly without breaking layout cards."""
    cleaned = " ".join((text or "").split())
    if len(cleaned) <= max_chars:
        return cleaned
    return cleaned[: max(0, max_chars - 3)].rstrip() + "..."


def build_highlighted_pii_html(
    text: str,
    entities: Sequence[Mapping[str, Any]],
    *,
    use_masked_offsets: bool = False,
) -> str:
    """Render escaped text with safe inline entity highlights using verified backend offsets."""
    if not text:
        return "<div class='ds-card' style='color:var(--ds-text-muted);font-size:0.84rem;'>No text provided.</div>"

    start_key = "masked_start" if use_masked_offsets else "original_start"
    end_key = "masked_end" if use_masked_offsets else "original_end"

    spans: list[tuple[int, int, str, bool]] = []
    n = len(text)
    for item in entities:
        s_val = item.get(start_key, item.get("start"))
        e_val = item.get(end_key, item.get("end"))
        if s_val is None or e_val is None:
            continue
        s = int(s_val)
        e = int(e_val)
        if 0 <= s < e <= n:
            lbl = str(item.get("subtype") or item.get("label") or "PII")
            rev = bool(item.get("review_required", False))
            spans.append((s, e, lbl, rev))

    spans.sort(key=lambda t: (t[0], -(t[1] - t[0])))

    out: list[str] = []
    cursor = 0
    for s, e, lbl, rev in spans:
        if s < cursor:
            continue
        if s > cursor:
            out.append(escape_html(text[cursor:s]).replace("\n", "<br>"))
        bg = "rgba(245,158,11,0.22)" if rev else "rgba(99,102,241,0.16)"
        border = "#D97706" if rev else "#6366F1"
        badge_fg = "#B45309" if rev else "#4338CA"
        seg = escape_html(text[s:e]).replace("\n", "<br>")
        tag = escape_html(lbl)
        out.append(
            f"<mark style='background:{bg};border-bottom:2px solid {border};border-radius:5px;padding:1px 4px;font-weight:600;'>"
            f"{seg}"
            f"<sup style='font-size:0.66rem;color:{badge_fg};margin-left:3px;font-weight:700;'>[{tag}]</sup>"
            f"</mark>"
        )
        cursor = e

    if cursor < n:
        out.append(escape_html(text[cursor:]).replace("\n", "<br>"))

    body = "".join(out)
    return (
        "<div class='ds-card' style='font-family:var(--ds-font-sans);font-size:0.86rem;"
        f"line-height:1.68;max-height:300px;overflow-y:auto;word-break:break-word;'>{body}</div>"
    )
