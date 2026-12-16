"""
Shared UI helpers: theme CSS and reusable components for all pages.

Keeps the visual language consistent — one accent color, one spacing
scale, one way to render empty states, score bars, and info cards.
"""

import html

import pandas as pd
import streamlit as st

# Academic indigo accent used across the app.
ACCENT = "#4F46E5"
ACCENT_SOFT = "#EEF2FF"
INK = "#1F2937"
MUTED = "#6B7280"
BORDER = "#E5E7EB"
SUCCESS = "#059669"
WARNING = "#D97706"
DANGER = "#DC2626"

THEME_CSS = f"""
<style>
    .block-container {{
        padding-top: 2rem;
        padding-bottom: 3rem;
        max-width: 1200px;
    }}
    h1 {{ color: {INK}; font-weight: 700; letter-spacing: -0.02em; }}
    h2, h3 {{ color: {INK}; font-weight: 600; }}
    .pc-subtitle {{ color: {MUTED}; font-size: 0.95rem; margin-top: -0.5rem; }}

    /* KPI cards */
    .kpi-card {{
        background: #FFFFFF;
        border: 1px solid {BORDER};
        border-radius: 12px;
        padding: 1rem 1.25rem;
        box-shadow: 0 1px 2px rgba(16, 24, 40, 0.04);
    }}
    .kpi-label {{
        font-size: 0.78rem; text-transform: uppercase; letter-spacing: 0.06em;
        color: {MUTED}; font-weight: 600;
    }}
    .kpi-value {{
        font-size: 1.6rem; font-weight: 700; color: {INK}; line-height: 1.2;
    }}
    .kpi-hint {{ font-size: 0.8rem; color: {MUTED}; }}

    /* Recommendation / info card */
    .rec-card {{
        background: #FFFFFF;
        border: 1px solid {BORDER};
        border-left: 4px solid {ACCENT};
        border-radius: 10px;
        padding: 0.9rem 1.1rem;
        margin-bottom: 0.6rem;
    }}
    .rec-title {{ font-weight: 650; color: {INK}; font-size: 1rem; }}
    .rec-meta {{ color: {MUTED}; font-size: 0.82rem; }}
    .score-pill {{
        display: inline-block; background: {ACCENT_SOFT}; color: {ACCENT};
        font-weight: 700; border-radius: 999px; padding: 0.15rem 0.7rem;
        font-size: 0.85rem;
    }}

    /* Algorithm chips */
    .algo-chip {{
        display: inline-block; background: #F3F4F6; color: {INK};
        border: 1px solid {BORDER}; border-radius: 6px;
        padding: 0.1rem 0.5rem; font-size: 0.75rem; font-weight: 600;
        margin: 0.1rem 0.15rem 0.1rem 0;
    }}

    .section-label {{
        font-size: 0.78rem; text-transform: uppercase; letter-spacing: 0.07em;
        color: {MUTED}; font-weight: 700; margin-bottom: 0.4rem;
    }}
    .empty-state {{
        border: 1px dashed {BORDER}; border-radius: 12px;
        padding: 2rem 1rem; text-align: center; color: {MUTED};
        background: #FAFAFA;
    }}
    .status-dot {{ display: inline-block; width: 9px; height: 9px;
        border-radius: 50%; margin-right: 6px; }}
</style>
"""


def inject_theme() -> None:
    """Apply the design system. Call once per page."""
    st.markdown(THEME_CSS, unsafe_allow_html=True)


def page_header(title: str, subtitle: str | None = None) -> None:
    st.title(title)
    if subtitle:
        st.markdown(
            f'<div class="pc-subtitle">{html.escape(subtitle)}</div>',
            unsafe_allow_html=True,
        )


def section_label(text: str) -> None:
    st.markdown(
        f'<div class="section-label">{html.escape(text)}</div>',
        unsafe_allow_html=True,
    )


def kpi_cards(items: list[tuple[str, str, str]]) -> None:
    """Render a row of KPI cards.

    items: list of (label, value, hint).
    """
    cols = st.columns(len(items))
    for col, (label, value, hint) in zip(cols, items):
        with col:
            st.markdown(
                f"""
                <div class="kpi-card">
                    <div class="kpi-label">{html.escape(label)}</div>
                    <div class="kpi-value">{html.escape(str(value))}</div>
                    <div class="kpi-hint">{html.escape(hint)}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )


def empty_state(message: str, icon: str = "ℹ️") -> None:
    st.markdown(
        f'<div class="empty-state">{icon} &nbsp; {html.escape(message)}</div>',
        unsafe_allow_html=True,
    )


def score_pill(score: float, max_score: float = 100.0) -> str:
    """HTML pill showing a score; color shifts red→amber→green."""
    pct = max(0.0, min(1.0, score / max_score))
    if pct >= 0.7:
        color, bg = SUCCESS, "#ECFDF5"
    elif pct >= 0.45:
        color, bg = WARNING, "#FFFBEB"
    else:
        color, bg = DANGER, "#FEF2F2"
    return (
        f'<span style="display:inline-block;background:{bg};color:{color};'
        f'font-weight:700;border-radius:999px;padding:0.15rem 0.7rem;'
        f'font-size:0.85rem;">{score:.1f}</span>'
    )


def info_card(html_body: str) -> None:
    st.markdown(
        f'<div class="rec-card">{html_body}</div>', unsafe_allow_html=True
    )


def chip_list(items: list[str]) -> str:
    """Render small neutral chips (interests, categories, ...)."""
    return " ".join(
        f'<span class="algo-chip">{html.escape(str(i))}</span>' for i in items
    )


def parse_algorithm_list(raw: object) -> list[str]:
    """Split a hybrid `contributing_algorithms` cell into algorithm names.

    The hybrid engine stores this as a '+'-joined string
    (e.g. "collaborative_filtering+profile_matching"); tolerate list-like
    or bracketed representations too.
    """
    import re

    if raw is None:
        return []
    if isinstance(raw, (list, tuple, set)):
        return [str(x).strip() for x in raw if str(x).strip()]
    text = str(raw).strip().strip("[]()")
    if not text:
        return []
    return [p.strip().strip("'\"") for p in re.split(r"[+,]", text) if p.strip()]


def format_grade_badge(passed: bool) -> str:
    if passed:
        return f'<span style="color:{SUCCESS};font-weight:600;">Passed</span>'
    return f'<span style="color:{DANGER};font-weight:600;">Failed</span>'


def dataframe_with_index_hidden(df: pd.DataFrame, **kwargs) -> None:
    """st.dataframe that never shows the pandas index."""
    st.dataframe(df.reset_index(drop=True), **kwargs)
