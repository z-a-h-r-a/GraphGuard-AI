"""Reusable UI building blocks (KPI cards, section headers, status pills)."""

from __future__ import annotations

import streamlit as st

from app.utils.theme import AMBER, CYAN, GREEN, MUTED, RED


def kpi_card(title: str, value: str, sub: str = "") -> None:
    """Single KPI tile rendered as styled HTML."""
    sub_html = f'<div class="gg-kpi-sub">{sub}</div>' if sub else ""
    st.markdown(
        f"""
        <div class="gg-card">
          <div class="gg-kpi-title">{title}</div>
          <div class="gg-kpi-value">{value}</div>
          {sub_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def kpi_row(items: list[tuple[str, str, str]], columns: int = 4) -> None:
    """Render a row of KPI cards."""
    cols = st.columns(columns)
    for i, (title, value, sub) in enumerate(items):
        with cols[i % columns]:
            kpi_card(title, value, sub)


def section_title(title: str, caption: str = "") -> None:
    st.markdown(f"### {title}")
    if caption:
        st.markdown(
            f"<span style='color:{MUTED};font-size:0.86rem'>{caption}</span>",
            unsafe_allow_html=True,
        )


def badge(text: str, color: str = CYAN) -> None:
    st.markdown(
        f"<span class='gg-badge' style='color:{color};border-color:{color}40;"
        f"background:{color}14'>{text}</span>",
        unsafe_allow_html=True,
    )


def info_box(text: str) -> None:
    st.markdown(f"<div class='gg-note'>{text}</div>", unsafe_allow_html=True)


def warn_box(text: str) -> None:
    st.markdown(f"<div class='gg-warn'>{text}</div>", unsafe_allow_html=True)


def error_box(text: str) -> None:
    st.markdown(f"<div class='gg-error'>{text}</div>", unsafe_allow_html=True)


def risk_color(band: str) -> str:
    if band.startswith("High"):
        return RED
    if band.startswith("Medium"):
        return AMBER
    return GREEN
