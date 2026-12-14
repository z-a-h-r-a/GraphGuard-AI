"""Light fintech theme: CSS + Plotly layout defaults for GraphGuard AI."""

from __future__ import annotations

import plotly.graph_objects as go

PAGE_CONFIG = {
    "page_title": "GraphGuard AI - Intelligent Fraud Detection Platform",
    "page_icon": "\U0001f6e1",
    "layout": "wide",
    "initial_sidebar_state": "expanded",
}

# Palette (light)
BG = "#f6f8fb"
PANEL = "#ffffff"
BORDER = "#e3e8ef"
TEXT = "#0f172a"
MUTED = "#64748b"
CYAN = "#0891b2"
BLUE = "#2563eb"
RED = "#e11d48"
AMBER = "#d97706"
GREEN = "#059669"
VIOLET = "#7c3aed"

CLASS_COLORS = {"illicit": RED, "licit": CYAN, "unknown": "#94a3b8"}
MODEL_COLORS = {
    "logistic_regression": MUTED,
    "xgboost": AMBER,
    "gcn": VIOLET,
    "graphsage": CYAN,
}

CUSTOM_CSS = f"""
<style>
  .stApp {{
    background: {BG};
    color: {TEXT};
  }}
  [data-testid="stHeader"] {{
    background: rgba(246, 248, 251, 0.85);
  }}
  [data-testid="stSidebar"] {{
    background: {PANEL};
    border-right: 1px solid {BORDER};
  }}
  h1, h2, h3 {{
    color: {TEXT} !important;
    font-family: 'Segoe UI', system-ui, sans-serif;
    letter-spacing: -0.01em;
  }}
  p, li, label, .stMarkdown {{
    color: {TEXT};
  }}
  div[data-testid="stMetric"] {{
    background: {PANEL};
    border: 1px solid {BORDER};
    border-radius: 12px;
    padding: 16px 18px;
  }}
  div[data-testid="stMetric"] label {{
    color: {MUTED};
    font-size: 0.82rem;
    text-transform: uppercase;
    letter-spacing: 0.06em;
  }}
  div[data-testid="stMetricValue"] {{
    color: {TEXT};
    font-weight: 700;
  }}
  .gg-card {{
    background: {PANEL};
    border: 1px solid {BORDER};
    border-radius: 12px;
    padding: 18px 20px;
    margin-bottom: 8px;
    box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
  }}
  .gg-kpi-title {{
    color: {MUTED};
    font-size: 0.78rem;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    margin-bottom: 6px;
  }}
  .gg-kpi-value {{
    color: {TEXT};
    font-size: 1.7rem;
    font-weight: 700;
    line-height: 1.1;
  }}
  .gg-kpi-sub {{
    color: {MUTED};
    font-size: 0.8rem;
    margin-top: 4px;
  }}
  .gg-badge {{
    display: inline-block;
    padding: 3px 10px;
    border-radius: 999px;
    font-size: 0.75rem;
    font-weight: 600;
    border: 1px solid {BORDER};
    background: rgba(8, 145, 178, 0.10);
    color: {CYAN};
    margin-right: 6px;
  }}
  .gg-warn {{
    background: rgba(217, 119, 6, 0.10);
    border: 1px solid rgba(217, 119, 6, 0.35);
    color: #b45309;
    padding: 12px 16px;
    border-radius: 10px;
    font-size: 0.9rem;
  }}
  .gg-error {{
    background: rgba(225, 29, 72, 0.08);
    border: 1px solid rgba(225, 29, 72, 0.30);
    color: #be123c;
    padding: 12px 16px;
    border-radius: 10px;
    font-size: 0.9rem;
  }}
  .gg-note {{
    background: rgba(37, 99, 235, 0.07);
    border: 1px solid rgba(37, 99, 235, 0.25);
    color: #1d4ed8;
    padding: 12px 16px;
    border-radius: 10px;
    font-size: 0.88rem;
  }}
  section[data-testid="stSidebar"] div[data-testid="stMarkdownContainer"] p {{
    color: {MUTED};
  }}
  code {{
    color: #0e7490;
    background: rgba(8, 145, 178, 0.10);
    padding: 1px 5px;
    border-radius: 4px;
  }}
  .stButton > button {{
    background: linear-gradient(135deg, {BLUE}, {CYAN});
    color: #ffffff;
    border: none;
    border-radius: 8px;
    font-weight: 600;
  }}
  hr {{ border-color: {BORDER}; }}
</style>
"""


def inject_theme() -> None:
    import streamlit as st

    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


def base_layout(fig: go.Figure, height: int = 420) -> go.Figure:
    """Apply the shared light layout to a Plotly figure."""
    fig.update_layout(
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(255,255,255,0.7)",
        font=dict(color=TEXT, size=12),
        margin=dict(l=20, r=20, t=45, b=20),
        legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(color=TEXT)),
        xaxis=dict(gridcolor=BORDER, zerolinecolor=BORDER),
        yaxis=dict(gridcolor=BORDER, zerolinecolor=BORDER),
        hoverlabel=dict(bgcolor=PANEL, font=dict(color=TEXT), bordercolor=BORDER),
    )
    return fig
