"""Plotly chart builders shared by the Streamlit pages.

Every function returns a ``plotly.graph_objects.Figure`` already styled with
the GraphGuard light theme. Numbers always come from processed data / metrics
artefacts - nothing is hard-coded.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import plotly.graph_objects as go

from app.utils.theme import (
    AMBER,
    BLUE,
    CLASS_COLORS,
    CYAN,
    GREEN,
    MODEL_COLORS,
    MUTED,
    RED,
    TEXT,
    VIOLET,
    base_layout,
)

PLOTLY_TEMPLATE = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(255,255,255,0.7)",
    font=dict(color=TEXT),
)


# ----------------------------------------------------------------------
# dataset charts
# ----------------------------------------------------------------------
def class_distribution_chart(counts: dict[str, int]) -> go.Figure:
    labels = ["illicit", "licit", "unknown"]
    values = [counts.get(k, 0) for k in labels]
    total = sum(values) or 1
    fig = go.Figure(
        go.Bar(
            x=labels,
            y=values,
            marker_color=[CLASS_COLORS[k] for k in labels],
            text=[f"{v:,}<br>({v / total:.1%})" for v in values],
            textposition="outside",
            textfont=dict(color=TEXT),
        )
    )
    fig.update_layout(
        title="Class distribution (all transactions)",
        yaxis_title="Transactions",
        showlegend=False,
    )
    return base_layout(fig, 380)


def temporal_chart(temporal: dict[str, np.ndarray]) -> go.Figure:
    steps = temporal["time_step"]
    fig = go.Figure()
    for key in ("unknown", "licit", "illicit"):
        fig.add_trace(
            go.Bar(
                x=steps,
                y=temporal[key],
                name=key,
                marker_color=CLASS_COLORS[key],
            )
        )
    fig.update_layout(
        barmode="stack",
        title="Transactions per time step by class",
        xaxis_title="Time step (≈2 weeks each)",
        yaxis_title="Transactions",
        legend_title="Class",
    )
    return base_layout(fig, 420)


def labelled_ratio_chart(temporal: dict[str, np.ndarray]) -> go.Figure:
    total = temporal["illicit"] + temporal["licit"] + temporal["unknown"]
    labelled = temporal["illicit"] + temporal["licit"]
    ratio = np.divide(labelled, total, out=np.zeros_like(labelled, dtype=float), where=total > 0)
    fig = go.Figure(
        go.Scatter(
            x=temporal["time_step"],
            y=ratio,
            mode="lines+markers",
            line=dict(color=CYAN, width=2),
            fill="tozeroy",
            fillcolor="rgba(8,145,178,0.12)",
            name="labelled share",
        )
    )
    fig.update_layout(
        title="Share of labelled transactions per time step",
        xaxis_title="Time step",
        yaxis_title="Labelled share",
        yaxis=dict(range=[0, 1.05]),
    )
    return base_layout(fig, 340)


# ----------------------------------------------------------------------
# model charts
# ----------------------------------------------------------------------
def model_comparison_chart(table) -> go.Figure:
    if table is None or len(table) == 0:
        return go.Figure()
    metrics = ["pr_auc", "roc_auc", "f1", "precision", "recall"]
    fig = go.Figure()
    for metric in metrics:
        fig.add_trace(
            go.Bar(
                x=table["model"],
                y=table[metric],
                name=metric,
            )
        )
    fig.update_layout(
        barmode="group",
        title="Model performance comparison (test period)",
        yaxis=dict(range=[0, 1.05], title="score"),
        legend_title="Metric",
    )
    return base_layout(fig, 440)


def timing_chart(table) -> go.Figure:
    if table is None or len(table) == 0:
        return go.Figure()
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=table["model"],
            y=table["train_time_s"],
            name="training time (s)",
            marker_color=BLUE,
        )
    )
    fig.add_trace(
        go.Bar(
            x=table["model"],
            # stored as seconds per 1k; plotted in milliseconds
            y=[float(v) * 1000 for v in table["inference_time_s_per_1k"]],
            name="inference time per 1k nodes (ms)",
            marker_color=CYAN,
        )
    )
    fig.update_layout(
        barmode="group",
        title="Computational cost (CPU)",
        yaxis_title="seconds / ms",
    )
    return base_layout(fig, 380)


def _roc_pr_traces(results: dict[str, dict[str, Any]], kind: str) -> go.Figure:
    from sklearn.metrics import (
        average_precision_score,
        precision_recall_curve,
        roc_auc_score,
        roc_curve,
    )

    fig = go.Figure()
    for name, payload in sorted(results.items()):
        if "y_true" not in payload or "y_prob" not in payload:
            continue
        y_true = np.asarray(payload["y_true"])
        y_prob = np.asarray(payload["y_prob"])
        color = MODEL_COLORS.get(name, MUTED)
        if kind == "roc":
            fpr, tpr, _ = roc_curve(y_true, y_prob)
            auc = roc_auc_score(y_true, y_prob)
            fig.add_trace(
                go.Scatter(
                    x=fpr, y=tpr, name=f"{name} (AUC={auc:.3f})", line=dict(color=color, width=2)
                )
            )
        else:
            precision, recall, _ = precision_recall_curve(y_true, y_prob)
            ap = average_precision_score(y_true, y_prob)
            fig.add_trace(
                go.Scatter(
                    x=recall,
                    y=precision,
                    name=f"{name} (AP={ap:.3f})",
                    line=dict(color=color, width=2),
                )
            )
    if kind == "roc":
        fig.add_trace(
            go.Scatter(
                x=[0, 1],
                y=[0, 1],
                mode="lines",
                name="chance",
                line=dict(color=MUTED, dash="dot", width=1),
            )
        )
        fig.update_layout(title="ROC curves (test period)", xaxis_title="FPR", yaxis_title="TPR")
    else:
        fig.update_layout(
            title="Precision-recall curves (test period)",
            xaxis_title="Recall",
            yaxis_title="Precision",
            yaxis=dict(range=[0, 1.05]),
        )
    return base_layout(fig, 430)


def roc_chart(results: dict[str, dict[str, Any]]) -> go.Figure:
    return _roc_pr_traces(results, "roc")


def pr_chart(results: dict[str, dict[str, Any]]) -> go.Figure:
    return _roc_pr_traces(results, "pr")


def confusion_heatmap(payload: dict[str, Any], title: str) -> go.Figure:
    cm = payload["metrics"]["confusion_matrix"]
    matrix = [[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]]
    fig = go.Figure(
        go.Heatmap(
            z=matrix,
            x=["pred licit", "pred illicit"],
            y=["true licit", "true illicit"],
            colorscale=[[0, "#eff6ff"], [1, "#60a5fa"]],
            text=[[f"{v:,}" for v in row] for row in matrix],
            texttemplate="%{text}",
            textfont={"color": TEXT},
            showscale=False,
        )
    )
    fig.update_layout(title=title)
    return base_layout(fig, 330)


def training_curves_chart(history: dict[str, list], title: str) -> go.Figure:
    epochs = list(range(1, len(history.get("train_loss", [])) + 1))
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=epochs,
            y=history.get("train_loss", []),
            name="train loss",
            line=dict(color=CYAN, width=2),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=epochs,
            y=history.get("val_loss", []),
            name="val loss",
            line=dict(color=AMBER, width=2, dash="dash"),
        )
    )
    if "val_pr_auc" in history:
        fig.add_trace(
            go.Scatter(
                x=epochs,
                y=history.get("val_pr_auc", []),
                name="val PR-AUC",
                line=dict(color=VIOLET, width=2),
            )
        )
    fig.update_layout(title=title, xaxis_title="Epoch", yaxis_title="loss / PR-AUC")
    return base_layout(fig, 380)


# ----------------------------------------------------------------------
# graph charts
# ----------------------------------------------------------------------
def network_chart(neighborhood: dict[str, Any]) -> go.Figure:
    """Render a sampled local subgraph with Plotly scatter + traces."""
    nodes = neighborhood["nodes"]
    edges = neighborhood["edges"]
    if not nodes:
        return go.Figure()

    ids = [n["id"] for n in nodes]
    # deterministic layout: center in middle, neighbours on a ring
    center = neighborhood["center"]
    pos: dict[int, tuple[float, float]] = {}
    others = [n for n in ids if n != center]
    radius = 1.0
    for i, n in enumerate(others):
        angle = 2 * np.pi * i / max(len(others), 1)
        pos[n] = (radius * np.cos(angle), radius * np.sin(angle))
    pos[center] = (0.0, 0.0)

    edge_traces = []
    for e in edges:
        x0, y0 = pos[e["source"]]
        x1, y1 = pos[e["target"]]
        edge_traces.append(
            go.Scatter(
                x=[x0, x1, None],
                y=[y0, y1, None],
                mode="lines",
                line=dict(color="#cbd5e1", width=1),
                hoverinfo="none",
                showlegend=False,
            )
        )

    by_label: dict[str, list] = {"illicit": [], "licit": [], "unknown": []}
    for n in nodes:
        by_label.setdefault(n["label_name"], []).append(n)

    node_traces = []
    for label, group in by_label.items():
        if not group:
            continue
        node_traces.append(
            go.Scatter(
                x=[pos[g["id"]][0] for g in group],
                y=[pos[g["id"]][1] for g in group],
                mode="markers",
                name=label,
                marker=dict(
                    size=[26 if g["is_center"] else 14 for g in group],
                    color=CLASS_COLORS.get(label, MUTED),
                    line=dict(color="#ffffff", width=1.5),
                ),
                text=[
                    f"tx {g['tx_id']}<br>node {g['id']}<br>t={g['time_step']}"
                    f"<br>degree {g['degree']}"
                    + (
                        f"<br>fraud prob {g['fraud_probability']:.3f}"
                        if g.get("fraud_probability") is not None
                        else ""
                    )
                    for g in group
                ],
                hoverinfo="text",
            )
        )

    fig = go.Figure(data=edge_traces + node_traces)
    fig.update_layout(
        title=f"Local subgraph - {len(nodes)} nodes, {len(edges)} edges",
        xaxis=dict(visible=False),
        yaxis=dict(visible=False),
        legend_title="Class",
    )
    return base_layout(fig, 520)


def probability_gauge(probability: float, band: str) -> go.Figure:
    color = RED if band.startswith("High") else (AMBER if band.startswith("Medium") else GREEN)
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=probability * 100,
            number={"suffix": "%", "font": {"color": TEXT, "size": 30}},
            title={"text": "Fraud risk score", "font": {"color": MUTED, "size": 14}},
            gauge={
                "axis": {"range": [0, 100], "tickcolor": MUTED},
                "bar": {"color": color},
                "bgcolor": "rgba(0,0,0,0)",
                "steps": [
                    {"range": [0, 30], "color": "rgba(5,150,105,0.15)"},
                    {"range": [30, 60], "color": "rgba(217,119,6,0.15)"},
                    {"range": [60, 100], "color": "rgba(225,29,72,0.18)"},
                ],
            },
        )
    )
    return base_layout(fig, 260)


def feature_contribution_chart(top_features: list[dict], title: str) -> go.Figure:
    names = [f["feature"] for f in reversed(top_features)]
    values = [f["contribution"] for f in reversed(top_features)]
    colors = [CYAN if v >= 0 else RED for v in values]
    fig = go.Figure(
        go.Bar(
            x=values,
            y=names,
            orientation="h",
            marker_color=colors,
            hovertemplate="%{y}: %{x:.4f}<extra></extra>",
        )
    )
    fig.update_layout(
        title=title,
        xaxis_title="contribution to fraud score",
        yaxis=dict(title=""),
    )
    return base_layout(fig, 400)


def degree_histogram(degrees: np.ndarray, title: str) -> go.Figure:
    uniq, cnt = np.unique(degrees, return_counts=True)
    fig = go.Figure(go.Scatter(x=uniq, y=cnt, mode="markers", marker=dict(color=CYAN, size=5)))
    fig.update_layout(
        title=title,
        xaxis=dict(type="log", title="degree"),
        yaxis=dict(type="log", title="nodes"),
    )
    return base_layout(fig, 340)


def load_figure_report_paths() -> list[str]:
    """Pre-rendered PNG figures (generated by `make explore`)."""
    from src.config import FIGURES_DIR

    return sorted(str(p) for p in FIGURES_DIR.glob("*.png"))
