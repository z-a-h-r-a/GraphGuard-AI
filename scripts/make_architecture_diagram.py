"""Render the GraphGuard AI architecture diagram to ``images/architecture.png``.

Usage:
    python scripts/make_architecture_diagram.py

The same diagram exists in Mermaid form inside ``docs/architecture.md`` and the
README; this PNG is for slides / LinkedIn posts where Mermaid is not rendered.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from matplotlib.path import Path as MplPath

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "images" / "architecture.png"

BG = "#f6f8fb"
CARD = "#ffffff"
EDGE = "#e3e8ef"
TEXT = "#0f172a"
MUTED = "#64748b"

STAGES = [
    ("Elliptic Dataset", "203,769 tx · 234,355 edges\n166 features · 49 time steps", "#475569"),
    (
        "Data Processing",
        "download → align → impute\ntrain-period medians · temporal masks",
        "#0891b2",
    ),
    ("Graph Construction", "NetworkX DiGraph (EDA)\nPyG Data (training)", "#0891b2"),
    ("Traditional ML", "Logistic Regression\nXGBoost (no message passing)", "#d97706"),
    ("Graph Neural Networks", "GCN · GraphSAGE\ntransductive full-batch", "#7c3aed"),
    ("Model Evaluation", "PR-AUC · ROC · F1\ntime-aware test period", "#059669"),
    ("Explainability", "SHAP · linear · grad×input\n+ neighbourhood context", "#059669"),
    ("Streamlit Dashboard", "5 pages · Plotly\nCPU-only inference", "#0891b2"),
]


def box(ax, x, y, w, h, title, subtitle, color, fontsize=11):
    ax.add_patch(
        FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.012,rounding_size=0.02",
            linewidth=1.8,
            edgecolor=color,
            facecolor=CARD,
            zorder=2,
        )
    )
    ax.text(
        x + w / 2,
        y + h * 0.68,
        title,
        ha="center",
        va="center",
        color=color,
        fontsize=fontsize,
        fontweight="bold",
        zorder=3,
    )
    ax.text(
        x + w / 2,
        y + h * 0.30,
        subtitle,
        ha="center",
        va="center",
        color=MUTED,
        fontsize=8.2,
        linespacing=1.45,
        zorder=3,
    )


def arrow(ax, x0, y0, x1, y1, color="#94a3b8"):
    ax.add_patch(
        FancyArrowPatch(
            (x0, y0),
            (x1, y1),
            arrowstyle="-|>",
            mutation_scale=16,
            linewidth=1.6,
            color=color,
            zorder=1,
            shrinkA=2,
            shrinkB=2,
        )
    )


def main() -> int:
    fig, ax = plt.subplots(figsize=(14.5, 7.4), dpi=150)
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(BG)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 56)
    ax.axis("off")

    ax.text(
        50,
        53.4,
        "GraphGuard AI — System Architecture",
        ha="center",
        color=TEXT,
        fontsize=17,
        fontweight="bold",
    )
    ax.text(
        50,
        50.6,
        "Fraud detection with Graph Neural Networks vs traditional ML · "
        "Elliptic Bitcoin Transaction Dataset",
        ha="center",
        color=MUTED,
        fontsize=10,
    )

    w, h = 21.0, 12.0
    gap_x, gap_y = 4.4, 6.6
    cols, x0, y0 = 4, 3.5, 30.0

    positions = []
    for i in range(len(STAGES)):
        row, col = divmod(i, cols)
        x = x0 + col * (w + gap_x)
        y = y0 - row * (h + gap_y)
        positions.append((x, y))

    for (title, subtitle, color), (x, y) in zip(STAGES, positions):
        box(ax, x, y, w, h, title, subtitle, color)

    for i in range(len(STAGES) - 1):
        x0_, y0_ = positions[i]
        x1_, y1_ = positions[i + 1]
        if (i + 1) % cols == 0:  # end of row -> drop down and wrap to next row
            xg = x0_ + w + gap_x / 2  # gutter to the right of the row
            mid_y = (y0_ + (y1_ + h)) / 2  # halfway between the two rows
            cx1 = x1_ + w / 2
            path = MplPath(
                [
                    (x0_ + w, y0_ + h / 2),  # right edge of current box
                    (xg, y0_ + h / 2),
                    (xg, mid_y),
                    (cx1, mid_y),
                    (cx1, y1_ + h),  # top edge of next box
                ],
                [MplPath.MOVETO] + [MplPath.LINETO] * 4,
            )
            ax.add_patch(
                FancyArrowPatch(
                    path=path,
                    arrowstyle="-|>",
                    mutation_scale=16,
                    linewidth=1.6,
                    color="#94a3b8",
                    zorder=1,
                    shrinkA=0,
                    shrinkB=0,
                )
            )
        else:
            arrow(ax, x0_ + w, y0_ + h / 2, x1_, y1_ + h / 2)

    # baselines vs GNN branch marker
    bx, by = positions[3]
    gx, gy = positions[4]
    ax.text(
        bx + w / 2,
        by - 2.6,
        "tabular branch (no graph)",
        ha="center",
        color="#d97706",
        fontsize=8.5,
        style="italic",
    )
    ax.text(
        gx + w / 2,
        gy - 2.6,
        "graph branch (message passing)",
        ha="center",
        color="#7c3aed",
        fontsize=8.5,
        style="italic",
    )

    ax.text(
        50,
        1.6,
        "Artefacts: data/processed/ → outputs/models + outputs/metrics → "
        "Streamlit (cached, CPU-only, never re-trains)",
        ha="center",
        color=MUTED,
        fontsize=9,
    )

    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, facecolor=BG, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
