"""Static visualizations (matplotlib) saved to ``outputs/figures/``."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np

from src.config import FIGURES_DIR, PROCESSED_DIR
from src.data.graph_builder import (
    LABEL_COLORS,
    build_networkx_graph,
    degree_distribution,
    neighborhood,
)
from src.graph import analysis

STYLE = {
    "figure.facecolor": "#0b1220",
    "axes.facecolor": "#0f172a",
    "axes.edgecolor": "#334155",
    "axes.labelcolor": "#e2e8f0",
    "text.color": "#e2e8f0",
    "xtick.color": "#94a3b8",
    "ytick.color": "#94a3b8",
    "axes.grid": True,
    "grid.color": "#1e293b",
    "grid.alpha": 0.6,
    "font.size": 10,
    "figure.dpi": 130,
}


def _save(fig: plt.Figure, name: str, out_dir: Path = FIGURES_DIR) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / name
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    return path


def plot_class_distribution(out_dir: Path = FIGURES_DIR) -> Path:
    frame = analysis.class_distribution()
    fig, ax = plt.subplots(figsize=(7, 4.5))
    colors = [LABEL_COLORS[c] for c in frame["class"]]
    bars = ax.bar(frame["class"], frame["count"], color=colors, width=0.6)
    for bar, count, share in zip(bars, frame["count"], frame["share"]):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f"{count:,}\n({share:.1%})",
            ha="center",
            va="bottom",
            fontsize=9,
        )
    ax.set_title("Transaction class distribution (measured)")
    ax.set_ylabel("Transactions")
    return _save(fig, "class_distribution.png", out_dir)


def plot_temporal_distribution(out_dir: Path = FIGURES_DIR) -> Path:
    counts = analysis.temporal_distribution()
    pivot = counts.pivot(index="time_step", columns="class_name", values="count")
    pivot = pivot.fillna(0)
    fig, ax = plt.subplots(figsize=(11, 4.8))
    bottom = np.zeros(len(pivot))
    for cls in ("unknown", "licit", "illicit"):
        if cls not in pivot:
            continue
        values = pivot[cls].to_numpy()
        ax.bar(pivot.index, values, bottom=bottom, label=cls, color=LABEL_COLORS[cls])
        bottom += values
    ax.set_xlabel("Time step")
    ax.set_ylabel("Transactions")
    ax.set_title("Transactions per time step by class")
    ax.legend(frameon=False)
    return _save(fig, "temporal_distribution.png", out_dir)


def plot_degree_distribution(graph: nx.DiGraph | None = None, out_dir: Path = FIGURES_DIR) -> Path:
    if graph is None:
        graph = build_networkx_graph(edge_set="horizon")
    degrees = degree_distribution(graph)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for ax, key, color in zip(axes, ("in", "out"), ("#22d3ee", "#818cf8")):
        values = degrees[key]
        uniq, cnt = np.unique(values, return_counts=True)
        ax.loglog(uniq, cnt, "o", markersize=4, color=color, alpha=0.8)
        ax.set_xlabel(f"{key}-degree")
        ax.set_ylabel("Number of nodes")
        ax.set_title(f"{key}-degree distribution (log-log)")
    return _save(fig, "degree_distribution.png", out_dir)


def plot_graph_overview(max_nodes: int = 300, seed: int = 42, out_dir: Path = FIGURES_DIR) -> Path:
    """Draw a sampled subgraph of the transaction network."""
    graph = build_networkx_graph(edge_set="horizon")
    rng = np.random.default_rng(seed)
    # prefer high-degree nodes so the sample is visually informative
    degrees = np.array([d for _, d in graph.degree()])
    top = np.argsort(degrees)[-max_nodes // 2 :]
    rest = np.setdiff1d(np.arange(graph.number_of_nodes()), top)
    sample = set(top.tolist()) | set(
        rng.choice(rest, size=max_nodes - len(top), replace=False).tolist()
    )
    sub = graph.subgraph(sample)

    pos = nx.spring_layout(sub, k=0.35, iterations=60, seed=seed)
    fig, ax = plt.subplots(figsize=(11, 8))
    colors = [LABEL_COLORS[graph.nodes[n]["label_name"]] for n in sub.nodes()]
    nx.draw_networkx_nodes(sub, pos, node_size=60, node_color=colors, alpha=0.9, ax=ax)
    nx.draw_networkx_edges(
        sub, pos, alpha=0.25, arrows=False, edge_color="#475569", width=0.5, ax=ax
    )
    ax.set_title(
        f"Sampled transaction network ({sub.number_of_nodes()} nodes, "
        f"{sub.number_of_edges()} edges)"
    )
    ax.axis("off")
    return _save(fig, "graph_overview.png", out_dir)


def plot_neighborhood(
    graph: nx.DiGraph, node: int, out_dir: Path = FIGURES_DIR, hops: int = 2
) -> Path:
    """Visualize the local neighborhood of a single transaction."""
    nodes = neighborhood(graph, node, hops=hops, max_nodes=120)
    sub = graph.subgraph(nodes)
    pos = nx.spring_layout(sub, k=0.6, iterations=80, seed=7)
    fig, ax = plt.subplots(figsize=(9, 7))
    colors = [
        "#f43f5e" if n == node else LABEL_COLORS[graph.nodes[n]["label_name"]] for n in sub.nodes()
    ]
    sizes = [220 if n == node else 70 for n in sub.nodes()]
    nx.draw_networkx_nodes(sub, pos, node_size=sizes, node_color=colors, ax=ax)
    nx.draw_networkx_edges(
        sub, pos, alpha=0.4, arrows=True, arrowsize=10, edge_color="#64748b", ax=ax
    )
    ax.set_title(f"Neighborhood of transaction node {node} ({len(nodes)} nodes)")
    ax.axis("off")
    return _save(fig, f"neighborhood_node_{node}.png", out_dir)


def plot_graph_across_time(
    time_steps: list[int] | None = None, out_dir: Path = FIGURES_DIR
) -> Path:
    """Small-multiple view of sampled subgraphs at selected time steps."""
    labels = np.load(Path(PROCESSED_DIR) / "node_labels.npy")
    time_array = np.load(Path(PROCESSED_DIR) / "time_steps.npy")
    edge_index = np.load(Path(PROCESSED_DIR) / "edge_index_horizon.npy")
    if time_steps is None:
        available = np.unique(time_array)
        picks = np.linspace(0, len(available) - 1, 4).astype(int)
        time_steps = [int(available[i]) for i in picks]

    fig, axes = plt.subplots(1, len(time_steps), figsize=(4 * len(time_steps), 4))
    if len(time_steps) == 1:
        axes = [axes]
    for ax, step in zip(axes, time_steps):
        mask = time_array == step
        idx = np.where(mask)[0]
        if len(idx) == 0:
            ax.set_title(f"t = {step} (empty)")
            continue
        keep = np.isin(edge_index[0], idx) & np.isin(edge_index[1], idx)
        sub = nx.DiGraph()
        sub.add_nodes_from(idx.tolist())
        sub.add_edges_from(zip(edge_index[0][keep].tolist(), edge_index[1][keep].tolist()))
        pos = nx.spring_layout(sub, k=0.4, iterations=40, seed=3)
        colors = [LABEL_COLORS[{1: "illicit", 0: "licit", -1: "unknown"}[labels[i]]] for i in idx]
        nx.draw_networkx_nodes(sub, pos, node_size=25, node_color=colors, ax=ax, alpha=0.9)
        nx.draw_networkx_edges(sub, pos, alpha=0.3, arrows=False, edge_color="#475569", ax=ax)
        ax.set_title(f"time step {step}")
        ax.axis("off")
    fig.suptitle("Sampled graph structure across selected time steps", y=1.02)
    return _save(fig, "graph_across_time.png", out_dir)


def plot_labelled_ratio(out_dir: Path = FIGURES_DIR) -> Path:
    frame = analysis.labelled_ratio_by_time()
    fig, ax = plt.subplots(figsize=(11, 4.2))
    ax.plot(frame["time_step"], frame["labelled_ratio"], color="#22d3ee", lw=2)
    ax.fill_between(frame["time_step"], frame["labelled_ratio"], color="#22d3ee", alpha=0.15)
    ax.set_xlabel("Time step")
    ax.set_ylabel("Labelled share")
    ax.set_ylim(0, 1.05)
    ax.set_title("Share of labelled transactions per time step")
    return _save(fig, "labelled_ratio.png", out_dir)


def generate_all(out_dir: Path = FIGURES_DIR) -> list[Path]:
    """Generate every static figure used by the report and the app."""
    paths = [
        plot_class_distribution(out_dir),
        plot_temporal_distribution(out_dir),
        plot_labelled_ratio(out_dir),
        plot_degree_distribution(out_dir=out_dir),
        plot_graph_overview(out_dir=out_dir),
        plot_graph_across_time(out_dir=out_dir),
    ]
    return paths


if __name__ == "__main__":
    for path in generate_all():
        print("saved", path)
