"""Exploratory graph analysis for the Elliptic transaction network."""

from __future__ import annotations

from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd

from src.config import PROCESSED_DIR
from src.data.graph_builder import build_networkx_graph, degree_distribution


def class_distribution(processed_dir: Path = PROCESSED_DIR) -> pd.DataFrame:
    """Count illicit / licit / unknown transactions (measured)."""
    labels = np.load(Path(processed_dir) / "node_labels.npy")
    counts = {
        "illicit": int((labels == 1).sum()),
        "licit": int((labels == 0).sum()),
        "unknown": int((labels == -1).sum()),
    }
    total = sum(counts.values())
    frame = pd.DataFrame(
        {
            "class": list(counts),
            "count": list(counts.values()),
            "share": [v / total for v in counts.values()],
        }
    )
    return frame


def temporal_distribution(processed_dir: Path = PROCESSED_DIR) -> pd.DataFrame:
    """Per-time-step counts of each class."""
    labels = np.load(Path(processed_dir) / "node_labels.npy")
    time_steps = np.load(Path(processed_dir) / "time_steps.npy")
    frame = pd.DataFrame({"time_step": time_steps, "label": labels})
    counts = (
        frame.assign(class_name=frame["label"].map({1: "illicit", 0: "licit", -1: "unknown"}))
        .groupby(["time_step", "class_name"], as_index=False)
        .size()
        .rename(columns={"size": "count"})
    )
    return counts


def labelled_ratio_by_time(processed_dir: Path = PROCESSED_DIR) -> pd.DataFrame:
    """Fraction of labelled transactions per time step."""
    labels = np.load(Path(processed_dir) / "node_labels.npy")
    time_steps = np.load(Path(processed_dir) / "time_steps.npy")
    frame = pd.DataFrame({"time_step": time_steps, "label": labels})
    grouped = frame.groupby("time_step")["label"]
    result = pd.DataFrame(
        {
            "time_step": grouped.size().index,
            "n_transactions": grouped.size().values,
            "n_labelled": grouped.apply(lambda s: int((s != -1).sum())).values,
        }
    )
    result["labelled_ratio"] = result["n_labelled"] / result["n_transactions"]
    return result


def degree_stats(graph: nx.DiGraph | None = None) -> dict:
    """Degree statistics for the transaction graph."""
    if graph is None:
        graph = build_networkx_graph(edge_set="horizon")
    degrees = degree_distribution(graph)
    return {
        "in_degree_mean": float(degrees["in"].mean()),
        "in_degree_median": float(np.median(degrees["in"])),
        "in_degree_max": int(degrees["in"].max()),
        "out_degree_mean": float(degrees["out"].mean()),
        "out_degree_median": float(np.median(degrees["out"])),
        "out_degree_max": int(degrees["out"].max()),
        "p99_in_degree": float(np.percentile(degrees["in"], 99)),
        "p99_out_degree": float(np.percentile(degrees["out"], 99)),
    }


def illicit_neighbor_ratio(graph: nx.DiGraph, top_n: int = 20) -> pd.DataFrame:
    """For each labelled node, share of neighbours that are illicit.

    Structural red flag used in the explorer: transactions whose immediate
    transaction neighbourhood is dominated by known-illicit activity.
    """
    rows = []
    for node, attrs in graph.nodes(data=True):
        if attrs.get("label") == -1:
            continue
        neighbours = list(graph.successors(node)) + list(graph.predecessors(node))
        if not neighbours:
            continue
        illicit = sum(1 for nb in neighbours if graph.nodes[nb].get("label") == 1)
        rows.append(
            {
                "node": node,
                "tx_id": attrs.get("tx_id"),
                "label": attrs.get("label"),
                "time_step": attrs.get("time_step"),
                "degree": len(set(neighbours)),
                "illicit_neighbors": illicit,
                "illicit_neighbor_ratio": illicit / len(set(neighbours)),
            }
        )
    frame = pd.DataFrame(rows)
    if frame.empty:
        return frame
    return frame.sort_values(["illicit_neighbor_ratio", "degree"], ascending=False).head(top_n)


def suspicious_patterns(
    graph: nx.DiGraph | None = None, processed_dir: Path = PROCESSED_DIR
) -> dict:
    """Aggregate structurally suspicious patterns (measured on the real graph)."""
    if graph is None:
        graph = build_networkx_graph(processed_dir, edge_set="horizon")
    degrees = degree_distribution(graph)
    labels = np.load(Path(processed_dir) / "node_labels.npy")
    n_illicit = int((labels == 1).sum())

    # nodes with in-degree above the 99th percentile
    threshold = float(np.percentile(degrees["in"], 99))
    hubs = np.where(degrees["in"] >= threshold)[0]
    hub_labels = labels[hubs]
    illicit_rate_hubs = float((hub_labels == 1).mean()) if len(hubs) else 0.0

    # illicit rate among nodes connected to at least one illicit node
    illicit_nodes = set(np.where(labels == 1)[0].tolist())
    touched: set[int] = set()
    for src, dst in graph.edges():
        if src in illicit_nodes or dst in illicit_nodes:
            touched.add(src)
            touched.add(dst)
    touched_arr = np.fromiter(touched, dtype=np.int64) if touched else np.array([])
    connected_illicit_rate = float((labels[touched_arr] == 1).mean()) if len(touched_arr) else 0.0

    return {
        "in_degree_p99_threshold": threshold,
        "n_in_degree_hubs": len(hubs),
        "illicit_rate_among_in_degree_hubs": illicit_rate_hubs,
        "overall_illicit_rate": float((labels == 1).mean()),
        "n_nodes_touching_illicit": len(touched),
        "illicit_rate_among_illicit_touching_nodes": connected_illicit_rate,
        "illicit_nodes_total": n_illicit,
    }
