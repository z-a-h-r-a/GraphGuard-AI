"""Graph construction utilities (NetworkX + PyTorch Geometric).

The Elliptic dataset is a directed transaction graph: an edge ``u -> v`` means
 bitcoins flowed from transaction ``u`` into transaction ``v``.

Two representations are provided:

* ``build_networkx_graph`` - a ``networkx.DiGraph`` used for exploratory
  analysis, statistics and the Streamlit graph explorer. Node attributes carry
  the label, time step and degree information.
* ``build_pyg_data`` - a ``torch_geometric.data.Data`` object used by the GNN
  training pipeline. Edge direction is preserved as-is (no reversal, no
  symmetrization) unless ``symmetrize=True`` is requested.

Memory notes
------------
The full graph (≈204k nodes / ≈234k edges) fits comfortably in RAM as plain
arrays. The NetworkX copy is only built when explicitly requested (analysis /
app), never during GNN training.
"""

from __future__ import annotations

from pathlib import Path

import networkx as nx
import numpy as np

from src.config import PROCESSED_DIR
from src.data.preprocessing import load_processed

LABEL_NAMES = {-1: "unknown", 0: "licit", 1: "illicit"}
LABEL_COLORS = {"unknown": "#64748b", "licit": "#22d3ee", "illicit": "#f43f5e"}


def build_networkx_graph(
    processed_dir: Path = PROCESSED_DIR,
    edge_set: str = "horizon",
    with_attributes: bool = True,
) -> nx.DiGraph:
    """Build a directed NetworkX graph from processed artefacts.

    Parameters
    ----------
    edge_set:
        ``"horizon"`` (default) uses only edges whose endpoints lie within the
        label horizon (no future-structure leakage); ``"full"`` uses every edge
        in the raw edgelist.
    """
    data = load_processed(processed_dir)
    edge_index = data["edge_index_horizon"] if edge_set == "horizon" else data["edge_index"]
    labels = data["labels"]
    time_steps = data["time_steps"]
    tx_ids = data["tx_ids"]

    graph = nx.DiGraph()
    graph.add_nodes_from(range(len(tx_ids)))
    if with_attributes:
        for idx in range(len(tx_ids)):
            graph.nodes[idx]["tx_id"] = int(tx_ids[idx])
            graph.nodes[idx]["label"] = int(labels[idx])
            graph.nodes[idx]["label_name"] = LABEL_NAMES[int(labels[idx])]
            graph.nodes[idx]["time_step"] = int(time_steps[idx])
    graph.add_edges_from(zip(edge_index[0].tolist(), edge_index[1].tolist()))
    return graph


def neighborhood(graph: nx.DiGraph, node: int, hops: int = 2, max_nodes: int = 250) -> set[int]:
    """Breadth-first neighborhood of ``node`` capped at ``max_nodes`` nodes.

    Undirected traversal is used for exploration (a transaction is contextually
    related to both its senders and receivers), while the underlying graph
    stays directed.
    """
    seen = {node}
    frontier = {node}
    for _ in range(hops):
        nxt: set[int] = set()
        for current in frontier:
            nxt.update(graph.successors(current))
            nxt.update(graph.predecessors(current))
        nxt -= seen
        if not nxt:
            break
        seen |= nxt
        frontier = nxt
        if len(seen) >= max_nodes:
            break
    return set(list(seen)[:max_nodes])


def induced_subgraph(graph: nx.DiGraph, nodes: set[int]) -> nx.DiGraph:
    """Return the directed subgraph induced by ``nodes`` (attributes kept)."""
    return graph.subgraph(nodes).copy()


def graph_statistics(graph: nx.DiGraph) -> dict:
    """Compute structural statistics for a (Di)Graph."""
    n_nodes = graph.number_of_nodes()
    n_edges = graph.number_of_edges()
    in_degrees = np.array([d for _, d in graph.in_degree()], dtype=np.int64)
    out_degrees = np.array([d for _, d in graph.out_degree()], dtype=np.int64)
    weak = nx.number_weakly_connected_components(graph)
    stats = {
        "n_nodes": n_nodes,
        "n_edges": n_edges,
        "density": float(nx.density(graph)),
        "is_directed": graph.is_directed(),
        "n_weakly_connected_components": int(weak),
        "n_strongly_connected_components": (
            int(nx.number_strongly_connected_components(graph)) if n_nodes <= 50_000 else None
        ),
        "avg_in_degree": float(in_degrees.mean()) if n_nodes else 0.0,
        "avg_out_degree": float(out_degrees.mean()) if n_nodes else 0.0,
        "max_in_degree": int(in_degrees.max()) if n_nodes else 0,
        "max_out_degree": int(out_degrees.max()) if n_nodes else 0,
        "avg_clustering": float(nx.average_clustering(graph.to_undirected()))
        if n_nodes <= 50_000
        else None,
    }
    return stats


def degree_distribution(graph: nx.DiGraph) -> dict[str, np.ndarray]:
    """Return in/out degree arrays for plotting."""
    in_deg = np.array([d for _, d in graph.in_degree()], dtype=np.int64)
    out_deg = np.array([d for _, d in graph.out_degree()], dtype=np.int64)
    return {"in": in_deg, "out": out_deg}
