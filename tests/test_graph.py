"""Tests for graph construction and structural analysis."""

from __future__ import annotations

import networkx as nx

from src.data.graph_builder import (
    LABEL_NAMES,
    build_networkx_graph,
    degree_distribution,
    graph_statistics,
    induced_subgraph,
    neighborhood,
)


def test_build_networkx_graph_counts_and_direction(tiny_processed_dir):
    graph = build_networkx_graph(tiny_processed_dir, edge_set="full")

    assert graph.is_directed()
    assert graph.number_of_nodes() == 48
    assert graph.number_of_edges() == 55  # 47 chain edges + 8 extra
    # direction preserved: chain 0 -> 1 -> 2 ...
    assert graph.has_edge(0, 1)
    assert not graph.has_edge(1, 0)


def test_build_networkx_graph_carries_attributes(tiny_processed_dir):
    graph = build_networkx_graph(tiny_processed_dir, edge_set="horizon")

    attrs = graph.nodes[0]
    assert attrs["time_step"] == 1
    assert attrs["label"] == -1  # i % 7 == 0 -> unknown
    assert attrs["label_name"] == LABEL_NAMES[attrs["label"]]
    assert isinstance(attrs["tx_id"], int)


def test_neighborhood_one_hop_follows_both_directions():
    graph = nx.DiGraph([(0, 1), (1, 2), (3, 1)])
    assert neighborhood(graph, 1, hops=1) == {0, 1, 2, 3}


def test_neighborhood_hops_and_cap():
    graph = nx.path_graph(list(range(20)), create_using=nx.DiGraph)
    two_hops = neighborhood(graph, 0, hops=2)
    assert two_hops == {0, 1, 2}

    capped = neighborhood(graph, 0, hops=5, max_nodes=4)
    assert len(capped) == 4


def test_induced_subgraph_keeps_only_requested_nodes(tiny_processed_dir):
    graph = build_networkx_graph(tiny_processed_dir, edge_set="full")
    sub = induced_subgraph(graph, {0, 1, 2})

    assert set(sub.nodes) == {0, 1, 2}
    assert sub.has_edge(0, 1)
    assert sub.is_directed()


def test_graph_statistics_values(tiny_processed_dir):
    graph = build_networkx_graph(tiny_processed_dir, edge_set="full")
    stats = graph_statistics(graph)

    assert stats["n_nodes"] == 48
    assert stats["n_edges"] == 55
    assert stats["is_directed"] is True
    assert 0.0 <= stats["density"] <= 1.0
    assert stats["avg_in_degree"] == stats["avg_out_degree"]
    assert stats["max_out_degree"] >= 1
    assert stats["n_weakly_connected_components"] >= 1


def test_degree_distribution_lengths(tiny_processed_dir):
    graph = build_networkx_graph(tiny_processed_dir, edge_set="full")
    dist = degree_distribution(graph)

    assert dist["in"].shape == (48,)
    assert dist["out"].shape == (48,)
    assert dist["in"].sum() == 55
    assert dist["out"].sum() == 55
