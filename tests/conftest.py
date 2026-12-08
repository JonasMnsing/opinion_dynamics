"""Shared deterministic graph factories for unit tests."""

from __future__ import annotations

import networkx as nx

from opinion_dynamics.graphs import SeedLike


def complete_graph_factory(n_agents: int, *, seed: SeedLike = None) -> nx.Graph:
    """Return a deterministic complete graph K_n."""
    del seed
    return nx.complete_graph(n_agents)


def path_graph_factory(n_agents: int, *, seed: SeedLike = None) -> nx.Graph:
    """Return a deterministic path graph P_n."""
    del seed
    return nx.path_graph(n_agents)


def cycle_graph_factory(n_agents: int, *, seed: SeedLike = None) -> nx.Graph:
    """Return a deterministic cycle (ring) graph C_n."""
    del seed
    return nx.cycle_graph(n_agents)


def disconnected_pairs_factory(n_agents: int, *, seed: SeedLike = None) -> nx.Graph:
    """Return a graph with disjoint edges (0, 1), (2, 3), ... (requires even n_agents)."""
    del seed
    graph = nx.Graph()
    graph.add_nodes_from(range(n_agents))
    for i in range(0, n_agents - 1, 2):
        graph.add_edge(i, i + 1)
    return graph