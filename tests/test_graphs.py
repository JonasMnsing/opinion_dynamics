"""Unit tests for opinion_dynamics.graphs."""

from __future__ import annotations

import networkx as nx
import pytest

from opinion_dynamics.graphs import (
    connected_erdos_renyi,
    scale_free_graph,
    small_world_graph,
)


class TestConnectedErdosRenyi:
    def test_returns_connected_graph_with_expected_size(self) -> None:
        graph = connected_erdos_renyi(n_agents=20, p=0.3, seed=42)
        assert graph.number_of_nodes() == 20
        assert nx.is_connected(graph)

    def test_p_one_produces_complete_graph(self) -> None:
        graph = connected_erdos_renyi(n_agents=6, p=1.0, seed=0)
        assert graph.number_of_edges() == 6 * 5 // 2

    def test_reproducible_with_same_seed(self) -> None:
        g1 = connected_erdos_renyi(n_agents=15, p=0.25, seed=123)
        g2 = connected_erdos_renyi(n_agents=15, p=0.25, seed=123)
        assert set(g1.edges()) == set(g2.edges())

    def test_raises_runtime_error_when_unreachable(self) -> None:
        with pytest.raises(RuntimeError, match="Failed to generate"):
            connected_erdos_renyi(n_agents=10, p=0.0, max_attempts=5, seed=0)

    @pytest.mark.parametrize(
        ("n_agents", "p", "max_attempts"),
        [
            (1, 0.5, 10),
            (10, -0.1, 10),
            (10, 1.1, 10),
            (10, 0.5, 0),
        ],
    )
    def test_invalid_parameters_raise_value_error(
        self, n_agents: int, p: float, max_attempts: int
    ) -> None:
        with pytest.raises(ValueError):
            connected_erdos_renyi(n_agents=n_agents, p=p, max_attempts=max_attempts)


class TestSmallWorldGraph:
    def test_returns_expected_node_and_edge_count(self) -> None:
        graph = small_world_graph(n_agents=20, k=4, beta=0.2, seed=7)
        assert graph.number_of_nodes() == 20
        assert graph.number_of_edges() == 20 * 4 // 2

    def test_ensure_connected_guarantees_connectivity(self) -> None:
        graph = small_world_graph(
            n_agents=25, k=2, beta=0.8, ensure_connected=True, seed=99
        )
        assert nx.is_connected(graph)

    def test_reproducible_with_same_seed(self) -> None:
        g1 = small_world_graph(n_agents=20, k=4, beta=0.3, seed=42)
        g2 = small_world_graph(n_agents=20, k=4, beta=0.3, seed=42)
        assert set(g1.edges()) == set(g2.edges())

    @pytest.mark.parametrize(
        ("n_agents", "k", "beta"),
        [
            (2, 2, 0.1),
            (10, 1, 0.1),
            (10, 10, 0.1),
            (10, 4, -0.1),
            (10, 4, 1.5),
        ],
    )
    def test_invalid_parameters_raise_value_error(
        self, n_agents: int, k: int, beta: float
    ) -> None:
        with pytest.raises(ValueError):
            small_world_graph(n_agents=n_agents, k=k, beta=beta)


class TestScaleFreeGraph:
    def test_returns_connected_graph_with_expected_size(self) -> None:
        graph = scale_free_graph(n_agents=20, m=2, seed=42)
        assert graph.number_of_nodes() == 20
        assert nx.is_connected(graph)
        assert graph.number_of_edges() == 2 * (20 - 2)

    def test_reproducible_with_same_seed(self) -> None:
        g1 = scale_free_graph(n_agents=20, m=3, seed=11)
        g2 = scale_free_graph(n_agents=20, m=3, seed=11)
        assert set(g1.edges()) == set(g2.edges())

    @pytest.mark.parametrize(
        ("n_agents", "m"),
        [
            (1, 1),
            (10, 0),
            (10, 10),
        ],
    )
    def test_invalid_parameters_raise_value_error(self, n_agents: int, m: int) -> None:
        with pytest.raises(ValueError):
            scale_free_graph(n_agents=n_agents, m=m)