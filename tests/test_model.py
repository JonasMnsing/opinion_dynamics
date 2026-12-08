"""Unit tests for opinion_dynamics.model."""

from __future__ import annotations

import numpy as np
import pytest

from opinion_dynamics.model import ModelConfig, SocialImpactModel
from tests.conftest import (
    complete_graph_factory,
    cycle_graph_factory,
    disconnected_pairs_factory,
    path_graph_factory,
)


class TestModelConfig:
    @pytest.mark.parametrize(
        "kwargs",
        [
            {"n_agents": 1},
            {"n_agents": 5, "alpha": -0.5},
            {"n_agents": 5, "beta": 0.0},
            {"n_agents": 5, "beta": -1.0},
            {"n_agents": 5, "beta": np.nan},
            {"n_agents": 5, "p_noise": -0.1},
            {"n_agents": 5, "distance_cutoff": 0},
            {"n_agents": 5, "pressure_range": (1.0, 0.5)},
            {"n_agents": 5, "support_range": (0.8, 0.2)},
            {"n_agents": 5, "self_support": -0.1},
        ],
    )
    def test_invalid_config_raises_value_error(self, kwargs: dict) -> None:
        with pytest.raises(ValueError):
            ModelConfig(**kwargs)


class TestDistanceAndWeights:
    def test_alpha_zero_keeps_disconnected_weights_zero(self) -> None:
        """Guard against inf ** 0 == 1.0 for unreachable pairs and diagonal."""
        config = ModelConfig(n_agents=4, alpha=0.0, distance_cutoff=10)
        model = SocialImpactModel(config, disconnected_pairs_factory, seed=0)

        expected = np.array(
            [
                [0.0, 1.0, 0.0, 0.0],
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
                [0.0, 0.0, 1.0, 0.0],
            ]
        )
        np.testing.assert_allclose(model.weights, expected)
        assert np.all(np.isfinite(model.weights))

    def test_distance_cutoff_truncates_distant_pairs(self) -> None:
        config = ModelConfig(n_agents=5, alpha=2.0, distance_cutoff=2)
        model = SocialImpactModel(config, path_graph_factory, seed=0)

        assert model.dist_matrix[0, 1] == 1.0
        assert model.dist_matrix[0, 2] == 2.0
        assert np.isinf(model.dist_matrix[0, 3])
        assert np.isinf(model.dist_matrix[0, 4])

        assert model.weights[0, 1] == pytest.approx(1.0)
        assert model.weights[0, 2] == pytest.approx(0.25)
        assert model.weights[0, 3] == 0.0
        assert model.weights[0, 4] == 0.0


class TestSocialImpactDynamics:
    def test_discrete_initialization_in_minus_plus_one(self) -> None:
        config = ModelConfig(n_agents=50, beta=np.inf)
        model = SocialImpactModel(config, complete_graph_factory, seed=42)
        assert set(np.unique(model.opinions)).issubset({-1.0, 1.0})

    def test_continuous_initialization_in_unit_interval(self) -> None:
        config = ModelConfig(n_agents=50, beta=2.0)
        model = SocialImpactModel(config, complete_graph_factory, seed=42)
        assert np.all(model.opinions >= -1.0)
        assert np.all(model.opinions <= 1.0)
        assert not set(np.unique(model.opinions)).issubset({-1.0, 1.0})

    def test_consensus_is_absorbing_without_noise(self) -> None:
        config = ModelConfig(
            n_agents=6,
            beta=np.inf,
            p_noise=0.0,
            pressure_range=(1.0, 1.0),
            support_range=(1.0, 1.0),
        )
        model = SocialImpactModel(config, complete_graph_factory, seed=1)
        model.opinions = np.ones(6, dtype=float)

        model.sweep()
        np.testing.assert_array_equal(model.opinions, np.ones(6))

    def test_opponent_pressure_causes_flip_on_k2(self) -> None:
        config = ModelConfig(
            n_agents=2,
            beta=np.inf,
            p_noise=0.0,
            pressure_range=(1.0, 1.0),
            support_range=(1.0, 1.0),
            self_support=0.0,
        )
        model = SocialImpactModel(config, complete_graph_factory, seed=0)
        model.opinions = np.array([1.0, -1.0])

        # Whichever node updates sees one opponent and flips to match it.
        model.step()
        assert abs(model.average_opinion()) == pytest.approx(1.0)

    def test_zero_pressure_prevents_flip_under_disagreement(self) -> None:
        """With p_j == 0, an opponent exerts zero persuasive pressure."""
        config = ModelConfig(
            n_agents=2,
            beta=np.inf,
            p_noise=0.0,
            pressure_range=(0.0, 0.0),
            support_range=(1.0, 1.0),
        )
        model = SocialImpactModel(config, complete_graph_factory, seed=0)
        model.opinions = np.array([1.0, -1.0])

        model.sweep()
        np.testing.assert_array_equal(model.opinions, np.array([1.0, -1.0]))

    def test_tie_break_keeps_discrete_state_nonzero(self) -> None:
        """On C_4 with cutoff=1 and [+1, +1, -1, -1], every node has F_i == 0."""
        config = ModelConfig(
            n_agents=4,
            beta=np.inf,
            p_noise=0.0,
            distance_cutoff=1,
            pressure_range=(1.0, 1.0),
            support_range=(1.0, 1.0),
            self_support=0.0,
        )
        model = SocialImpactModel(config, cycle_graph_factory, seed=5)
        initial = np.array([1.0, 1.0, -1.0, -1.0])
        model.opinions = initial.copy()

        model.sweep()
        np.testing.assert_array_equal(model.opinions, initial)

    def test_self_support_stabilizes_agents_against_opponent(self) -> None:
        """On K_2, strong self_support > 1 prevents flipping against a single opponent."""
        config = ModelConfig(
            n_agents=2,
            beta=np.inf,
            p_noise=0.0,
            pressure_range=(1.0, 1.0),
            support_range=(1.0, 1.0),
            self_support=2.0,
        )
        model = SocialImpactModel(config, complete_graph_factory, seed=3)
        initial = np.array([1.0, -1.0])
        model.opinions = initial.copy()

        model.sweep()
        np.testing.assert_array_equal(model.opinions, initial)

    def test_continuous_neutral_agent_is_pulled_by_neighbors(self) -> None:
        """Neutral opinion x_i = 0 must not remain trapped when neighbors agree."""
        config = ModelConfig(
            n_agents=3,
            beta=2.0,
            p_noise=0.0,
            pressure_range=(1.0, 1.0),
            support_range=(1.0, 1.0),
            self_support=0.0,
        )
        model = SocialImpactModel(config, complete_graph_factory, seed=42)
        model.opinions = np.array([0.0, 1.0, 1.0])

        for _ in range(10):
            model.sweep()

        assert np.all(model.opinions > 0.9)

    def test_model_evolution_is_reproducible(self) -> None:
        config = ModelConfig(n_agents=15, beta=1.5, p_noise=0.2)
        m1 = SocialImpactModel(config, complete_graph_factory, seed=2026)
        m2 = SocialImpactModel(config, complete_graph_factory, seed=2026)

        for _ in range(3):
            m1.sweep()
            m2.sweep()

        np.testing.assert_array_equal(m1.pressure, m2.pressure)
        np.testing.assert_array_equal(m1.support, m2.support)
        np.testing.assert_array_equal(m1.opinions, m2.opinions)