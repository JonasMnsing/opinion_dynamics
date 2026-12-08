"""Unit tests for opinion_dynamics.observables."""

from __future__ import annotations

import numpy as np
import pytest

from opinion_dynamics.observables import (
    average_opinion,
    precompute_distance_pairs,
    spatial_correlation,
)


def _path4_distance_matrix() -> np.ndarray:
    """Shortest-path distance matrix for 0 - 1 - 2 - 3 with inf diagonal."""
    return np.array(
        [
            [np.inf, 1.0, 2.0, 3.0],
            [1.0, np.inf, 1.0, 2.0],
            [2.0, 1.0, np.inf, 1.0],
            [3.0, 2.0, 1.0, np.inf],
        ],
        dtype=float,
    )


class TestAverageOpinion:
    def test_consensus_and_balanced_states(self) -> None:
        assert average_opinion(np.array([1.0, 1.0, 1.0])) == pytest.approx(1.0)
        assert average_opinion(np.array([-1.0, 1.0, -1.0, 1.0])) == pytest.approx(0.0)
        assert average_opinion(np.array([0.2, 0.4, 0.6])) == pytest.approx(0.4)


class TestSpatialCorrelation:
    def test_exact_alternating_opinions_on_path_graph(self) -> None:
        dist_matrix = _path4_distance_matrix()
        pairs = precompute_distance_pairs(dist_matrix)
        opinions = np.array([1.0, -1.0, 1.0, -1.0])

        corrs = spatial_correlation(opinions, pairs)
        # C(0)=1, d=1 opposite (-1), d=2 same (+1), d=3 opposite (-1)
        np.testing.assert_allclose(corrs, [1.0, -1.0, 1.0, -1.0])

    def test_continuous_opinions_scale_c0_and_cd(self) -> None:
        dist_matrix = _path4_distance_matrix()
        pairs = precompute_distance_pairs(dist_matrix, max_distance=2)
        opinions = np.full(4, 0.5)

        corrs = spatial_correlation(opinions, pairs)
        np.testing.assert_allclose(corrs, [0.25, 0.25, 0.25])

    def test_missing_distances_return_nan(self) -> None:
        dist_matrix = _path4_distance_matrix()  # diameter is 3
        pairs = precompute_distance_pairs(dist_matrix, max_distance=5)
        opinions = np.array([1.0, 1.0, 1.0, 1.0])

        corrs = spatial_correlation(opinions, pairs)
        assert corrs.shape == (6,)
        np.testing.assert_allclose(corrs[:4], [1.0, 1.0, 1.0, 1.0])
        assert np.isnan(corrs[4])
        assert np.isnan(corrs[5])

    def test_all_infinite_distances_yields_only_c0(self) -> None:
        dist_matrix = np.full((3, 3), np.inf)
        pairs = precompute_distance_pairs(dist_matrix, max_distance=None)
        assert pairs == []

        corrs = spatial_correlation(np.array([1.0, -1.0, 1.0]), pairs)
        np.testing.assert_allclose(corrs, [1.0])

    def test_negative_max_distance_raises(self) -> None:
        dist_matrix = _path4_distance_matrix()
        with pytest.raises(ValueError, match="non-negative"):
            precompute_distance_pairs(dist_matrix, max_distance=-1)