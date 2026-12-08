"""Observables and correlation metrics for opinion dynamics."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

DistancePairs = list[tuple[np.ndarray, np.ndarray]]


def average_opinion(opinions: np.ndarray) -> float:
    """Compute the global mean opinion (magnetization).

    Parameters
    ----------
    opinions : np.ndarray
        1D array of agent opinions of shape ``(n_agents,)``.

    Returns
    -------
    float
        Mean opinion in ``[-1, 1]``.
    """
    return float(np.mean(opinions))


def precompute_distance_pairs(
    dist_matrix: np.ndarray,
    max_distance: int | None = None,
) -> DistancePairs:
    """Precompute undirected node index pairs grouped by shortest-path distance.

    Parameters
    ----------
    dist_matrix : np.ndarray
        Symmetric ``(n_agents, n_agents)`` matrix of shortest-path distances,
        with ``np.inf`` for unreachable pairs and the diagonal.
    max_distance : int or None, optional
        Maximum graph distance ``d`` to include. If None, uses the maximum
        finite distance present in ``dist_matrix``.

    Returns
    -------
    list of tuple[np.ndarray, np.ndarray]
        Element at index ``d - 1`` holds ``(rows, cols)`` arrays of unique
        undirected pairs ``(i, j)`` with ``i < j`` and ``dist_matrix[i, j] == d``.
    """
    finite_mask = np.isfinite(dist_matrix)
    if max_distance is None:
        max_d = int(dist_matrix[finite_mask].max()) if np.any(finite_mask) else 0
    else:
        if max_distance < 0:
            raise ValueError(f"max_distance must be non-negative, got {max_distance}.")
        max_d = max_distance

    # Upper triangle avoids double-counting undirected pairs (i, j) and (j, i).
    upper = np.triu(np.ones_like(dist_matrix, dtype=bool), k=1)
    pairs: DistancePairs = []
    for d in range(1, max_d + 1):
        rows, cols = np.where(upper & (dist_matrix == d))
        pairs.append((rows, cols))
    return pairs


def spatial_correlation(
    opinions: np.ndarray,
    distance_pairs: Sequence[tuple[np.ndarray, np.ndarray]],
) -> np.ndarray:
    """Compute spatial opinion correlation C(d) = <x_i * x_j> by graph distance.

    Parameters
    ----------
    opinions : np.ndarray
        1D array of agent opinions of shape ``(n_agents,)``.
    distance_pairs : sequence of tuple[np.ndarray, np.ndarray]
        Precomputed index pairs from :func:`precompute_distance_pairs`.

    Returns
    -------
    np.ndarray
        1D array of length ``len(distance_pairs) + 1`` where index ``0`` is
        ``C(0) = <x_i^2>`` (equal to ``1.0`` for discrete opinions in ``{-1, +1}``)
        and index ``d >= 1`` is ``C(d)``. Distances with no node pairs yield
        ``np.nan``.
    """
    corrs = np.empty(len(distance_pairs) + 1, dtype=float)
    corrs[0] = float(np.mean(opinions * opinions))

    for d, (rows, cols) in enumerate(distance_pairs, start=1):
        if rows.size == 0:
            corrs[d] = np.nan
        else:
            corrs[d] = float(np.mean(opinions[rows] * opinions[cols]))

    return corrs