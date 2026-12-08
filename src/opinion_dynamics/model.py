"""Classical Social Impact Model of opinion dynamics on networks."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import networkx as nx
import numpy as np

from opinion_dynamics.graphs import GraphFactory, SeedLike
from opinion_dynamics.observables import average_opinion


@dataclass(frozen=True)
class ModelConfig:
    """Configuration parameters for :class:`SocialImpactModel`.

    Parameters
    ----------
    n_agents : int
        Number of agents (nodes) in the network.
    alpha : float, default=2.0
        Distance decay exponent in ``w_ij = d_ij ** (-alpha)``.
    beta : float, default=np.inf
        Inverse-temperature / gain parameter for the update rule.
        ``beta = np.inf`` yields the classical discrete model with opinions in
        ``{-1, +1}``; finite ``beta > 0`` yields continuous opinions in ``[-1, 1]``
        via ``-tanh(beta * F_i)``.
    p_noise : float, default=0.0
        Half-width of the additive uniform random field ``h_i ~ U(-p_noise, p_noise)``.
    distance_cutoff : int, default=10
        Maximum shortest-path distance included in the social impact sum.
        Pairs with ``d_ij > distance_cutoff`` receive zero weight.
    pressure_range : tuple[float, float], default=(0.0, 1.0)
        Bounds ``(low, high)`` for uniform sampling of persuasiveness ``p_j``.
    support_range : tuple[float, float], default=(0.0, 1.0)
        Bounds ``(low, high)`` for uniform sampling of supportiveness ``s_j``.
    self_support : float, default=0.0
        Weight of each agent's self-reinforcement term ``-self_support * s_i * x_i``.
        Set to ``1.0`` to include the classical Lewenstein et al. (1992) self-support.
    """

    n_agents: int
    alpha: float = 2.0
    beta: float = np.inf
    p_noise: float = 0.0
    distance_cutoff: int = 10
    pressure_range: tuple[float, float] = (0.0, 1.0)
    support_range: tuple[float, float] = (0.0, 1.0)
    self_support: float = 0.0

    def __post_init__(self) -> None:
        if self.n_agents < 2:
            raise ValueError(f"n_agents must be at least 2, got {self.n_agents}.")
        if self.alpha < 0.0:
            raise ValueError(f"alpha must be non-negative, got {self.alpha}.")
        if self.beta <= 0.0 or np.isnan(self.beta):
            raise ValueError(f"beta must be positive (or np.inf), got {self.beta}.")
        if self.p_noise < 0.0:
            raise ValueError(f"p_noise must be non-negative, got {self.p_noise}.")
        if self.distance_cutoff < 1:
            raise ValueError(
                f"distance_cutoff must be at least 1, got {self.distance_cutoff}."
            )
        if self.pressure_range[0] > self.pressure_range[1]:
            raise ValueError(
                f"pressure_range must satisfy low <= high, got {self.pressure_range}."
            )
        if self.support_range[0] > self.support_range[1]:
            raise ValueError(
                f"support_range must satisfy low <= high, got {self.support_range}."
            )
        if self.self_support < 0.0:
            raise ValueError(
                f"self_support must be non-negative, got {self.self_support}."
            )


class SocialImpactModel:
    """Social Impact Model of opinion dynamics on complex networks.

    Implements the model of Nowak, Szamrej & Latané (1990) and Lewenstein,
    Nowak & Latané (1992) with distance-weighted influence ``w_ij = d_ij**(-alpha)``
    over shortest-path distances up to ``distance_cutoff``.

    For agent ``i``, the effective local field is:

    .. math::

        F_i = \\frac{1}{2} x_i \\sum_{j \\neq i} w_{ij} (p_j - s_j)
              - \\frac{1}{2} \\sum_{j \\neq i} w_{ij} (p_j + s_j) x_j
              - \\gamma_{\\text{self}} s_i x_i + h_i

    which is algebraically identical to ``x_i * I_i + h_i`` for discrete opinions
    ``x_i in {-1, +1}`` and avoids the artificial ``x_i = 0`` fixed point for
    continuous ``tanh`` updates.

    Parameters
    ----------
    config : ModelConfig
        Validated model parameters.
    graph_fn : GraphFactory
        Callable with signature ``graph_fn(n_agents, seed=..., **graph_kwargs)``
        returning an undirected :class:`networkx.Graph`.
    graph_kwargs : dict[str, Any] or None, optional
        Extra keyword arguments forwarded to ``graph_fn``.
    seed : int, SeedSequence, Generator, or None, optional
        Seed or generator controlling graph creation, traits, initial opinions,
        and stochastic updates.
    """

    def __init__(
        self,
        config: ModelConfig,
        graph_fn: GraphFactory,
        graph_kwargs: dict[str, Any] | None = None,
        seed: SeedLike = None,
    ) -> None:
        self.config = config
        self.graph_fn = graph_fn
        self.graph_kwargs = dict(graph_kwargs) if graph_kwargs is not None else {}
        self.rng = np.random.default_rng(seed)

        # State attributes populated by reset()
        self.graph: nx.Graph
        self.dist_matrix: np.ndarray
        self.weights: np.ndarray
        self.pressure: np.ndarray
        self.support: np.ndarray
        self.opinions: np.ndarray

        # Precomputed static terms for fast O(N) updates
        self._asymmetry_field: np.ndarray
        self._coupling_matrix: np.ndarray

        self.reset()

    def reset(self) -> None:
        """(Re)generate the network, distance weights, agent traits, and opinions."""
        n = self.config.n_agents
        self.graph = self.graph_fn(n, seed=self.rng, **self.graph_kwargs)

        # Precompute truncated all-pairs shortest-path distances
        dist_matrix = np.full((n, n), np.inf, dtype=float)
        for source, lengths in nx.all_pairs_shortest_path_length(
            self.graph, cutoff=self.config.distance_cutoff
        ):
            for target, dist in lengths.items():
                dist_matrix[source, target] = float(dist)
        np.fill_diagonal(dist_matrix, np.inf)
        self.dist_matrix = dist_matrix

        # Compute distance-decay weights safely (handles alpha == 0 without inf**0)
        finite = np.isfinite(dist_matrix)
        weights = np.zeros((n, n), dtype=float)
        weights[finite] = dist_matrix[finite] ** (-self.config.alpha)
        self.weights = weights

        # Sample individual persuasiveness (pressure) and supportiveness (support)
        p_low, p_high = self.config.pressure_range
        s_low, s_high = self.config.support_range
        self.pressure = self.rng.uniform(p_low, p_high, size=n)
        self.support = self.rng.uniform(s_low, s_high, size=n)

        # Precompute static terms of the local field F_i
        self._asymmetry_field = 0.5 * (self.weights @ (self.pressure - self.support))
        self._coupling_matrix = 0.5 * self.weights * (self.pressure + self.support)[None, :]

        # Initialize opinions
        if np.isinf(self.config.beta):
            self.opinions = self.rng.choice(np.array([-1.0, 1.0]), size=n)
        else:
            self.opinions = self.rng.uniform(-1.0, 1.0, size=n)

    def step(self) -> int:
        """Perform one asynchronous update of a randomly selected agent.

        Returns
        -------
        int
            Index of the updated agent.
        """
        i = int(self.rng.integers(0, self.config.n_agents))
        x_i = float(self.opinions[i])

        local_field = (
            x_i * float(self._asymmetry_field[i])
            - float(self._coupling_matrix[i] @ self.opinions)
            - self.config.self_support * float(self.support[i]) * x_i
        )
        if self.config.p_noise > 0.0:
            local_field += float(
                self.rng.uniform(-self.config.p_noise, self.config.p_noise)
            )

        if np.isinf(self.config.beta):
            if local_field > 0.0:
                self.opinions[i] = -1.0
            elif local_field < 0.0:
                self.opinions[i] = 1.0
            # Tie-break (local_field == 0.0): agent keeps current discrete opinion.
        else:
            self.opinions[i] = -float(np.tanh(self.config.beta * local_field))

        return i

    def sweep(self) -> None:
        """Perform one Monte Carlo sweep (``n_agents`` asynchronous updates)."""
        for _ in range(self.config.n_agents):
            self.step()

    def average_opinion(self) -> float:
        """Return the current global mean opinion (magnetization)."""
        return average_opinion(self.opinions)