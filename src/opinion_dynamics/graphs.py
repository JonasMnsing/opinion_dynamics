"""Network topology generators for opinion dynamics simulations."""

from __future__ import annotations

from typing import Callable

from pathlib import Path
import networkx as nx
import numpy as np

SeedLike = int | np.random.SeedSequence | np.random.Generator | None
GraphFactory = Callable[..., nx.Graph]

def connected_erdos_renyi(
    n_agents: int,
    p: float,
    *,
    max_attempts: int = 100_000,
    seed: SeedLike = None,
) -> nx.Graph:
    """Generate a connected Erdős–Rényi G(n, p) graph.

    Parameters
    ----------
    n_agents : int
        Number of nodes (must be at least 2).
    p : float
        Edge creation probability in [0, 1].
    max_attempts : int, default=100_000
        Maximum number of sampling attempts before raising an error.
    seed : int, SeedSequence, Generator, or None, optional
        Random seed or NumPy random generator for reproducibility.

    Returns
    -------
    nx.Graph
        A connected undirected Erdős–Rényi graph.

    Raises
    ------
    ValueError
        If parameters are outside their valid ranges.
    RuntimeError
        If no connected graph is found within ``max_attempts``.
    """
    if n_agents < 2:
        raise ValueError(f"n_agents must be at least 2, got {n_agents}.")
    if not (0.0 <= p <= 1.0):
        raise ValueError(f"p must be in [0, 1], got {p}.")
    if max_attempts < 1:
        raise ValueError(f"max_attempts must be at least 1, got {max_attempts}.")

    rng = np.random.default_rng(seed)
    for _ in range(max_attempts):
        graph = nx.erdos_renyi_graph(n_agents, p, seed=rng)
        if nx.is_connected(graph):
            return graph

    raise RuntimeError(
        f"Failed to generate a connected Erdős–Rényi graph (n={n_agents}, p={p}) "
        f"after {max_attempts} attempts."
    )


def small_world_graph(
    n_agents: int,
    k: int = 4,
    beta: float = 0.1,
    *,
    ensure_connected: bool = False,
    seed: SeedLike = None,
) -> nx.Graph:
    """Generate a Watts–Strogatz small-world graph.

    Parameters
    ----------
    n_agents : int
        Number of nodes (must be at least 3).
    k : int, default=4
        Each node is initially joined to its ``k`` nearest neighbors in a ring.
    beta : float, default=0.1
        Rewiring probability in [0, 1].
    ensure_connected : bool, default=False
        If True, retry until a connected graph is produced.
    seed : int, SeedSequence, Generator, or None, optional
        Random seed or NumPy random generator for reproducibility.

    Returns
    -------
    nx.Graph
        An undirected Watts–Strogatz graph.
    """
    if n_agents < 3:
        raise ValueError(f"n_agents must be at least 3, got {n_agents}.")
    if not (2 <= k < n_agents):
        raise ValueError(f"k must satisfy 2 <= k < n_agents, got k={k}, n={n_agents}.")
    if not (0.0 <= beta <= 1.0):
        raise ValueError(f"beta must be in [0, 1], got {beta}.")

    rng = np.random.default_rng(seed)
    if ensure_connected:
        return nx.connected_watts_strogatz_graph(n_agents, k, beta, seed=rng)
    return nx.watts_strogatz_graph(n_agents, k, beta, seed=rng)


def scale_free_graph(
    n_agents: int,
    m: int = 2,
    *,
    seed: SeedLike = None,
) -> nx.Graph:
    """Generate a Barabási–Albert preferential-attachment (scale-free) graph.

    Parameters
    ----------
    n_agents : int
        Number of nodes (must be at least 2).
    m : int, default=2
        Number of edges attached from each new node to existing nodes.
    seed : int, SeedSequence, Generator, or None, optional
        Random seed or NumPy random generator for reproducibility.

    Returns
    -------
    nx.Graph
        A connected undirected Barabási–Albert graph.
    """
    if n_agents < 2:
        raise ValueError(f"n_agents must be at least 2, got {n_agents}.")
    if not (1 <= m < n_agents):
        raise ValueError(f"m must satisfy 1 <= m < n_agents, got m={m}, n={n_agents}.")

    rng = np.random.default_rng(seed)
    return nx.barabasi_albert_graph(n_agents, m, seed=rng)

def load_edgelist_graph(
    n_agents: int,
    path: str | Path,
    *,
    comments: str = "#",
    delimiter: str | None = None,
    seed: SeedLike = None,
) -> nx.Graph:
    """Load an undirected graph from an edge-list file.

    Node labels are mapped deterministically to contiguous integers ``0 .. N - 1``
    and self-loops are removed.

    Parameters
    ----------
    n_agents : int
        Expected number of nodes in the loaded graph.
    path : str or pathlib.Path
        Path to the edge-list file (one ``u v`` pair per line).
    comments : str, default="#"
        Prefix character indicating comment lines.
    delimiter : str or None, default=None
        Column separator (None splits on arbitrary whitespace).
    seed : int, SeedSequence, Generator, or None, optional
        Unused; accepted for compatibility with :data:`GraphFactory`.

    Returns
    -------
    nx.Graph
        Undirected graph with integer node labels ``0 .. n_agents - 1``.

    Raises
    ------
    FileNotFoundError
        If ``path`` does not exist.
    ValueError
        If the loaded node count does not match ``n_agents``.
    """
    del seed
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"Edge-list file not found: {file_path}")

    raw_graph = nx.read_edgelist(
        file_path,
        comments=comments,
        delimiter=delimiter,
        create_using=nx.Graph,
    )
    raw_graph.remove_edges_from(nx.selfloop_edges(raw_graph))
    graph = nx.convert_node_labels_to_integers(raw_graph, ordering="sorted")

    if graph.number_of_nodes() != n_agents:
        raise ValueError(
            f"Expected {n_agents} nodes from config, but {file_path.name} "
            f"contains {graph.number_of_nodes()} nodes."
        )

    return graph