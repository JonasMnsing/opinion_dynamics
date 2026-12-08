"""Single-trajectory and parallel ensemble runners."""

from __future__ import annotations

import multiprocessing as mp
from dataclasses import dataclass
from typing import Any

import numpy as np

from opinion_dynamics.graphs import GraphFactory, SeedLike
from opinion_dynamics.model import ModelConfig, SocialImpactModel
from opinion_dynamics.observables import precompute_distance_pairs, spatial_correlation


@dataclass
class TrajectoryResult:
    """Recorded time series of a single simulation trajectory.

    Attributes
    ----------
    steps : np.ndarray
        1D integer array of recorded update steps (starting at ``0``).
    magnetization : np.ndarray
        1D float array of average opinion at each recorded step.
    opinions : np.ndarray or None
        2D float array of shape ``(n_recorded, n_agents)`` if recorded.
    spatial_correlation : np.ndarray or None
        2D float array of shape ``(n_recorded, max_corr_distance + 1)`` if recorded.
    stopped_at : int
        Final update step reached by the simulation.
    reached_consensus : bool
        Whether the consensus threshold was satisfied.
    """

    steps: np.ndarray
    magnetization: np.ndarray
    opinions: np.ndarray | None
    spatial_correlation: np.ndarray | None
    stopped_at: int
    reached_consensus: bool


@dataclass
class EnsembleResult:
    """Aggregated results of multiple independent trajectories.

    Attributes
    ----------
    trajectories : list[TrajectoryResult]
        Individual trajectory results.
    stop_times : np.ndarray
        1D integer array of final step counts across runs.
    consensus_rate : float
        Fraction of runs that reached consensus.
    """

    trajectories: list[TrajectoryResult]
    stop_times: np.ndarray
    consensus_rate: float


def run_trajectory(
    config: ModelConfig,
    graph_fn: GraphFactory,
    *,
    graph_kwargs: dict[str, Any] | None = None,
    max_steps: int = 1_000,
    measure_every: int = 1,
    stop_on_consensus: bool = False,
    consensus_tol: float = 1e-6,
    record_opinions: bool = True,
    record_correlation: bool = True,
    max_corr_distance: int | None = 5,
    seed: SeedLike = None,
) -> TrajectoryResult:
    """Run a single social impact dynamics trajectory.

    Parameters
    ----------
    config : ModelConfig
        Model parameter configuration.
    graph_fn : GraphFactory
        Network generator function.
    graph_kwargs : dict[str, Any] or None, optional
        Extra keyword arguments for ``graph_fn``.
    max_steps : int, default=1_000
        Maximum number of single-agent asynchronous updates.
    measure_every : int, default=1
        Record observables every ``measure_every`` updates (step ``0`` and the
        final step are always recorded).
    stop_on_consensus : bool, default=False
        Stop early once ``|magnetization|`` is within ``consensus_tol`` of ``1.0``.
    consensus_tol : float, default=1e-6
        Absolute tolerance for consensus detection.
    record_opinions : bool, default=True
        Store full opinion vectors at each recorded step. Disable to save memory
        in large ensembles.
    record_correlation : bool, default=True
        Compute and store spatial correlations ``C(d)`` at each recorded step.
    max_corr_distance : int or None, default=5
        Maximum graph distance ``d`` for spatial correlation. If None, uses the
        maximum finite distance in the graph.
    seed : int, SeedSequence, Generator, or None, optional
        Random seed for full reproducibility.

    Returns
    -------
    TrajectoryResult
        Recorded observables and termination metadata.
    """
    if max_steps < 0:
        raise ValueError(f"max_steps must be non-negative, got {max_steps}.")
    if measure_every < 1:
        raise ValueError(f"measure_every must be at least 1, got {measure_every}.")
    if consensus_tol < 0.0:
        raise ValueError(f"consensus_tol must be non-negative, got {consensus_tol}.")

    model = SocialImpactModel(
        config=config,
        graph_fn=graph_fn,
        graph_kwargs=graph_kwargs,
        seed=seed,
    )

    distance_pairs = (
        precompute_distance_pairs(model.dist_matrix, max_distance=max_corr_distance)
        if record_correlation
        else None
    )

    steps: list[int] = []
    mag_list: list[float] = []
    opinion_list: list[np.ndarray] = []
    corr_list: list[np.ndarray] = []

    def _record(step_idx: int, mag: float) -> None:
        steps.append(step_idx)
        mag_list.append(mag)
        if record_opinions:
            opinion_list.append(model.opinions.copy())
        if distance_pairs is not None:
            corr_list.append(spatial_correlation(model.opinions, distance_pairs))

    # Record initial state at t = 0
    m = model.average_opinion()
    reached_consensus = bool(np.isclose(abs(m), 1.0, atol=consensus_tol))
    _record(0, m)

    stopped_at = 0
    if not (stop_on_consensus and reached_consensus):
        for t in range(1, max_steps + 1):
            model.step()
            stopped_at = t
            m = model.average_opinion()
            reached_consensus = bool(np.isclose(abs(m), 1.0, atol=consensus_tol))

            should_stop = stop_on_consensus and reached_consensus
            if t % measure_every == 0 or should_stop or t == max_steps:
                _record(t, m)

            if should_stop:
                break

    return TrajectoryResult(
        steps=np.array(steps, dtype=int),
        magnetization=np.array(mag_list, dtype=float),
        opinions=np.array(opinion_list, dtype=float) if record_opinions else None,
        spatial_correlation=(
            np.array(corr_list, dtype=float) if record_correlation else None
        ),
        stopped_at=stopped_at,
        reached_consensus=reached_consensus,
    )


def _run_worker(task: dict[str, Any]) -> TrajectoryResult:
    """Top-level multiprocessing worker executing one trajectory."""
    return run_trajectory(**task)


def run_ensemble(
    config: ModelConfig,
    graph_fn: GraphFactory,
    *,
    graph_kwargs: dict[str, Any] | None = None,
    n_runs: int = 50,
    max_steps: int = 1_000,
    measure_every: int = 1,
    stop_on_consensus: bool = False,
    consensus_tol: float = 1e-6,
    record_opinions: bool = False,
    record_correlation: bool = True,
    max_corr_distance: int | None = 5,
    n_processes: int | None = None,
    seed: int | np.random.SeedSequence | None = None,
) -> EnsembleResult:
    """Run an ensemble of independent trajectories (serially or in parallel).

    Uses :class:`numpy.random.SeedSequence` spawning so serial and parallel
    executions produce identical results for the same ``seed``.

    Parameters
    ----------
    config : ModelConfig
        Model parameter configuration shared across runs.
    graph_fn : GraphFactory
        Network generator function (must be picklable when ``n_processes > 1``).
    graph_kwargs : dict[str, Any] or None, optional
        Extra keyword arguments for ``graph_fn``.
    n_runs : int, default=50
        Number of independent trajectories.
    max_steps : int, default=1_000
        Maximum asynchronous updates per trajectory.
    measure_every : int, default=1
        Recording interval in update steps.
    stop_on_consensus : bool, default=False
        Whether to stop each trajectory upon reaching consensus.
    consensus_tol : float, default=1e-6
        Absolute tolerance for consensus detection.
    record_opinions : bool, default=False
        Whether to keep full opinion trajectories (disabled by default to bound
        memory usage in large ensembles).
    record_correlation : bool, default=True
        Whether to record spatial correlations ``C(d)``.
    max_corr_distance : int or None, default=5
        Maximum graph distance for spatial correlations.
    n_processes : int or None, optional
        Number of worker processes. If None or 1, runs serially.
    seed : int, SeedSequence, or None, optional
        Master seed from which independent per-run seeds are spawned.

    Returns
    -------
    EnsembleResult
        Collection of trajectories and summary statistics.
    """
    if n_runs < 1:
        raise ValueError(f"n_runs must be at least 1, got {n_runs}.")
    if n_processes is not None and n_processes < 1:
        raise ValueError(f"n_processes must be at least 1, got {n_processes}.")

    seed_seq = (
        seed if isinstance(seed, np.random.SeedSequence) else np.random.SeedSequence(seed)
    )
    child_seeds = seed_seq.spawn(n_runs)

    tasks = [
        {
            "config": config,
            "graph_fn": graph_fn,
            "graph_kwargs": graph_kwargs,
            "max_steps": max_steps,
            "measure_every": measure_every,
            "stop_on_consensus": stop_on_consensus,
            "consensus_tol": consensus_tol,
            "record_opinions": record_opinions,
            "record_correlation": record_correlation,
            "max_corr_distance": max_corr_distance,
            "seed": child_seed,
        }
        for child_seed in child_seeds
    ]

    if n_processes is not None and n_processes > 1:
        with mp.Pool(processes=n_processes) as pool:
            trajectories = pool.map(_run_worker, tasks)
    else:
        trajectories = [_run_worker(task) for task in tasks]

    stop_times = np.array([traj.stopped_at for traj in trajectories], dtype=int)
    consensus_rate = float(
        np.mean([traj.reached_consensus for traj in trajectories])
    )

    return EnsembleResult(
        trajectories=trajectories,
        stop_times=stop_times,
        consensus_rate=consensus_rate,
    )