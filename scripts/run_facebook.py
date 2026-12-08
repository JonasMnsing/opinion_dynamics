"""Run the Social Impact Model on the Facebook ego-network and save results."""

from __future__ import annotations

import argparse
from pathlib import Path

import networkx as nx
import numpy as np

from opinion_dynamics.graphs import load_edgelist_graph
from opinion_dynamics.model import ModelConfig
from opinion_dynamics.simulation import run_trajectory


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Simulate Social Impact dynamics on facebook_graph.txt."
    )
    parser.add_argument(
        "--graph-path",
        type=Path,
        default=Path("data/facebook_graph.txt"),
        help="Path to the edge-list file.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/facebook_simulation.npz"),
        help="Output .npz file path for simulation results.",
    )
    parser.add_argument("--alpha", type=float, default=2.0, help="Distance decay exponent.")
    parser.add_argument(
        "--beta",
        type=float,
        default=np.inf,
        help="Gain parameter (default: inf for discrete flips).",
    )
    parser.add_argument("--p-noise", type=float, default=0.0, help="Uniform noise half-width.")
    parser.add_argument(
        "--self-support",
        type=float,
        default=0.0,
        help="Self-reinforcement weight (e.g. 1.0-2.5 stabilizes local clusters).",
    )
    parser.add_argument(
        "--distance-cutoff",
        type=int,
        default=6,
        help="Maximum shortest-path distance included in social impact.",
    )
    parser.add_argument(
        "--sweeps",
        type=int,
        default=25,
        help="Number of Monte Carlo sweeps (1 sweep = N asynchronous updates).",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    preview = nx.read_edgelist(args.graph_path, comments="#")
    n_agents = preview.number_of_nodes()
    n_edges = preview.number_of_edges()
    print(f"Loaded {args.graph_path}: N={n_agents} nodes, E={n_edges} edges")

    config = ModelConfig(
        n_agents=n_agents,
        alpha=args.alpha,
        beta=args.beta,
        p_noise=args.p_noise,
        distance_cutoff=args.distance_cutoff,
        self_support=args.self_support,
    )

    max_steps = args.sweeps * n_agents
    print(f"Running up to {args.sweeps} sweeps ({max_steps:,} updates)...")

    result = run_trajectory(
        config=config,
        graph_fn=load_edgelist_graph,
        graph_kwargs={"path": args.graph_path},
        max_steps=max_steps,
        measure_every=n_agents,
        stop_on_consensus=True,
        record_opinions=True,
        max_corr_distance=5,
        seed=args.seed,
    )

    assert result.opinions is not None
    assert result.spatial_correlation is not None

    print(f"\nFinished at step {result.stopped_at:,} (consensus={result.reached_consensus})")
    print(f"Initial magnetization m(0):   {result.magnetization[0]:+.4f}")
    print(f"Final magnetization   m(end): {result.magnetization[-1]:+.4f}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output,
        steps=result.steps,
        magnetization=result.magnetization,
        opinions_initial=result.opinions[0],
        opinions_final=result.opinions[-1],
        spatial_correlation=result.spatial_correlation,
        n_agents=n_agents,
        alpha=args.alpha,
        beta=args.beta,
        p_noise=args.p_noise,
        self_support=args.self_support,
    )
    print(f"Saved simulation data to {args.output}")


if __name__ == "__main__":
    main()