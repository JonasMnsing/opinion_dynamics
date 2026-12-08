"""Social Impact opinion dynamics simulations on complex networks."""

from opinion_dynamics.graphs import (
    connected_erdos_renyi,
    scale_free_graph,
    small_world_graph,
)
from opinion_dynamics.model import ModelConfig, SocialImpactModel
from opinion_dynamics.observables import (
    average_opinion,
    precompute_distance_pairs,
    spatial_correlation,
)
from opinion_dynamics.simulation import (
    EnsembleResult,
    TrajectoryResult,
    run_ensemble,
    run_trajectory,
)

__all__ = [
    "EnsembleResult",
    "ModelConfig",
    "SocialImpactModel",
    "TrajectoryResult",
    "average_opinion",
    "connected_erdos_renyi",
    "precompute_distance_pairs",
    "run_ensemble",
    "run_trajectory",
    "scale_free_graph",
    "small_world_graph",
    "spatial_correlation",
]