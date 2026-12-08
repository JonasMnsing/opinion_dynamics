"""Unit tests for opinion_dynamics.simulation."""

from __future__ import annotations

import numpy as np
import pytest

from opinion_dynamics.graphs import connected_erdos_renyi, small_world_graph
from opinion_dynamics.model import ModelConfig
from opinion_dynamics.simulation import run_ensemble, run_trajectory
from tests.conftest import complete_graph_factory


class TestRunTrajectory:
    def test_records_step_zero_and_measure_every_intervals(self) -> None:
        config = ModelConfig(n_agents=10, beta=np.inf)
        result = run_trajectory(
            config,
            complete_graph_factory,
            max_steps=10,
            measure_every=3,
            max_corr_distance=2,
            seed=42,
        )

        # Always includes step 0, multiples of measure_every, and final step
        np.testing.assert_array_equal(result.steps, [0, 3, 6, 9, 10])
        assert result.stopped_at == 10
        assert result.magnetization.shape == (5,)
        assert result.opinions is not None
        assert result.opinions.shape == (5, 10)
        assert result.spatial_correlation is not None
        assert result.spatial_correlation.shape == (5, 3)

    def test_zero_max_steps_records_initial_state_only(self) -> None:
        config = ModelConfig(n_agents=6, beta=np.inf)
        result = run_trajectory(
            config, complete_graph_factory, max_steps=0, seed=7
        )

        np.testing.assert_array_equal(result.steps, [0])
        assert result.stopped_at == 0
        assert result.magnetization.shape == (1,)

    def test_disable_optional_recordings(self) -> None:
        config = ModelConfig(n_agents=8, beta=np.inf)
        result = run_trajectory(
            config,
            complete_graph_factory,
            max_steps=5,
            record_opinions=False,
            record_correlation=False,
            seed=1,
        )

        assert result.opinions is None
        assert result.spatial_correlation is None
        assert result.magnetization.shape == (6,)

    def test_stop_on_consensus_terminates_early_on_k2(self) -> None:
        config = ModelConfig(
            n_agents=2,
            beta=np.inf,
            p_noise=0.0,
            pressure_range=(1.0, 1.0),
            support_range=(1.0, 1.0),
        )
        # On K_2 with equal pressure/support, consensus is guaranteed at step <= 1
        result = run_trajectory(
            config,
            connected_erdos_renyi,
            graph_kwargs={"p": 1.0},
            max_steps=50,
            stop_on_consensus=True,
            seed=42,
        )

        assert result.reached_consensus is True
        assert result.stopped_at <= 1
        assert abs(result.magnetization[-1]) == pytest.approx(1.0)

    def test_reproducible_trajectory_with_same_seed(self) -> None:
        config = ModelConfig(n_agents=12, beta=2.0, p_noise=0.1)
        r1 = run_trajectory(
            config, small_world_graph, graph_kwargs={"k": 4, "beta": 0.2}, max_steps=30, seed=99
        )
        r2 = run_trajectory(
            config, small_world_graph, graph_kwargs={"k": 4, "beta": 0.2}, max_steps=30, seed=99
        )

        np.testing.assert_array_equal(r1.magnetization, r2.magnetization)
        np.testing.assert_array_equal(r1.opinions, r2.opinions)
        np.testing.assert_array_equal(r1.spatial_correlation, r2.spatial_correlation)

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"max_steps": -1},
            {"measure_every": 0},
            {"consensus_tol": -1e-6},
        ],
    )
    def test_invalid_arguments_raise_value_error(self, kwargs: dict) -> None:
        config = ModelConfig(n_agents=4)
        with pytest.raises(ValueError):
            run_trajectory(config, complete_graph_factory, **kwargs)


class TestRunEnsemble:
    def test_serial_and_parallel_produce_identical_results(self) -> None:
        """SeedSequence spawning guarantees identical outputs for 1 vs. N processes."""
        config = ModelConfig(n_agents=12, beta=np.inf, p_noise=0.05)
        common_kwargs = {
            "graph_kwargs": {"k": 4, "beta": 0.2},
            "n_runs": 4,
            "max_steps": 25,
            "measure_every": 5,
            "record_opinions": True,
            "seed": 12345,
        }

        serial = run_ensemble(config, small_world_graph, n_processes=1, **common_kwargs)
        parallel = run_ensemble(config, small_world_graph, n_processes=2, **common_kwargs)

        assert len(serial.trajectories) == 4
        assert serial.consensus_rate == parallel.consensus_rate
        np.testing.assert_array_equal(serial.stop_times, parallel.stop_times)

        for t_ser, t_par in zip(serial.trajectories, parallel.trajectories, strict=True):
            np.testing.assert_array_equal(t_ser.steps, t_par.steps)
            np.testing.assert_array_equal(t_ser.magnetization, t_par.magnetization)
            np.testing.assert_array_equal(t_ser.opinions, t_par.opinions)
            np.testing.assert_array_equal(
                t_ser.spatial_correlation, t_par.spatial_correlation
            )

    def test_ensemble_consensus_rate_and_stop_times(self) -> None:
        config = ModelConfig(
            n_agents=2,
            beta=np.inf,
            p_noise=0.0,
            pressure_range=(1.0, 1.0),
            support_range=(1.0, 1.0),
        )
        ensemble = run_ensemble(
            config,
            connected_erdos_renyi,
            graph_kwargs={"p": 1.0},
            n_runs=6,
            max_steps=20,
            stop_on_consensus=True,
            seed=7,
        )

        assert ensemble.consensus_rate == pytest.approx(1.0)
        assert ensemble.stop_times.shape == (6,)
        assert np.all(ensemble.stop_times <= 1)

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"n_runs": 0},
            {"n_processes": 0},
        ],
    )
    def test_invalid_ensemble_arguments_raise_value_error(self, kwargs: dict) -> None:
        config = ModelConfig(n_agents=4)
        with pytest.raises(ValueError):
            run_ensemble(config, small_world_graph, **kwargs)