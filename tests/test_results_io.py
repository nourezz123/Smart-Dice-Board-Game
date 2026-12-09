"""Save/load round-trip for experiment runs (Stage 4)."""

import numpy as np

from src.results_io import load_log, load_logs, load_policy, load_summaries, run_done, run_paths, save_run
from src.train import TrainLog


def _log() -> TrainLog:
    return TrainLog(
        reward=np.array([1.0, 2.0, 3.0]), moves=np.array([5, 4, 3]), success=np.array([False, True, True]),
        epsilon=np.array([1.0, 0.5, 0.1]), eval_episode=[1, 3], eval_success=[0.5, 1.0],
        eval_moves=[9.0, 3.0], eval_reward=[0.0, 80.0], q=np.zeros((4, 7)),
        timesteps=np.array([5, 9, 12]), eval_timestep=[5, 12],
    )


def test_round_trip(tmp_path) -> None:
    """Everything saved comes back equal; run_done flips to True."""
    assert not run_done(tmp_path, 1, "qlearning", 0)
    save_run(tmp_path, 1, "qlearning", 0, _log(), {"board_id": 1, "algo": "qlearning", "seed": 0, "gap": 0}, {1: 2, 2: 5, 3: 6})
    assert run_done(tmp_path, 1, "qlearning", 0)
    npz, _ = run_paths(tmp_path, 1, "qlearning", 0)
    log = load_log(npz)
    assert list(log.moves) == [5, 4, 3] and list(log.success) == [False, True, True]
    assert log.eval_episode == [1, 3] and log.eval_timestep == [5, 12]
    assert log.q.shape == (4, 7) and list(log.timesteps) == [5, 9, 12]
    assert load_policy(npz) == {1: 2, 2: 5, 3: 6}


def test_load_logs_and_summaries_filter(tmp_path) -> None:
    """load_logs groups by algorithm (names with underscores work); summaries filter by board."""
    for algo in ("sarsa", "expected_sarsa"):
        for seed in (0, 1):
            save_run(tmp_path, 2, algo, seed, _log(), {"board_id": 2, "algo": algo, "seed": seed})
    save_run(tmp_path, 1, "sarsa", 0, _log(), {"board_id": 1, "algo": "sarsa", "seed": 0})
    logs = load_logs(tmp_path, 2)
    assert set(logs) == {"sarsa", "expected_sarsa"} and len(logs["expected_sarsa"]) == 2
    assert len(load_summaries(tmp_path, boards=[2])) == 4
    assert len(load_summaries(tmp_path, boards=[2], algos=["sarsa"])) == 2
