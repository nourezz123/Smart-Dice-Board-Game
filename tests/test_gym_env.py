"""Gymnasium wrapper tests (Stage 2B)."""

import numpy as np

from src.boards import get_board
from src.env import DiceBoardEnv
from src.gym_env import DiceBoardGymEnv


def test_both_check_env_all_boards() -> None:
    """Both gymnasium and SB3 check_env pass on all 3 boards."""
    from gymnasium.utils.env_checker import check_env as gym_check
    from stable_baselines3.common.env_checker import check_env as sb3_check

    for board_id in (1, 2, 3):
        env = DiceBoardGymEnv(get_board(board_id), seed=0)
        gym_check(env)
        sb3_check(env)


def test_wrapper_matches_core() -> None:
    """Same action script gives identical states/rewards in both envs."""
    board = get_board(1)
    core = DiceBoardEnv(board, seed=0)
    wrap = DiceBoardGymEnv(board, seed=0)
    core.reset()
    obs, _ = wrap.reset(seed=0)
    assert obs == 0
    rng = np.random.default_rng(0)
    for _ in range(20):
        dice = int(rng.integers(1, 7))
        s2, r, done_c, info_c = core.step(dice)
        obs2, r2, term, trunc, info_w = wrap.step(dice - 1)
        assert obs2 == s2 - 1
        assert r2 == r
        assert info_w["dice"] == dice
        assert info_w["event"] == info_c["event"]
        assert info_w["invalid"] == info_c["invalid"]
        assert (term or trunc) == done_c
        if done_c:
            break


def test_terminated_vs_truncated() -> None:
    """Goal -> terminated; timeout -> truncated with is_success False/True."""
    board = get_board(1)
    env = DiceBoardGymEnv(board, seed=0)
    env.reset()
    env.core.state = board.n - 1
    _, _, term, trunc, info = env.step(0)  # dice 1 -> goal
    assert term is True and trunc is False
    assert info["is_success"] is True
    env2 = DiceBoardGymEnv(board, max_steps=1, seed=0)
    env2.reset()
    _, _, term2, trunc2, info2 = env2.step(0)
    # One normal move with max_steps=1 and no goal -> truncated.
    if env2.core.state != board.n:
        assert trunc2 is True and term2 is False
        assert info2["is_success"] is False


def test_action_mapping_and_obs_range() -> None:
    """Action index i means dice i+1; obs is 0-based and in range."""
    board = get_board(2)
    env = DiceBoardGymEnv(board, seed=0)
    obs, _ = env.reset()
    assert obs == 0
    assert env.observation_space.n == board.n
    assert env.action_space.n == 6
    for idx in range(6):
        env.reset()
        obs2, _, _, _, info = env.step(idx)
        assert info["dice"] == idx + 1
        assert 0 <= obs2 < board.n


def test_same_seed_same_trajectory() -> None:
    """Same seed gives the same trajectory."""
    board = get_board(3)
    trajs = []
    for _ in range(2):
        env = DiceBoardGymEnv(board, seed=7)
        obs, _ = env.reset(seed=7)
        traj = []
        for a in [0, 5, 2, 4, 1]:
            obs, r, term, trunc, _ = env.step(a)
            traj.append((obs, r, term, trunc))
            if term or trunc:
                break
        trajs.append(traj)
    assert trajs[0] == trajs[1]
