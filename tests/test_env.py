"""Environment tests (Stage 1)."""

import numpy as np
import pytest

from src.boards import BOARDS, BoardConfig, get_board, random_board, validate_board
from src.config import REWARD_PRESETS
from src.env import DiceBoardEnv


def test_start_state_is_1() -> None:
    """Reset returns square 1 on every board."""
    for board_id in (1, 2, 3):
        env = DiceBoardEnv(get_board(board_id), seed=0)
        assert env.reset() == 1
        assert env.state == 1


def test_ladder_and_snake_transitions_all_boards() -> None:
    """Each ladder goes up (+20) and each snake goes down (-20)."""
    for board_id in (1, 2, 3):
        board = get_board(board_id)
        for start, end in board.ladders.items():
            env = DiceBoardEnv(board, seed=0)
            # Reach `start` via reset then teleport-adjacent setup:
            # place token at start - dice and roll exact dice.
            env.reset()
            env.state = start - 1  # target = start with dice 1
            s2, r, done, info = env.step(1)
            assert s2 == end
            assert info["event"] == "ladder" or end == board.n and info["event"] == "goal"
            if end != board.n:
                assert r == 20.0
        for start, end in board.snakes.items():
            env = DiceBoardEnv(board, seed=0)
            env.reset()
            env.state = start - 1
            s2, r, done, info = env.step(1)
            assert s2 == end
            assert info["event"] == "snake"
            assert r == -20.0


def test_invalid_move_unchanged_and_penalty() -> None:
    """target > N leaves state unchanged with -10 and continues."""
    board = get_board(1)  # N=30
    env = DiceBoardEnv(board, seed=0)
    env.reset()
    env.state = 29
    s2, r, done, info = env.step(6)  # 29+6=35 > 30
    assert s2 == 29
    assert r == -10.0
    assert info["invalid"] is True
    assert info["event"] == "invalid"
    assert done is False
    assert info["timeout"] is False


def test_exact_landing_ends_game() -> None:
    """Exact landing on N gives +100, done, goal event."""
    board = get_board(1)
    env = DiceBoardEnv(board, seed=0)
    env.reset()
    env.state = 28
    s2, r, done, info = env.step(2)
    assert s2 == 30
    assert r == 100.0
    assert done is True
    assert info["event"] == "goal"


def test_timeout_flag() -> None:
    """steps >= max_steps ends the episode with timeout=True."""
    board = get_board(1)
    env = DiceBoardEnv(board, max_steps=3, seed=0)
    env.reset()
    done = False
    info: dict = {}
    for _ in range(3):
        _, _, done, info = env.step(1)
    assert done is True
    assert info["timeout"] is True


def test_seed_reproducibility() -> None:
    """Same seed gives the same trajectory under a fixed action script."""
    actions = [1, 6, 3, 2, 5, 4, 1, 1]
    trajs = []
    for _ in range(2):
        env = DiceBoardEnv(get_board(2), seed=123)
        env.reset()
        traj = [env.step(a) for a in actions]
        trajs.append([(s, r, d) for s, r, d, _ in traj])
    assert trajs[0] == trajs[1]


def test_invalid_action_raises() -> None:
    """Actions outside 1..6 raise ValueError."""
    env = DiceBoardEnv(get_board(1), seed=0)
    env.reset()
    for bad in (0, 7, -1):
        with pytest.raises(ValueError):
            env.step(bad)


def test_every_reward_preset() -> None:
    """All presets in config construct an env and produce expected goal reward."""
    for name, preset in REWARD_PRESETS.items():
        env = DiceBoardEnv(get_board(1), rewards=name, seed=0)
        env.reset()
        env.state = 29
        _, r, done, info = env.step(1)
        assert done is True
        expected = float(preset["goal"]) + float(preset.get("progress_coef", 0.0)) * 1
        assert r == expected
        assert info["event"] == "goal"


def test_sparse_preset_zero_step() -> None:
    """Sparse preset gives 0 for normal moves."""
    env = DiceBoardEnv(get_board(1), rewards="sparse", seed=0)
    env.reset()
    _, r, _, info = env.step(1)  # 1 -> 2 (ladder 2 only on board 3; board 1: normal)
    assert info["event"] == "normal"
    assert r == 0.0


def test_boards_validate() -> None:
    """All fixed boards pass validation."""
    for board_id in (1, 2, 3):
        validate_board(get_board(board_id))


def test_random_board_valid() -> None:
    """random_board output passes validation and is reproducible."""
    rng1 = np.random.default_rng(0)
    rng2 = np.random.default_rng(0)
    b1 = random_board(30, 3, 3, rng1)
    b2 = random_board(30, 3, 3, rng2)
    assert b1 == b2
    validate_board(b1)


def test_validate_board_rejects_bad() -> None:
    """Chained jumps and start-at-1 are rejected."""
    with pytest.raises(ValueError):
        validate_board(BoardConfig(n=10, snakes={}, ladders={1: 5}))
    with pytest.raises(ValueError):  # chain: 2->5 and 5->8
        validate_board(BoardConfig(n=10, snakes={}, ladders={2: 5, 5: 8}))
    with pytest.raises(ValueError):  # snake must go down
        validate_board(BoardConfig(n=10, snakes={3: 7}, ladders={}))
    assert 1 in BOARDS and 2 in BOARDS and 3 in BOARDS
