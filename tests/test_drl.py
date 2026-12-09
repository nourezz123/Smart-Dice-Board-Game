"""SB3 DRL tests (Stage 2B)."""

import numpy as np
import pytest

from src.boards import get_board
from src.drl import action_probs, load_model, make_model, policy_dict, q_values, save_model, train_drl
from src.gym_env import DiceBoardGymEnv


def test_drl_no_bfs_import() -> None:
    """drl.py must not import bfs."""
    import ast
    import pathlib

    src = pathlib.Path(__file__).resolve().parent.parent / "src" / "drl.py"
    tree = ast.parse(src.read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                assert "bfs" not in a.name
        if isinstance(node, ast.ImportFrom):
            assert node.module is None or "bfs" not in node.module


@pytest.mark.parametrize("algo", ["dqn", "ppo", "a2c"])
def test_smoke_run_each_algo(algo: str) -> None:
    """~1k-timestep smoke run works and logs have consistent lengths."""
    _, log = train_drl(algo, board_id=1, total_timesteps=1_000, seed=0, eval_every_steps=500)
    assert len(log.reward) == len(log.moves) == len(log.success)
    assert len(log.reward) > 0
    assert len(log.eval_success) >= 1
    assert len(log.eval_timestep) == len(log.eval_success)
    assert log.timesteps is not None and len(log.timesteps) == len(log.reward)


@pytest.mark.parametrize("algo", ["dqn", "ppo", "a2c"])
def test_save_load_identical_predictions(algo: str, tmp_path) -> None:
    """Save then load gives identical deterministic predictions."""
    from src.config import DRL_HPARAMS  # noqa: F401 (ensure config loads)

    board = get_board(1)
    env = DiceBoardGymEnv(board, seed=0)
    model = make_model(algo, env, seed=0)
    path = tmp_path / f"{algo}_model"
    save_model(model, str(path))
    loaded = load_model(algo, str(path), env=env)
    for obs in [0, 5, 10]:
        a1, _ = model.predict(obs, deterministic=True)
        a2, _ = loaded.predict(obs, deterministic=True)
        assert int(np.asarray(a1).flatten()[0]) == int(np.asarray(a2).flatten()[0])
    if algo == "dqn":
        q = q_values(model, 1)
        assert q.shape == (6,)
    else:
        p = action_probs(model, 1)
        assert p.shape == (6,)
        assert abs(float(np.sum(p)) - 1.0) < 1e-5
    assert len(policy_dict(model, board)) == board.n


@pytest.mark.parametrize("algo", ["dqn", "ppo", "a2c"])
def test_drl_step_callback_actions(algo: str) -> None:
    """DRL step_callback gets the dice taken and consistent squares."""
    board = get_board(1)
    jumps = {**board.snakes, **board.ladders}
    seen: list[tuple] = []

    def cb(ep: int, step: int, s: int, a: int, r: float, s2: int, done: bool, model) -> None:  # type: ignore[no-untyped-def]
        seen.append((int(ep), int(step), int(s), int(a), float(r), int(s2), bool(done)))

    train_drl(algo, board_id=1, total_timesteps=500, seed=0, eval_every_steps=10_000, step_callback=cb)
    assert len(seen) > 0
    for i, (ep, step, s, a, r, s2, done) in enumerate(seen):
        assert 1 <= a <= 6, f"{algo}: dice {a} out of range"
        assert 1 <= s <= board.n and 1 <= s2 <= board.n
        if s + a > board.n:
            assert s2 == s, f"{algo}: invalid move must stay, got {s}+{a}->{s2}"
        else:
            assert s2 == jumps.get(s + a, s + a), f"{algo}: bad transition {s}+{a}->{s2}"
        if i + 1 < len(seen):
            ep2, _, s_next, *_ = seen[i + 1]
            if not done:
                assert s_next == s2 and ep2 == ep
            else:
                assert s_next == 1


@pytest.mark.slow
def test_dqn_board1_reaches_95() -> None:
    """DQN on Board 1 reaches >= 95% greedy success within budget."""
    from src.config import DRL_TIMESTEPS_BY_BOARD

    total = int(DRL_TIMESTEPS_BY_BOARD[1])
    model, _ = train_drl("dqn", board_id=1, total_timesteps=total, seed=0)
    board = get_board(1)
    pol = policy_dict(model, board)
    from src.env import DiceBoardEnv
    from src.evaluate import evaluate_policy

    res = evaluate_policy(DiceBoardEnv(board, seed=999), pol, games=100, greedy=True)
    assert res["success_rate"] >= 0.95
