"""Tests for the Stage 6a reward-shaping experiment code."""

from types import SimpleNamespace

from src.boards import get_board
from src.config import REWARD_PRESETS
from src.env import DiceBoardEnv
from src.extensions.shaping import PRESETS, loop_board, reward_cycle_report, run_preset, sustained_success_episode


def test_presets_exist_and_differ():
    for p in PRESETS:
        assert p in REWARD_PRESETS
    assert REWARD_PRESETS["high_penalty"]["snake"] == -50 and REWARD_PRESETS["step_cost_heavy"]["step"] == -5


def test_shaped_bonus_only_on_valid_moves():
    env = DiceBoardEnv(get_board(1), "shaped", seed=0)
    env.reset()
    _, r, _, info = env.step(1)  # 1 -> 2, normal move: -1 + 0.1 * 1
    assert abs(r - (-1 + 0.1)) < 1e-9
    env.state = 29
    _, r, _, info = env.step(6)  # invalid: no bonus
    assert info["invalid"] and r == -10.0


def test_sustained_success_episode():
    log = SimpleNamespace(eval_episode=[50, 100, 150, 200], eval_success=[0.5, 1.0, 0.8, 1.0])
    assert sustained_success_episode(log) == 200
    log2 = SimpleNamespace(eval_episode=[50, 100], eval_success=[1.0, 1.0])
    assert sustained_success_episode(log2) == 50
    assert sustained_success_episode(SimpleNamespace(eval_episode=[], eval_success=[])) is None


def test_original_board3_has_reward_cycle():
    rep = reward_cycle_report()
    assert rep["board3_original_87to24"]["initial"] is True
    assert rep["board3"]["initial"] is False
    assert loop_board().snakes[87] == 24


def test_run_preset_small():
    out = run_preset(get_board(1), 1, "qlearning", "initial", 0, episodes=400)
    assert out["final_success"] >= 0.9 and out["gap_vs_bfs"] >= -1e-9
    assert {"game_ladders", "game_snakes", "sustained_episode"} <= set(out)
