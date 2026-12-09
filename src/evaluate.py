"""Evaluation helpers (Stage 2). May import bfs (agents/train may not)."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np

from src.bfs import distance_to_goal, shortest_path
from src.boards import BoardConfig
from src.env import DiceBoardEnv


def _action_from(agent_or_policy: Any, state: int, greedy: bool = True) -> int:
    """Resolve one action from an agent, dict policy, or callable."""
    if hasattr(agent_or_policy, "select_action"):
        return int(agent_or_policy.select_action(state, greedy=greedy))
    if isinstance(agent_or_policy, dict):
        return int(agent_or_policy[state])
    if callable(agent_or_policy):
        return int(agent_or_policy(state))
    raise ValueError(f"Cannot get action from {type(agent_or_policy)}")


def evaluate_policy(env: DiceBoardEnv, agent_or_policy: Any, games: int = 100, greedy: bool = True) -> dict:
    """Run games and return success/moves/reward stats.

    Returns dict with success_rate, avg_moves, avg_moves_success, avg_reward.
    """
    wins = 0
    total_moves = 0
    total_reward = 0.0
    succ_moves = 0
    for _ in range(games):
        env.reset()
        done = False
        m = 0
        g = 0.0
        while not done:
            s = env.state
            a = _action_from(agent_or_policy, s, greedy=greedy)
            _, r, done, _ = env.step(a)
            m += 1
            g += float(r)
        total_moves += m
        total_reward += g
        if env.state == env.n:
            wins += 1
            succ_moves += m
    n = max(1, games)
    return {
        "success_rate": wins / n,
        "avg_moves": total_moves / n,
        "avg_moves_success": (succ_moves / wins) if wins else float("nan"),
        "avg_reward": total_reward / n,
    }


def play_episode(env: DiceBoardEnv, policy_fn: Callable[[int], int], record: bool = True) -> list[tuple]:
    """Play one episode; return [(s, a, r, s2, done, info)] if record else []."""
    env.reset()
    traj: list[tuple] = []
    done = False
    while not done:
        s = env.state
        a = int(policy_fn(s))
        s2, r, done, info = env.step(a)
        if record:
            traj.append((s, a, float(r), s2, bool(done), dict(info)))
    return traj


def compare_with_bfs(board: BoardConfig, agent: Any) -> dict:
    """Compare the greedy policy from square 1 with the BFS optimum."""
    opt_moves, _ = shortest_path(board)
    dist = distance_to_goal(board)
    jumps = {**board.snakes, **board.ladders}
    # Greedy actions per square.
    if hasattr(agent, "greedy_policy"):
        greedy = agent.greedy_policy()
    elif isinstance(agent, dict):
        greedy = agent
    else:
        raise ValueError("compare_with_bfs needs an agent with greedy_policy() or a dict policy")
    # Learned path from square 1 (None on loop/timeout).
    env = DiceBoardEnv(board, seed=0)
    env.reset()
    seen: set[int] = set()
    learned: int | None = None
    for steps in range(10 * board.n):
        s = env.state
        if s == board.n:
            learned = steps
            break
        if s in seen:
            break
        seen.add(s)
        a = int(greedy[s])
        _, _, done, info = env.step(a)
        if done and not info.get("timeout", False) and env.state == board.n:
            learned = steps + 1
            break
        if done:
            break
    gap = None if learned is None else learned - opt_moves
    # Match fraction: greedy action keeps optimal distance (any optimal a counts).
    match = 0
    total = 0
    for s in range(1, board.n):
        d = dist.get(s, 10**9)
        if d >= 10**9:
            continue
        optimal_actions: set[int] = set()
        for a in range(1, 7):
            target = s + a
            if target > board.n:
                continue
            s2 = jumps.get(target, target)
            d2 = 0 if s2 == board.n else dist.get(s2, 10**9)
            if d2 == d - 1:
                optimal_actions.add(a)
        if not optimal_actions:
            continue
        total += 1
        if int(greedy[s]) in optimal_actions:
            match += 1
    return {
        "learned_moves": learned,
        "optimal_moves": opt_moves,
        "gap": gap,
        "match_fraction": (match / total) if total else 0.0,
    }


def random_policy_baseline(env: DiceBoardEnv, games: int = 1000) -> dict:
    """Random uniform (1..6) baseline using a local RNG(0) for reproducibility."""
    rng = np.random.default_rng(0)
    wins = 0
    total_moves = 0
    total_reward = 0.0
    succ_moves = 0
    for _ in range(games):
        env.reset()
        done = False
        m = 0
        g = 0.0
        while not done:
            a = int(rng.integers(1, 7))
            _, r, done, _ = env.step(a)
            m += 1
            g += float(r)
        total_moves += m
        total_reward += g
        if env.state == env.n:
            wins += 1
            succ_moves += m
    n = max(1, games)
    return {
        "success_rate": wins / n,
        "avg_moves": total_moves / n,
        "avg_moves_success": (succ_moves / wins) if wins else float("nan"),
        "avg_reward": total_reward / n,
    }
