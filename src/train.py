"""Training loop (Stage 2)."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from src.agents import SarsaAgent, TabularAgent
from src.config import EVAL_GAMES
from src.env import DiceBoardEnv


@dataclass
class TrainLog:
    """Per-episode training record plus periodic greedy evaluations."""

    reward: np.ndarray
    moves: np.ndarray
    success: np.ndarray
    epsilon: np.ndarray
    eval_episode: list[int] = field(default_factory=list)
    eval_success: list[float] = field(default_factory=list)
    eval_moves: list[float] = field(default_factory=list)
    eval_reward: list[float] = field(default_factory=list)
    q: np.ndarray | None = None
    # Optional Stage 2B fields (defaults keep tabular code/tests working).
    timesteps: np.ndarray | None = None
    eval_timestep: list[int] = field(default_factory=list)


def _greedy_eval(board_env: DiceBoardEnv, agent: TabularAgent, games: int) -> tuple[float, float, float]:
    """Run greedy games on a fresh env; return (success, avg_moves, avg_reward)."""
    from src.evaluate import evaluate_policy

    fresh = DiceBoardEnv(board=board_env.board, rewards=dict(board_env.rewards), max_steps=board_env.max_steps, seed=0)
    res = evaluate_policy(fresh, agent, games=games, greedy=True)
    return res["success_rate"], res["avg_moves"], res["avg_reward"]


def train(
    env: DiceBoardEnv,
    agent: TabularAgent,
    episodes: int,
    eval_every: int = 50,
    eval_games: int = EVAL_GAMES,
    step_callback: Callable | None = None,
    episode_callback: Callable | None = None,
    seed: int = 0,
) -> TrainLog:
    """Train a tabular agent.

    Termination: the loop stops when env returns done=True (goal or timeout).
    A timeout counts as a failed episode. For TD targets, a goal is a true
    terminal (no bootstrap); a timeout is a truncation, so we DO bootstrap
    (pass done=False to the agent update). This choice is documented here.

    SARSA: the next action a2 is chosen with the behavior policy BEFORE the
    update and reused as the next step's action.
    """
    reward = np.zeros(episodes, dtype=float)
    moves = np.zeros(episodes, dtype=int)
    success = np.zeros(episodes, dtype=bool)
    epsilon = np.zeros(episodes, dtype=float)
    log = TrainLog(reward=reward, moves=moves, success=success, epsilon=epsilon)
    is_sarsa = isinstance(agent, SarsaAgent)

    for ep in range(episodes):
        agent.set_episode(ep)
        s = env.reset()
        if is_sarsa:
            assert isinstance(agent, SarsaAgent)
            a = agent.select_action(s, greedy=False)
        total = 0.0
        n_moves = 0
        done = False
        while not done:
            if not is_sarsa:
                a = agent.select_action(s, greedy=False)
            a_taken = int(a)
            s2, r, done_env, info = env.step(a_taken)
            timeout = bool(info.get("timeout", False))
            terminal = bool(done_env and not timeout)  # True only for goal
            if is_sarsa:
                assert isinstance(agent, SarsaAgent)
                if terminal:
                    # Goal: no bootstrap; a2 unused so pass dummy 1.
                    agent.update(s, a_taken, r, s2, 1, True)
                elif done_env and timeout:
                    # Truncation: bootstrap with a fresh behavior-policy a2.
                    a2 = agent.select_action(s2, greedy=False)
                    agent.update(s, a_taken, r, s2, a2, False)
                else:
                    a2 = agent.select_action(s2, greedy=False)
                    agent.update(s, a_taken, r, s2, a2, False)
                    a = a2
            else:
                agent.update(s, a_taken, r, s2, terminal)
            if step_callback is not None:
                step_callback(ep, n_moves, s, a_taken, r, s2, done_env, agent)
            s = s2
            total += float(r)
            n_moves += 1
            done = bool(done_env)
        succeeded = bool(done and env.state == env.n and not timeout)
        reward[ep] = total
        moves[ep] = n_moves
        success[ep] = succeeded
        epsilon[ep] = agent.epsilon
        if episode_callback is not None:
            episode_callback(ep, log)
        if (ep + 1) % eval_every == 0 or (ep + 1) == episodes:
            s_rate, m_avg, r_avg = _greedy_eval(env, agent, eval_games)
            log.eval_episode.append(ep + 1)
            log.eval_success.append(s_rate)
            log.eval_moves.append(m_avg)
            log.eval_reward.append(r_avg)
            log.eval_timestep.append(int(np.sum(moves[: ep + 1])))
    log.q = agent.q.copy()
    log.timesteps = np.cumsum(moves)
    return log
