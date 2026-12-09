"""Logic behind the Streamlit demo (Stage 5): no Streamlit imports, so it is unit-testable.

The app only calls these helpers, so it runs exactly the code used for the results.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np

from src.agents import make_agent
from src.bfs import shortest_path
from src.boards import BoardConfig, get_board
from src.config import DEFAULT_HPARAMS, DRL_TIMESTEPS_BY_BOARD, EPISODES_BY_BOARD, REWARD_PRESETS
from src.env import DiceBoardEnv
from src.evaluate import evaluate_policy
from src.train import TrainLog, train

TABULAR = ("qlearning", "sarsa", "expected_sarsa")
DRL = ("dqn", "ppo", "a2c")
ALGO_LABELS = {
    "qlearning": "Q-Learning", "sarsa": "SARSA", "expected_sarsa": "Expected SARSA",
    "dqn": "DQN", "ppo": "PPO", "a2c": "A2C",
}
EVENT_LABELS = {"normal": "Normal move", "ladder": "Ladder", "snake": "Snake", "invalid": "Invalid move", "goal": "Goal"}


@dataclass
class StepRecord:
    """Everything the UI shows after one roll."""

    move: int
    from_square: int
    dice: int
    landing: int        # square reached by the roll, before a snake or ladder is applied
    to_square: int      # final square after any snake or ladder
    event: str
    reward: float
    total_reward: float
    done: bool
    timeout: bool
    values: list[float] | None = None   # Q-values or action probabilities of the square we rolled from
    values_kind: str = ""
    policy_dice: int | None = None      # dice the learned policy prefers on that square


@dataclass
class GameSession:
    """One game that can be advanced a roll at a time."""

    board: BoardConfig
    env: DiceBoardEnv
    choose: Callable[[int], int]                        # square -> dice 1..6
    inspect: Callable[[int], tuple[list[float] | None, str]] = lambda s: (None, "")
    history: list[StepRecord] = field(default_factory=list)

    @property
    def square(self) -> int:
        """Current square (1 before the first roll)."""
        return self.env.state

    @property
    def done(self) -> bool:
        """True after the goal is reached or the step limit is hit."""
        return bool(self.history and self.history[-1].done)

    @property
    def total_reward(self) -> float:
        """Cumulative reward so far."""
        return self.history[-1].total_reward if self.history else 0.0

    def reset(self) -> None:
        """Start a new game."""
        self.env.reset()
        self.history = []

    def step(self) -> StepRecord:
        """Roll once with the session's policy."""
        if self.done:
            raise RuntimeError("game is over; call reset()")
        s = self.env.state
        values, kind = self.inspect(s)
        dice = int(self.choose(s))
        landing = s + dice
        s2, r, done, info = self.env.step(dice)
        rec = StepRecord(
            move=len(self.history) + 1, from_square=s, dice=dice, landing=landing if landing <= self.board.n else s,
            to_square=s2, event=str(info["event"]), reward=float(r),
            total_reward=self.total_reward + float(r), done=bool(done), timeout=bool(info.get("timeout", False)),
            values=values, values_kind=kind,
            policy_dice=int(np.argmax(values)) + 1 if values is not None and any(values) else None,
        )
        self.history.append(rec)
        return rec


def reward_dict(preset: str) -> dict:
    """Reward values for a preset name."""
    return dict(REWARD_PRESETS[preset])


def make_env(board_id: int, preset: str = "initial", seed: int = 0) -> DiceBoardEnv:
    """Fresh environment for a board id and reward preset."""
    return DiceBoardEnv(get_board(board_id), rewards=reward_dict(preset), seed=seed)


def random_chooser(seed: int) -> Callable[[int], int]:
    """Uniform random dice (the 'before training' policy)."""
    rng = np.random.default_rng(seed)
    return lambda s: int(rng.integers(1, 7))


def build_tabular(algo: str, board_id: int, alpha: float, gamma: float, eps_start: float, eps_end: float,
                  episodes: int, seed: int) -> Any:
    """Untrained tabular agent with the sidebar hyperparameters (epsilon decays over 70% of episodes)."""
    board = get_board(board_id)
    return make_agent(algo, n_states=board.n, alpha=alpha, gamma=gamma, epsilon_start=eps_start,
                      epsilon_end=eps_end, decay_episodes=max(1, int(DEFAULT_HPARAMS["decay_fraction"] * episodes)),
                      rng=np.random.default_rng(seed))


def train_tabular(agent: Any, board_id: int, preset: str, episodes: int, seed: int,
                  episode_callback: Callable | None = None, eval_every: int | None = None) -> TrainLog:
    """Train a tabular agent (callback gets (episode_index, log); arrays are filled up to that index)."""
    env = make_env(board_id, preset, seed)
    return train(env, agent, episodes=episodes, eval_every=eval_every or max(5, episodes // 100),
                 eval_games=100, episode_callback=episode_callback, seed=seed)


def train_deep(algo: str, board_id: int, preset: str, timesteps: int, seed: int, learning_rate: float | None = None,
               episode_callback: Callable | None = None) -> tuple[Any, TrainLog]:
    """Train an SB3 model; imports torch lazily so the tabular app works without it."""
    from src.drl import train_drl

    hparams = {"learning_rate": learning_rate} if learning_rate else None
    return train_drl(algo, board_id=board_id, total_timesteps=timesteps, seed=seed, rewards=reward_dict(preset),
                     hparams=hparams, eval_every_steps=max(500, timesteps // 50), episode_callback=episode_callback)


def default_budget(algo: str, board_id: int) -> int:
    """Default episodes (tabular) or timesteps (DRL) for a board."""
    return DRL_TIMESTEPS_BY_BOARD[board_id] if algo in DRL else EPISODES_BY_BOARD[board_id]


def policy_dict_of(algo: str, model: Any, board_id: int) -> dict[int, int]:
    """Greedy dice per square for a trained tabular agent or SB3 model."""
    if algo in TABULAR:
        return model.greedy_policy()
    from src.drl import policy_dict

    return policy_dict(model, get_board(board_id))


def chooser_for(algo: str, model: Any, board_id: int) -> Callable[[int], int]:
    """Function square -> dice using the greedy/deterministic policy."""
    pol = policy_dict_of(algo, model, board_id)
    return lambda s: int(pol[s])


def inspector_for(algo: str | None, model: Any) -> Callable[[int], tuple[list[float] | None, str]]:
    """Function square -> (values, label): Q-values (tabular, DQN) or action probabilities (PPO, A2C)."""
    if algo is None or model is None:
        return lambda s: ([0.0] * 6, "Q-values (untrained: all zero)")
    if algo in TABULAR:
        return lambda s: ([float(v) for v in model.q[s, 1:7]], "Q-values")
    if algo == "dqn":
        from src.drl import q_values

        return lambda s: ([float(v) for v in q_values(model, s)], "Q-values")
    from src.drl import action_probs

    return lambda s: ([float(v) for v in action_probs(model, s)], "Action probabilities")


def new_session(board_id: int, preset: str, seed: int, choose: Callable[[int], int],
                inspect: Callable | None = None) -> GameSession:
    """Create a game session on a board."""
    env = make_env(board_id, preset, seed)
    env.reset()
    return GameSession(board=env.board, env=env, choose=choose, inspect=inspect or inspector_for(None, None))


def bfs_route(board: BoardConfig) -> tuple[int, list[int], list[int]]:
    """(rolls, squares visited, dice per roll) of the BFS shortest path (baseline only, never used by agents)."""
    rolls, squares = shortest_path(board)
    jumps = {**board.snakes, **board.ladders}
    dice: list[int] = []
    for a, b in zip(squares, squares[1:]):
        dice.append(next(d for d in range(1, 7) if a + d <= board.n and jumps.get(a + d, a + d) == b))
    return rolls, squares, dice


def headless_eval(algo: str, model: Any, board_id: int, preset: str, seed: int, games: int = 100) -> dict:
    """Same evaluation the experiments use (greedy policy, fresh env)."""
    env = make_env(board_id, preset, seed)
    return evaluate_policy(env, policy_dict_of(algo, model, board_id), games=games, greedy=True)
