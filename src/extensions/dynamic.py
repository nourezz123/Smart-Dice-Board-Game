"""Stage 6c (Challenge 3): dynamic board.

A new random board replaces the old one every k episodes. Two ways for an agent to cope (the choice the
SPEC asks to document):
  * state = square only ("blind" tabular Q-Learning): the Q-table knows nothing about the board, so after a
    change it must relearn; it is compared with an agent that restarts from scratch at every change;
  * state-action features that describe what a dice value would do on the CURRENT board (progress, ladder,
    snake, overshoot, distance left): a linear Q-function over these features can transfer to unseen boards.
Measured: success right after a change, episodes to recover (greedy success >= 0.9), success on unseen boards.
"""

from __future__ import annotations

from typing import Callable

import numpy as np

from src.agents import make_agent
from src.boards import BoardConfig
from src.env import DiceBoardEnv
from src.extensions.sweeps import zone_board

N_FEATURES = 6


def board_stream(n: int, n_snakes: int, n_ladders: int, count: int, seed: int) -> list[BoardConfig]:
    """`count` different random boards (no positive reward cycle), reproducible from `seed`."""
    out, s = [], seed
    while len(out) < count:
        b = zone_board(n, n_snakes, n_ladders, seed=s)
        s += 1
        if b is not None and b not in out:
            out.append(b)
    return out


class DynamicBoardEnv:
    """Wraps DiceBoardEnv; draws the next board from `boards` every `k` episodes (cycling through the list)."""

    def __init__(self, boards: list[BoardConfig], k: int, rewards: str = "initial", seed: int = 0) -> None:
        self.boards, self.k, self.rewards, self.seed = boards, k, rewards, seed
        self.episode = -1
        self.env: DiceBoardEnv = DiceBoardEnv(boards[0], rewards, seed=seed)

    @property
    def board_index(self) -> int:
        """Index of the board currently in use."""
        return max(0, self.episode) // self.k % len(self.boards)

    def reset(self) -> int:
        """Start the next episode; switches to a new board when k episodes have been played on the old one."""
        self.episode += 1
        if self.episode % self.k == 0:
            self.env = DiceBoardEnv(self.boards[self.board_index], self.rewards, seed=self.seed + self.episode)
        return self.env.reset()


def action_features(board: BoardConfig, s: int, a: int) -> np.ndarray:
    """Features of 'roll a on square s' on this board: progress, ladder, snake, overshoot, goal, distance left."""
    n = board.n
    t = s + a
    if t > n:
        return np.array([0.0, 0.0, 0.0, 1.0, 0.0, (n - s) / n])
    land = board.jumps.get(t, t)
    return np.array([(land - s) / n, float(t in board.ladders), float(t in board.snakes), 0.0, float(land == n), (n - land) / n])


class LinearQAgent:
    """Q(s,a) = w . features(board, s, a); epsilon-greedy; semi-gradient Q-learning. The weights are shared by all boards."""

    def __init__(self, alpha: float = 0.05, gamma: float = 0.95, epsilon: float = 0.1, seed: int = 0) -> None:
        self.w = np.zeros(N_FEATURES)
        self.alpha, self.gamma, self.epsilon = alpha, gamma, epsilon
        self.rng = np.random.default_rng(seed)

    def q(self, board: BoardConfig, s: int) -> np.ndarray:
        """Q-values of the six dice values on this board."""
        return np.array([self.w @ action_features(board, s, a) for a in range(1, 7)])

    def act(self, board: BoardConfig, s: int, greedy: bool = False) -> int:
        """Dice value 1..6 (random tie-breaking)."""
        if not greedy and self.rng.random() < self.epsilon:
            return int(self.rng.integers(1, 7))
        q = self.q(board, s)
        return int(self.rng.choice(np.flatnonzero(q >= q.max() - 1e-12))) + 1

    def update(self, board: BoardConfig, s: int, a: int, r: float, s2: int, done: bool) -> None:
        """One semi-gradient Q-learning step."""
        f = action_features(board, s, a)
        r = r / 100.0  # rewards are scaled so that the weights stay near 1
        target = r + (0.0 if done else self.gamma * float(self.q(board, s2).max()))
        self.w += self.alpha * (target - float(self.w @ f)) * f


def greedy_eval(board: BoardConfig, choose: Callable[[int], int], games: int, seed: int) -> tuple[float, float]:
    """(success rate, mean rolls of won games) of a greedy dice chooser on this board."""
    env = DiceBoardEnv(board, "initial", seed=seed)
    wins, rolls = 0, []
    for _ in range(games):
        s = env.reset()
        done = False
        n = 0
        while not done:
            s, _, done, info = env.step(choose(s))
            n += 1
        if env.state == board.n:
            wins += 1
            rolls.append(n)
    return wins / games, float(np.mean(rolls)) if rolls else float("nan")


def run_stream(kind: str, boards: list[BoardConfig], k: int, seed: int, eval_every: int = 20, eval_games: int = 30) -> dict:
    """Train one agent on the stream of boards and record greedy success on the current board during every block.

    kind: 'blind' (square-only Q-table, keeps learning), 'fresh' (square-only, new table at every change),
    'features' (linear Q over action features, keeps learning), 'random' (no learning).
    Returns {'curves': [per block: list of success at episode 0, eval_every, ...], 'agent': ...}.
    """
    n = boards[0].n
    dyn = DynamicBoardEnv(boards, k, seed=seed)
    rng = np.random.default_rng(seed)

    def new_tab() -> object:
        return make_agent("qlearning", n + 1, 6, 0.1, 0.99, 0.1, 0.1, 1, np.random.default_rng(seed))

    tab = new_tab() if kind in ("blind", "fresh") else None
    lin = LinearQAgent(seed=seed) if kind == "features" else None
    curves: list[list[float]] = []
    for ep in range(k * len(boards)):
        if ep % k == 0:
            if kind == "fresh":
                tab = new_tab()
            curves.append([])
        s = dyn.reset()
        board = dyn.env.board
        if ep % k % eval_every == 0:  # evaluation at the start of the episode, before it is used for learning
            if kind == "random":
                choose = lambda _s: int(rng.integers(1, 7))  # noqa: E731
            elif lin is not None:
                choose = lambda _s, b=board: lin.act(b, _s, greedy=True)  # noqa: E731
            else:
                choose = lambda _s: int(tab.select_action(_s, greedy=True))  # noqa: E731
            curves[-1].append(greedy_eval(board, choose, eval_games, seed + ep)[0])
        if kind == "random":
            continue
        done = False
        while not done:
            if lin is not None:
                a = lin.act(board, s)
            else:
                a = int(tab.select_action(s, greedy=False))
            s2, r, done, info = dyn.env.step(a)
            terminal = bool(done and not info.get("timeout", False))
            if lin is not None:
                lin.update(board, s, a, r, s2, terminal)
            else:
                tab.update(s, a, r, s2, terminal)
            s = s2
    return {"curves": curves, "tab": tab, "lin": lin}


def unseen_eval(agent_out: dict, kind: str, boards: list[BoardConfig], games: int = 100, seed: int = 7) -> dict:
    """Frozen agent on boards it never saw: mean success, and mean rolls of won games."""
    succ, rolls = [], []
    rng = np.random.default_rng(seed)
    for i, b in enumerate(boards):
        if kind == "random":
            choose = lambda _s: int(rng.integers(1, 7))  # noqa: E731
        elif kind == "features":
            lin = agent_out["lin"]
            choose = lambda _s, bb=b: lin.act(bb, _s, greedy=True)  # noqa: E731
        else:
            tab = agent_out["tab"]
            choose = lambda _s: int(tab.select_action(_s, greedy=True))  # noqa: E731
        sr, mr = greedy_eval(b, choose, games, seed + i)
        succ.append(sr)
        rolls.append(mr)
    return {"success": float(np.mean(succ)), "rolls": float(np.nanmean(rolls)) if np.isfinite(rolls).any() else float("nan")}


def adaptation_episodes(curves: list[list[float]], eval_every: int, level: float = 0.9, skip_blocks: int = 3) -> tuple[float, float, float]:
    """(success right after a change, median episodes to reach `level`, fraction of blocks that reach it), after `skip_blocks`."""
    blocks = curves[skip_blocks:]
    first = float(np.mean([c[0] for c in blocks]))
    eps = []
    reached = 0
    for c in blocks:
        hit = next((i for i, v in enumerate(c) if v >= level), None)
        if hit is not None:
            reached += 1
            eps.append(hit * eval_every)
    return first, float(np.median(eps)) if eps else float("nan"), reached / len(blocks)
