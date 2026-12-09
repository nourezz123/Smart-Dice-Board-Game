"""Fixed board definitions and validation (Stage 1)."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True)
class BoardConfig:
    """Board configuration."""

    n: int
    snakes: dict[int, int] = field(default_factory=dict)
    ladders: dict[int, int] = field(default_factory=dict)

    @property
    def jumps(self) -> dict[int, int]:
        """Merged {start: end} jump table."""
        return {**self.snakes, **self.ladders}


BOARDS: dict[int, BoardConfig] = {
    1: BoardConfig(
        n=30,
        snakes={14: 4, 22: 9, 28: 11},
        ladders={3: 12, 8: 19, 17: 26},
    ),
    2: BoardConfig(
        n=50,
        snakes={17: 6, 25: 12, 34: 10, 41: 22, 47: 27},
        ladders={4: 14, 9: 31, 20: 38, 28: 44, 36: 46},
    ),
    3: BoardConfig(
        n=100,
        snakes={26: 10, 47: 25, 62: 19, 64: 36, 87: 44, 93: 73, 95: 75, 99: 78},
        ladders={2: 23, 6: 45, 20: 59, 30: 51, 52: 72, 57: 96, 71: 92, 80: 98},
    ),
}


def get_board(board_id: int) -> BoardConfig:
    """Return the fixed board with the given id.

    Args:
        board_id: One of 1, 2, 3.

    Raises:
        ValueError: If the id is unknown.
    """
    try:
        return BOARDS[board_id]
    except KeyError as exc:
        raise ValueError(f"Unknown board_id {board_id}; expected one of {sorted(BOARDS)}") from exc


def _bfs_reachable(cfg: BoardConfig) -> bool:
    """Check goal reachability from square 1 (invalid moves skipped)."""
    jumps = {**cfg.snakes, **cfg.ladders}
    seen = {1}
    queue: deque[int] = deque([1])
    while queue:
        s = queue.popleft()
        if s == cfg.n:
            return True
        for a in range(1, 7):
            target = s + a
            if target > cfg.n:
                continue  # invalid move leaves state unchanged: skip self-loop
            s2 = jumps.get(target, target)
            if s2 not in seen:
                seen.add(s2)
                queue.append(s2)
    return cfg.n in seen


def validate_board(cfg: BoardConfig) -> None:
    """Validate a board config, raising ValueError on any violation.

    Rules (SPEC 0.4): no jump starts at 1 or N; no start appears twice;
    no jump end equals any jump start; ladders go up, snakes go down;
    goal reachable from square 1.
    """
    n = cfg.n
    if n < 2:
        raise ValueError(f"Board size N must be >= 2, got {n}")
    snakes = dict(cfg.snakes)
    ladders = dict(cfg.ladders)
    starts = list(snakes.keys()) + list(ladders.keys())
    if len(set(starts)) != len(starts):
        raise ValueError("Duplicate jump start square")
    if set(snakes.keys()) & set(ladders.keys()):
        raise ValueError("A square cannot start both a snake and a ladder")
    for s in starts:
        if s == 1 or s == n:
            raise ValueError(f"Jump may not start at 1 or N, got {s}")
        if not 1 <= s <= n:
            raise ValueError(f"Jump start {s} out of range 1..{n}")
    ends = list(snakes.values()) + list(ladders.values())
    for e in ends:
        if not 1 <= e <= n:
            raise ValueError(f"Jump end {e} out of range 1..{n}")
    if set(ends) & set(starts):
        raise ValueError("No jump end may equal any jump start (no chains)")
    for s, e in snakes.items():
        if not e < s:
            raise ValueError(f"Snake must go down, got {s}->{e}")
    for s, e in ladders.items():
        if not e > s:
            raise ValueError(f"Ladder must go up, got {s}->{e}")
    if not _bfs_reachable(cfg):
        raise ValueError("Goal is not reachable from square 1")


def random_board(n: int, n_snakes: int, n_ladders: int, rng: np.random.Generator) -> BoardConfig:
    """Generate a random valid board using the given RNG.

    Args:
        n: Board size (squares 1..N).
        n_snakes: Number of snakes.
        n_ladders: Number of ladders.
        rng: Seeded numpy Generator (all randomness flows through it).

    Raises:
        ValueError: If sizes are infeasible or no valid board found.
    """
    if n < 2:
        raise ValueError(f"N must be >= 2, got {n}")
    total = n_snakes + n_ladders
    # Need distinct starts in 2..N-1 and ends in 1..N not overlapping starts.
    if total > n - 2 + 1 - 1:  # candidates 2..N-1
        raise ValueError(f"Too many jumps ({total}) for board size N={n}")
    for _ in range(1000):
        candidates = rng.choice(np.arange(2, n), size=total, replace=False)
        snake_starts = [int(s) for s in candidates[:n_snakes]]
        ladder_starts = [int(s) for s in candidates[n_snakes:]]
        used_starts = set(candidates.tolist())
        snakes: dict[int, int] = {}
        ladders: dict[int, int] = {}
        ok = True
        for s in snake_starts:
            # End below s, in 1..s-1, not a jump start.
            options = [e for e in range(1, s) if e not in used_starts]
            if not options:
                ok = False
                break
            e = int(rng.choice(np.array(options)))
            snakes[s] = e
        if not ok:
            continue
        for s in ladder_starts:
            options = [e for e in range(s + 1, n + 1) if e not in used_starts]
            if not options:
                ok = False
                break
            e = int(rng.choice(np.array(options)))
            ladders[s] = e
        if not ok:
            continue
        cfg = BoardConfig(n=n, snakes=snakes, ladders=ladders)
        try:
            validate_board(cfg)
        except ValueError:
            continue
        return cfg
    raise ValueError(f"Could not generate a valid board (N={n}) after 1000 attempts")
