"""BFS optimal baseline (evaluation only; never used by agents)."""

from __future__ import annotations

from collections import deque

from src.boards import BoardConfig


def _successor(board: BoardConfig, jumps: dict[int, int], s: int, a: int) -> int | None:
    """Return s' for dice a, or None for an invalid move (target > N)."""
    target = s + a
    if target > board.n:
        return None
    return jumps.get(target, target)


def distance_to_goal(board: BoardConfig) -> dict[int, int]:
    """Return the minimum rolls from each square to the goal.

    Uses BFS on the reverse graph so every square gets a distance.
    Unreachable squares map to a large number (10**9).
    """
    jumps = {**board.snakes, **board.ladders}
    # Build reverse edges: for each (s, a) with valid move, pred s -> succ s'.
    reverse: dict[int, list[int]] = {s: [] for s in range(1, board.n + 1)}
    for s in range(1, board.n + 1):
        for a in range(1, 7):
            s2 = _successor(board, jumps, s, a)
            if s2 is not None and s2 != s:
                reverse[s2].append(s)
            elif s2 is not None and s2 == s:
                pass  # invalid moves are skipped (self-loop ignored)
    INF = 10**9
    dist: dict[int, int] = {s: INF for s in range(1, board.n + 1)}
    dist[board.n] = 0
    queue: deque[int] = deque([board.n])
    while queue:
        cur = queue.popleft()
        for pred in reverse[cur]:
            if dist[pred] == INF:
                dist[pred] = dist[cur] + 1
                queue.append(pred)
    return dist


def shortest_path(board: BoardConfig) -> tuple[int, list[int]]:
    """Return (min_rolls, path) from square 1 to N via BFS.

    Invalid moves (target > N) are skipped, jumps applied once.
    Raises ValueError if the goal is unreachable.
    """
    jumps = {**board.snakes, **board.ladders}
    prev: dict[int, tuple[int, int]] = {}  # s2 -> (s, dice)
    seen = {1}
    queue: deque[int] = deque([1])
    while queue:
        s = queue.popleft()
        if s == board.n:
            break
        for a in range(1, 7):
            s2 = _successor(board, jumps, s, a)
            if s2 is None or s2 in seen:
                continue
            seen.add(s2)
            prev[s2] = (s, a)
            queue.append(s2)
    if board.n not in seen:
        raise ValueError("Goal unreachable from square 1")
    # Reconstruct path.
    path = [board.n]
    while path[-1] != 1:
        path.append(prev[path[-1]][0])
    path.reverse()
    return len(path) - 1, path


def optimal_policy(board: BoardConfig) -> dict[int, int]:
    """Return a dice value per square that starts a shortest path to N."""
    jumps = {**board.snakes, **board.ladders}
    dist = distance_to_goal(board)
    policy: dict[int, int] = {}
    for s in range(1, board.n + 1):
        if s == board.n:
            policy[s] = 1
            continue
        best_a = 1
        best_d = 10**9
        for a in range(1, 7):
            s2 = _successor(board, jumps, s, a)
            if s2 is None:
                continue
            d = 0 if s2 == board.n else dist.get(s2, 10**9)
            if d < best_d:
                best_d = d
                best_a = a
        policy[s] = best_a
    return policy


def has_positive_reward_cycle(board: BoardConfig, rewards: dict | None = None) -> bool:
    """True if some cycle of moves has positive total reward (an agent could farm it forever).

    Uses Bellman-Ford longest-path relaxation over the non-terminal squares with the
    given reward values (default: the "initial" preset). Moves that reach the goal and
    invalid moves are ignored, because neither can be repeated.
    """
    from src.config import REWARD_PRESETS

    r = rewards or REWARD_PRESETS["initial"]
    jumps = {**board.snakes, **board.ladders}
    edges: list[tuple[int, int, float]] = []
    for s in range(1, board.n):
        for d in range(1, 7):
            t = s + d
            if t > board.n:
                continue
            to = jumps.get(t, t)
            if to == board.n:
                continue
            gain = r["ladder"] if t in board.ladders else (r["snake"] if t in board.snakes else r["step"])
            edges.append((s, to, float(gain)))
    best = {s: 0.0 for s in range(1, board.n)}
    for _ in range(board.n + 1):
        changed = False
        for u, v, g in edges:
            if best[u] + g > best[v] + 1e-9:
                best[v] = best[u] + g
                changed = True
        if not changed:
            return False
    return True


def optimal_return(board: BoardConfig, rewards: dict | None = None, max_steps: int | None = None) -> float:
    """Best total reward one game can earn from square 1 within the step limit (exact DP).

    The dice are chosen freely each roll; invalid moves are allowed (they cost the invalid
    reward and leave the state unchanged). Reaching the goal ends the game.
    """
    from src.config import MAX_STEPS_FACTOR, REWARD_PRESETS

    r = rewards or REWARD_PRESETS["initial"]
    limit = max_steps if max_steps is not None else int(MAX_STEPS_FACTOR * board.n)
    jumps = {**board.snakes, **board.ladders}
    neg_inf = float("-inf")
    # best[s] = best return from s with the steps left so far (0 steps left -> 0)
    best = {s: 0.0 for s in range(1, board.n + 1)}
    for _ in range(limit):
        new = {board.n: 0.0}
        for s in range(1, board.n):
            top = neg_inf
            for d in range(1, 7):
                t = s + d
                if t > board.n:
                    val = r["invalid"] + best[s]
                else:
                    to = jumps.get(t, t)
                    if to == board.n:
                        val = r["goal"]
                    else:
                        gain = r["ladder"] if t in board.ladders else (r["snake"] if t in board.snakes else r["step"])
                        val = gain + best[to]
                top = max(top, val)
            new[s] = top
        best = new
    return float(best[1])
