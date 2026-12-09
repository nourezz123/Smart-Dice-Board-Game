"""BFS baseline tests (Stage 1)."""

from src.bfs import distance_to_goal, optimal_policy, shortest_path
from src.boards import get_board, validate_board
from src.env import DiceBoardEnv


def test_bfs_finite_all_boards() -> None:
    """BFS result is >= 1 and finite on all three boards."""
    for board_id in (1, 2, 3):
        board = get_board(board_id)
        validate_board(board)  # reachable by construction
        rolls, path = shortest_path(board)
        assert rolls >= 1
        assert path[0] == 1
        assert path[-1] == board.n
        assert len(path) == rolls + 1


def test_optimal_policy_reaches_goal_in_shortest_rolls() -> None:
    """Following optimal_policy from 1 reaches N in exactly shortest_path rolls."""
    for board_id in (1, 2, 3):
        board = get_board(board_id)
        opt_rolls, _ = shortest_path(board)
        policy = optimal_policy(board)
        env = DiceBoardEnv(board, seed=0)
        env.reset()
        rolls = 0
        for _ in range(10 * board.n):
            a = policy[env.state]
            assert 1 <= a <= 6
            _, _, done, _ = env.step(a)
            rolls += 1
            if done:
                break
        assert done, f"board {board_id}: optimal policy did not reach goal"
        assert rolls == opt_rolls, f"board {board_id}: {rolls} != optimal {opt_rolls}"


def test_distance_to_goal_consistent() -> None:
    """distance_to_goal(1) equals shortest_path rolls; goal distance is 0."""
    for board_id in (1, 2, 3):
        board = get_board(board_id)
        opt_rolls, _ = shortest_path(board)
        dist = distance_to_goal(board)
        assert dist[1] == opt_rolls
        assert dist[board.n] == 0


def test_no_positive_reward_cycle_on_boards() -> None:
    """No board lets an agent farm reward by looping (initial reward preset)."""
    from src.bfs import has_positive_reward_cycle

    for bid in (1, 2, 3):
        assert not has_positive_reward_cycle(get_board(bid)), f"board {bid} has a reward loop"


def test_old_board3_layout_had_a_reward_loop() -> None:
    """Regression: snake 87->24 created the +18 loop (30->51, 52->72, then 87->24)."""
    from src.bfs import has_positive_reward_cycle
    from src.boards import BoardConfig

    b3 = get_board(3)
    old = BoardConfig(n=100, snakes={**b3.snakes, 87: 24}, ladders=dict(b3.ladders))
    assert has_positive_reward_cycle(old)
