import numpy as np
from src.extensions.dynamic import board_stream, DynamicBoardEnv, action_features, LinearQAgent, run_stream


def test_boards_distinct_and_valid():
    bs = board_stream(30, 3, 3, 4, 0)
    assert len(bs) == 4 and len({tuple(sorted(b.jumps.items())) for b in bs}) == 4


def test_board_changes_every_k():
    bs = board_stream(30, 3, 3, 3, 0)
    d = DynamicBoardEnv(bs, k=2)
    seen = []
    for _ in range(6):
        d.reset(); seen.append(d.board_index)
    assert seen == [0, 0, 1, 1, 2, 2]


def test_features_overshoot_and_goal():
    b = board_stream(30, 3, 3, 1, 0)[0]
    assert action_features(b, 29, 6)[3] == 1.0
    assert action_features(b, 29, 1)[4] == 1.0


def test_linear_agent_learns_something():
    bs = board_stream(30, 3, 3, 2, 0)
    out = run_stream("features", bs, 50, 0, eval_every=25, eval_games=5)
    assert len(out["curves"]) == 2 and isinstance(out["lin"], LinearQAgent) and np.isfinite(out["lin"].w).all()
