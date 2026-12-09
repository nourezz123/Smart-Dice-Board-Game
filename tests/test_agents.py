"""Agent/training tests (Stage 2)."""

import numpy as np

from src.agents import ExpectedSarsaAgent, QLearningAgent, SarsaAgent, make_agent
from src.bfs import shortest_path
from src.boards import get_board
from src.config import DEFAULT_HPARAMS
from src.env import DiceBoardEnv
from src.evaluate import compare_with_bfs, evaluate_policy
from src.train import train


def test_qtable_shape() -> None:
    """Q-table is zeros of shape (N+1, 7)."""
    agent = QLearningAgent(n_states=30, rng=np.random.default_rng(0))
    assert agent.q.shape == (31, 7)
    assert float(np.sum(agent.q)) == 0.0


def test_epsilon_schedule() -> None:
    """Epsilon is start at ep 0, end at decay end, constant after."""
    agent = QLearningAgent(
        n_states=10, epsilon_start=1.0, epsilon_end=0.05, decay_episodes=100, rng=np.random.default_rng(0)
    )
    agent.set_episode(0)
    assert agent.epsilon == 1.0
    agent.set_episode(100)
    assert abs(agent.epsilon - 0.05) < 1e-9
    agent.set_episode(150)
    assert abs(agent.epsilon - 0.05) < 1e-9
    agent.set_episode(50)
    assert abs(agent.epsilon - (0.05 + 0.95 * 0.5)) < 1e-9


def test_select_action_valid_and_greedy() -> None:
    """Actions are 1..6; greedy=True ignores epsilon."""
    rng = np.random.default_rng(1)
    agent = QLearningAgent(n_states=10, epsilon_start=1.0, epsilon_end=1.0, decay_episodes=10, rng=rng)
    agent.set_episode(0)
    assert agent.epsilon == 1.0
    for _ in range(200):
        a = agent.select_action(5, greedy=False)
        assert 1 <= a <= 6
    # Make action 3 clearly best; greedy must always pick it even with eps=1.
    agent.q[5, :] = 0.0
    agent.q[5, 3] = 10.0
    for _ in range(50):
        assert agent.select_action(5, greedy=True) == 3


def test_qlearning_one_step_update() -> None:
    """Hand-computed Q-Learning update: 0 + 0.5*(10 + 0.9*5)."""
    agent = QLearningAgent(n_states=5, alpha=0.5, gamma=0.9, rng=np.random.default_rng(0))
    agent.q[3, 1:] = np.array([0.0, 0.0, 5.0, 0.0, 0.0, 0.0])
    agent.update(s=1, a=2, r=10.0, s2=3, done=False)
    assert abs(agent.q[1, 2] - 7.25) < 1e-9
    # Terminal: no bootstrap.
    agent2 = QLearningAgent(n_states=5, alpha=0.5, gamma=0.9, rng=np.random.default_rng(0))
    agent2.q[3, 1:] = np.array([0.0, 0.0, 5.0, 0.0, 0.0, 0.0])
    agent2.update(s=1, a=2, r=10.0, s2=3, done=True)
    assert abs(agent2.q[1, 2] - 5.0) < 1e-9


def test_sarsa_one_step_update() -> None:
    """Hand-computed SARSA update uses Q(s2,a2)."""
    agent = SarsaAgent(n_states=5, alpha=0.5, gamma=0.9, rng=np.random.default_rng(0))
    agent.q[3, 4] = 5.0
    agent.update(s=1, a=2, r=10.0, s2=3, a2=4, done=False)
    assert abs(agent.q[1, 2] - 7.25) < 1e-9
    agent2 = SarsaAgent(n_states=5, alpha=0.5, gamma=0.9, rng=np.random.default_rng(0))
    agent2.q[3, 4] = 5.0
    agent2.update(s=1, a=2, r=10.0, s2=3, a2=4, done=True)
    assert abs(agent2.q[1, 2] - 5.0) < 1e-9


def test_expected_sarsa_one_step_update() -> None:
    """Hand-computed Expected SARSA: eps=0 -> max; eps=1 -> mean."""
    # eps = 0: expectation = max = 3 -> 0.5*(10+0.9*3) = 6.35.
    agent = ExpectedSarsaAgent(n_states=5, alpha=0.5, gamma=0.9, rng=np.random.default_rng(0))
    agent.epsilon = 0.0
    agent.q[3, 1:] = np.array([1.0, 2.0, 3.0, 0.0, 0.0, 0.0])
    agent.update(s=1, a=2, r=10.0, s2=3, done=False)
    assert abs(agent.q[1, 2] - 6.35) < 1e-9
    # eps = 1: uniform mean = 1 -> 0.5*(10+0.9*1) = 5.45.
    agent2 = ExpectedSarsaAgent(n_states=5, alpha=0.5, gamma=0.9, rng=np.random.default_rng(0))
    agent2.epsilon = 1.0
    agent2.q[3, 1:] = np.array([6.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    agent2.update(s=1, a=2, r=10.0, s2=3, done=False)
    assert abs(agent2.q[1, 2] - 5.45) < 1e-9


def test_agents_do_not_use_bfs_or_jumps() -> None:
    """agents.py must not import bfs or read jumps/snakes/ladders (AST check)."""
    import ast
    import pathlib

    src = pathlib.Path(__file__).resolve().parent.parent / "src" / "agents.py"
    tree = ast.parse(src.read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                assert "bfs" not in a.name, f"agents.py imports {a.name}"
        if isinstance(node, ast.ImportFrom):
            assert node.module is None or "bfs" not in node.module, f"agents.py imports from {node.module}"
        if isinstance(node, ast.Attribute):
            assert node.attr not in {"jumps", "snakes", "ladders"}, f"agents.py reads .{node.attr}"


def test_make_agent_names() -> None:
    """Factory builds each algorithm."""
    rng = np.random.default_rng(0)
    assert isinstance(make_agent("qlearning", 10, rng=rng), QLearningAgent)
    assert isinstance(make_agent("sarsa", 10, rng=rng), SarsaAgent)
    assert isinstance(make_agent("expected_sarsa", 10, rng=rng), ExpectedSarsaAgent)


def test_qlearning_board1_seed0() -> None:
    """Q-Learning on Board 1 seed 0: >=95% success, moves within +1 of BFS."""
    board = get_board(1)
    env = DiceBoardEnv(board, seed=0)
    episodes = 2000
    decay = int(DEFAULT_HPARAMS["decay_fraction"] * episodes)
    agent = make_agent(
        "qlearning",
        n_states=board.n,
        alpha=DEFAULT_HPARAMS["alpha"],
        gamma=DEFAULT_HPARAMS["gamma"],
        epsilon_start=DEFAULT_HPARAMS["epsilon_start"],
        epsilon_end=DEFAULT_HPARAMS["epsilon_end"],
        decay_episodes=decay,
        rng=np.random.default_rng(0),
    )
    train(env, agent, episodes=episodes, eval_every=500, eval_games=100, seed=0)
    res = evaluate_policy(DiceBoardEnv(board, seed=999), agent, games=100, greedy=True)
    assert res["success_rate"] >= 0.95
    opt, _ = shortest_path(board)
    cmp = compare_with_bfs(board, agent)
    assert cmp["learned_moves"] is not None
    assert cmp["learned_moves"] - opt <= 1


def test_step_callback_action_matches_env_step() -> None:
    """Callback action must equal the action actually sent to env.step."""
    from src.env import DiceBoardEnv as _Env

    for algo in ("qlearning", "sarsa", "expected_sarsa"):
        board = get_board(1)
        real_env = _Env(board, seed=0)
        calls: list[tuple] = []

        orig_step = real_env.step

        def wrapped_step(action: int, _orig=orig_step, _calls=calls):  # type: ignore[no-untyped-def]
            _calls.append(int(action))
            return _orig(action)

        real_env.step = wrapped_step  # type: ignore[method-assign]
        seen: list[int] = []

        def cb(ep: int, step: int, s: int, a: int, r: float, s2: int, done: bool, agent) -> None:  # type: ignore[no-untyped-def]
            seen.append(int(a))

        agent = make_agent(algo, n_states=board.n, decay_episodes=10, rng=np.random.default_rng(0))
        train(real_env, agent, episodes=5, eval_every=1000, eval_games=10, step_callback=cb, seed=0)
        assert len(seen) == len(calls) and len(seen) > 0
        assert seen == calls, f"{algo}: callback actions differ from env actions"
