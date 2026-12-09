"""Plot tests (Stage 3): check figure objects, no image export needed."""

import numpy as np
import plotly.graph_objects as go

from src.boards import get_board
from src.plots import (
    algo_color,
    board_figure,
    plot_drl_comparison,
    plot_moves,
    plot_policy_heatmap,
    plot_qlearning_vs_sarsa,
    plot_reward,
    plot_success,
    save_figures,
)
from src.train import TrainLog


def _log(seed: int, n: int = 300) -> TrainLog:
    """Synthetic log whose curves rise with a little seed-dependent noise."""
    rng = np.random.default_rng(seed)
    return TrainLog(
        reward=np.linspace(-20, 90, n) + rng.normal(0, 3, n),
        moves=np.linspace(15, 3, n) + rng.normal(0, 0.5, n),
        success=(rng.random(n) < np.linspace(0.1, 1.0, n)),
        epsilon=np.zeros(n),
        timesteps=np.cumsum(np.full(n, 5)),
    )


def _logs(algos: list[str], seeds: int = 2) -> dict:
    return {a: [_log(s + i * 10) for s in range(seeds)] for i, a in enumerate(algos)}


def _lines(fig: go.Figure) -> list:
    """Mean lines only (std bands have fill)."""
    return [t for t in fig.data if t.fill != "toself"]


def test_single_metric_plots_have_one_line_per_algo() -> None:
    """2 algorithms x 2 seeds -> 2 lines (+ 2 bands)."""
    logs = _logs(["qlearning", "sarsa"])
    for fn in (plot_reward, plot_moves, plot_success):
        fig = fn(logs, window=20)
        assert isinstance(fig, go.Figure)
        assert len(_lines(fig)) == 2
        assert len(fig.data) == 4


def test_band_color_matches_line_color() -> None:
    """Each std band uses the same RGB as its algorithm's line."""
    fig = plot_reward(_logs(["qlearning", "sarsa"]), window=20)
    lines = {t.name: t.line.color for t in _lines(fig)}
    for t in fig.data:
        if t.fill == "toself":
            algo = t.name.replace(" std", "")
            h = lines[algo].lstrip("#")
            rgb = ",".join(str(int(h[i : i + 2], 16)) for i in (0, 2, 4))
            assert t.fillcolor.startswith(f"rgba({rgb},")


def test_qlearning_vs_sarsa_legend_once_and_color_stable() -> None:
    """Each algorithm appears once in the legend and keeps one colour across rows."""
    fig = plot_qlearning_vs_sarsa(_logs(["qlearning", "sarsa"]), window=20)
    shown = [t.name for t in _lines(fig) if t.showlegend]
    assert sorted(shown) == ["qlearning", "sarsa"]
    for algo in ("qlearning", "sarsa"):
        colors = {t.line.color for t in _lines(fig) if t.name == algo}
        assert colors == {algo_color(algo)}


def test_drl_comparison_rows_legend_and_timesteps() -> None:
    """3 algos x 3 rows, one legend entry each; tabular shown as dotted references; timesteps mode works."""
    logs = _logs(["dqn", "ppo", "a2c", "qlearning"])
    for x in ("episodes", "timesteps"):
        fig = plot_drl_comparison(logs, x=x, window=20)
        assert len([t for t in _lines(fig) if t.name in ("dqn", "ppo", "a2c")]) == 9
        legend = [t.name for t in _lines(fig) if t.showlegend]
        assert sorted(legend) == ["a2c", "dqn", "ppo", "qlearning (reference)"]
        refs = [t for t in _lines(fig) if t.name == "qlearning (reference)"]
        assert len(refs) == 3 and all(t.line.dash == "dot" for t in refs)


def test_policy_heatmap_matches_board_layout() -> None:
    """Square 1 is bottom-left (row 0) and square 7 sits above square 6 on Board 1."""
    board = get_board(1)
    policy = {s: (s % 6) + 1 for s in range(1, board.n + 1)}
    fig = plot_policy_heatmap(board, policy)
    z = np.asarray(fig.data[0].z, dtype=float)
    assert z.shape == (5, 6)
    assert z[0, 0] == policy[1]
    assert z[0, 5] == policy[6]
    assert z[1, 5] == policy[7]
    assert z[4, 5] == policy[30]


def test_board_figure_arrows_and_token() -> None:
    """One annotation per ladder and snake; token trace added only when requested."""
    board = get_board(1)
    fig = board_figure(board)
    assert len(fig.layout.annotations) == len(board.ladders) + len(board.snakes)
    assert len(fig.data) == 1
    assert len(board_figure(board, token_position=5).data) == 2


def test_save_figures_writes_files(tmp_path) -> None:
    """save_figures writes one file per figure (PNG, or HTML fallback)."""
    paths = save_figures({"reward": plot_reward(_logs(["qlearning"]), window=20)}, tmp_path)
    assert len(paths) == 1 and paths[0].exists()
