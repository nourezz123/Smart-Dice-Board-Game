"""Plotly figures shared by the report notebook and the Streamlit app (Stage 3)."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from src.layout import board_cols, board_rows, square_xy
from src.metrics import moving_average


ALGO_COLORS: dict[str, str] = {
    "qlearning": "#1f77b4",
    "sarsa": "#ff7f0e",
    "expected_sarsa": "#7f7f7f",
    "dqn": "#2ca02c",
    "ppo": "#9467bd",
    "a2c": "#d62728",
}
_FALLBACK_COLORS = ["#17becf", "#8c564b", "#e377c2", "#bcbd22"]


def algo_color(algo: str) -> str:
    """One fixed colour per algorithm, the same in every figure and subplot."""
    key = algo.lower()
    if key in ALGO_COLORS:
        return ALGO_COLORS[key]
    return _FALLBACK_COLORS[sum(map(ord, key)) % len(_FALLBACK_COLORS)]


def _rgba(hex_color: str, alpha: float) -> str:
    """Convert '#rrggbb' to an rgba() string."""
    h = hex_color.lstrip("#")
    r, g, b = (int(h[i : i + 2], 16) for i in (0, 2, 4))
    return f"rgba({r},{g},{b},{alpha})"


def _as_lists(logs_by_algo: dict[str, Any]) -> dict[str, list]:
    """Normalize {algo: TrainLog | list[TrainLog]} to {algo: [TrainLog]}."""
    out: dict[str, list] = {}
    for algo, logs in logs_by_algo.items():
        if isinstance(logs, list):
            out[algo] = list(logs)
        else:
            out[algo] = [logs]
    return out


def _run_x(log: Any, x: str = "episodes") -> np.ndarray:
    """X grid for one run: episode indices or cumulative timesteps."""
    n = len(np.asarray(getattr(log, "reward", [])))
    if x == "timesteps":
        ts = getattr(log, "timesteps", None)
        if ts is not None and len(np.asarray(ts)) == n and n:
            return np.asarray(ts, dtype=float)
        moves = np.asarray(getattr(log, "moves", []), dtype=float)
        return np.cumsum(moves) if n else np.zeros(0)
    return np.arange(1, n + 1, dtype=float)


def _series(log: Any, field: str, window: int) -> np.ndarray:
    """Moving-averaged series for reward / moves / success."""
    if field == "reward":
        arr = np.asarray(getattr(log, "reward", []), dtype=float)
    elif field == "moves":
        arr = np.asarray(getattr(log, "moves", []), dtype=float)
    else:
        arr = np.asarray(getattr(log, "success", []), dtype=float)
    return moving_average(arr, window) if arr.size else arr


def _mean_std_band(runs: list, field: str, window: int, x: str = "episodes") -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Mean +/- sample-std over seeds on a common x grid (interpolated)."""
    if not runs:
        return np.zeros(0), np.zeros(0), np.zeros(0)
    if x == "episodes":
        n = min(len(np.asarray(getattr(r, "reward", []))) for r in runs)
        xs = np.arange(1, n + 1, dtype=float)
        mat = np.stack([_series(r, field, window)[:n] for r in runs], axis=0)
    else:
        grids = [_run_x(r, "timesteps") for r in runs]
        vals = [_series(r, field, window) for r in runs]
        lo = min(g[0] for g in grids if len(g))
        hi = min(g[-1] for g in grids if len(g))
        if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
            return np.zeros(0), np.zeros(0), np.zeros(0)
        xs = np.linspace(lo, hi, 200)
        mat = np.stack([np.interp(xs, g, v) if len(g) else np.full_like(xs, np.nan) for g, v in zip(grids, vals)], axis=0)
    mean = np.nanmean(mat, axis=0)
    std = np.nanstd(mat, axis=0, ddof=1) if mat.shape[0] > 1 else np.zeros_like(mean)
    return xs, mean, std


def _line_with_band(fig: go.Figure, xs: np.ndarray, mean: np.ndarray, std: np.ndarray, name: str,
                    row: int | None = None, col: int | None = None, width: float = 2, dash: str | None = None,
                    show_legend: bool = True) -> None:
    """Add a mean line plus a same-coloured std band; one legend entry per algorithm."""
    color = algo_color(name)
    kw: dict = {} if row is None else {"row": row, "col": col or 1}
    line = dict(width=width, color=color)
    if dash:
        line["dash"] = dash
    fig.add_trace(go.Scatter(x=xs, y=mean, mode="lines", name=name, legendgroup=name, showlegend=show_legend, line=line), **kw)
    if len(xs) and np.any(np.isfinite(std)) and np.any(std > 0):
        fig.add_trace(go.Scatter(x=np.concatenate([xs, xs[::-1]]), y=np.concatenate([mean + std, (mean - std)[::-1]]),
                                 mode="lines", line=dict(width=0), fill="toself", fillcolor=_rgba(color, 0.2),
                                 showlegend=False, legendgroup=name, hoverinfo="skip", name=f"{name} std"), **kw)


def _single_metric_plot(logs_by_algo: dict[str, Any], field: str, title: str, ylabel: str, window: int) -> go.Figure:
    """Shared body of plot_reward / plot_moves / plot_success."""
    fig = go.Figure()
    for algo, runs in _as_lists(logs_by_algo).items():
        xs, mean, std = _mean_std_band(runs, field, window)
        _line_with_band(fig, xs, mean, std, algo)
    fig.update_layout(title=title, xaxis_title="Episode", yaxis_title=f"{ylabel} (moving avg {window})")
    return fig


def plot_reward(logs_by_algo: dict[str, Any], window: int = 100) -> go.Figure:
    """Total reward vs training episodes (mean +/- std over seeds)."""
    return _single_metric_plot(logs_by_algo, "reward", "Total reward vs training episodes", "Reward", window)


def plot_moves(logs_by_algo: dict[str, Any], window: int = 100) -> go.Figure:
    """Average moves vs training episodes (mean +/- std over seeds)."""
    return _single_metric_plot(logs_by_algo, "moves", "Average moves vs training episodes", "Moves", window)


def plot_success(logs_by_algo: dict[str, Any], window: int = 100) -> go.Figure:
    """Success rate vs training episodes (mean +/- std over seeds)."""
    return _single_metric_plot(logs_by_algo, "success", "Success rate vs training episodes", "Success rate", window)


def plot_qlearning_vs_sarsa(logs_by_algo: dict[str, Any], window: int = 100) -> go.Figure:
    """Direct Q-Learning vs SARSA comparison (reward and success subplots)."""
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, subplot_titles=("Reward", "Success rate"))
    lists = _as_lists(logs_by_algo)
    for algo in ("qlearning", "sarsa"):
        runs = lists.get(algo, [])
        if not runs:
            continue
        for i, field in enumerate(("reward", "success"), start=1):
            xs, mean, std = _mean_std_band(runs, field, window)
            _line_with_band(fig, xs, mean, std, algo, row=i, col=1, show_legend=(i == 1))
    fig.update_layout(title="Q-Learning vs SARSA")
    fig.update_xaxes(title_text="Episode", row=2, col=1)
    return fig


def plot_drl_comparison(logs_by_algo: dict[str, Any], x: str = "episodes", window: int = 100) -> go.Figure:
    """DQN vs PPO vs A2C for reward/moves/success; tabular algos as thin dotted references."""
    lists = _as_lists(logs_by_algo)
    drl_keys = [k for k in lists if k.lower() in ("dqn", "ppo", "a2c")]
    tab_keys = [k for k in lists if k.lower() not in ("dqn", "ppo", "a2c")]
    fig = make_subplots(rows=3, cols=1, shared_xaxes=True, subplot_titles=("Reward", "Moves", "Success rate"))
    x_title = "Timestep" if x == "timesteps" else "Episode"
    for algo in drl_keys:
        for i, field in enumerate(("reward", "moves", "success"), start=1):
            xs, mean, std = _mean_std_band(lists[algo], field, window, x=x)
            _line_with_band(fig, xs, mean, std, algo, row=i, col=1, show_legend=(i == 1))
    for algo in tab_keys:
        for i, field in enumerate(("reward", "moves", "success"), start=1):
            xs, mean, _ = _mean_std_band(lists[algo], field, window, x=x)
            if len(xs):
                fig.add_trace(go.Scatter(x=xs, y=mean, mode="lines", name=f"{algo} (reference)", legendgroup=f"{algo}-ref",
                                         showlegend=(i == 1), opacity=0.7, line=dict(width=1, dash="dot", color=algo_color(algo))), row=i, col=1)
    fig.update_layout(title=f"DRL comparison vs {x_title.lower()}")
    fig.update_xaxes(title_text=x_title, row=3, col=1)
    return fig


def _best_dice(board: Any, q: Any) -> dict[int, int]:
    """Greedy dice per square from a policy dict or a Q table of shape (N+1, 7)."""
    if isinstance(q, dict):
        return {s: int(q[s]) for s in range(1, board.n + 1)}
    arr = np.asarray(q)
    return {s: int(np.argmax(arr[s, 1:7])) + 1 for s in range(1, board.n + 1)}


def plot_policy_heatmap(board: Any, q: Any) -> go.Figure:
    """Best dice value per square, laid out exactly like the board (square 1 bottom-left, zigzag)."""
    best = _best_dice(board, q)
    cols, rows = board_cols(board.n), board_rows(board.n)
    z = np.full((rows, cols), np.nan)
    text = np.full((rows, cols), "", dtype=object)
    for s in range(1, board.n + 1):
        c, r = square_xy(s, board.n)
        z[r, c] = best[s]
        text[r, c] = f"{s}: dice {best[s]}"
    fig = go.Figure(data=go.Heatmap(z=z, text=text, texttemplate="%{z}", hovertemplate="%{text}<extra></extra>",
                                    colorscale="Viridis", zmin=1, zmax=6, colorbar=dict(title="Dice"), xgap=2, ygap=2))
    fig.update_layout(title="Greedy dice per square", xaxis=dict(showticklabels=False, showgrid=False, zeroline=False),
                      yaxis=dict(showticklabels=False, showgrid=False, zeroline=False, scaleanchor="x"))
    return fig


def board_figure(board: Any, token_position: int | None = None) -> go.Figure:
    """Draw the board: numbered squares, ladder (green) and snake (red) arrows, optional token."""
    n = board.n
    pts = [square_xy(s, n) for s in range(1, n + 1)]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=[p[0] for p in pts], y=[p[1] for p in pts], mode="markers+text",
                             text=[str(s) for s in range(1, n + 1)], textposition="middle center", name="squares",
                             marker=dict(size=26, color="lightgrey", symbol="square"), textfont=dict(color="#0B1220", size=12)))
    for jumps, color in ((board.ladders, "green"), (board.snakes, "red")):
        for s, e in jumps.items():
            c0, r0 = square_xy(s, n)
            c1, r1 = square_xy(e, n)
            fig.add_annotation(x=c1, y=r1, ax=c0, ay=r0, xref="x", yref="y", axref="x", ayref="y",
                               showarrow=True, arrowhead=2, arrowcolor=color, arrowwidth=2)
    if token_position is not None:
        c, r = square_xy(int(token_position), n)
        fig.add_trace(go.Scatter(x=[c], y=[r], mode="markers", name="token", marker=dict(size=16, color="blue")))
    fig.update_layout(title="Board", showlegend=False,
                      xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
                      yaxis=dict(showgrid=False, zeroline=False, showticklabels=False, scaleanchor="x"))
    return fig


def save_figures(figs: dict[str, go.Figure], out_dir: str | Path) -> list[Path]:
    """Export figures as PNG (kaleido) or HTML fallback; return written paths."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    for name, fig in figs.items():
        png = out / f"{name}.png"
        try:
            fig.write_image(str(png))
            paths.append(png)
        except Exception:
            html = out / f"{name}.html"
            fig.write_html(str(html), include_plotlyjs="cdn")
            paths.append(html)
    return paths
