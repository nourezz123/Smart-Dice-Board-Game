"""Save and load experiment runs (Stage 4); shared by the analysis notebook and the app."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.train import TrainLog

_ARRAYS = ("reward", "moves", "success", "epsilon")
_LISTS = ("eval_episode", "eval_success", "eval_moves", "eval_reward", "eval_timestep")


def run_stem(board_id: int, algo: str, seed: int) -> str:
    """File stem shared by the .npz and .json of one run."""
    return f"board{board_id}_{algo}_seed{seed}"


def run_paths(out_dir: str | Path, board_id: int, algo: str, seed: int) -> tuple[Path, Path]:
    """(npz path, json path) of one run under <out_dir>/runs/."""
    base = Path(out_dir) / "runs" / run_stem(board_id, algo, seed)
    return base.with_suffix(".npz"), base.with_suffix(".json")


def run_done(out_dir: str | Path, board_id: int, algo: str, seed: int) -> bool:
    """True when both output files of a run exist (used for resuming)."""
    npz, js = run_paths(out_dir, board_id, algo, seed)
    return npz.exists() and js.exists()


def _jsonable(o: Any) -> Any:
    """Convert numpy scalars so json can write them."""
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(f"not serialisable: {type(o)}")


def save_run(out_dir: str | Path, board_id: int, algo: str, seed: int, log: TrainLog,
             summary: dict, policy: dict[int, int] | None = None) -> None:
    """Write one run: arrays to .npz, summary to .json (json written last = run is complete)."""
    npz, js = run_paths(out_dir, board_id, algo, seed)
    npz.parent.mkdir(parents=True, exist_ok=True)
    data: dict[str, np.ndarray] = {k: np.asarray(getattr(log, k)) for k in _ARRAYS}
    for k in _LISTS:
        data[k] = np.asarray(getattr(log, k, []) or [], dtype=float)
    if log.q is not None:
        data["q"] = np.asarray(log.q)
    if log.timesteps is not None:
        data["timesteps"] = np.asarray(log.timesteps)
    if policy:
        n = max(policy)
        data["policy"] = np.array([policy[s] for s in range(1, n + 1)], dtype=int)
    np.savez_compressed(npz, **data)
    js.write_text(json.dumps(summary, default=_jsonable, allow_nan=True), encoding="utf-8")


def load_log(npz_path: str | Path) -> TrainLog:
    """Rebuild a TrainLog from a saved .npz."""
    d = np.load(npz_path)
    log = TrainLog(
        reward=d["reward"], moves=d["moves"].astype(int), success=d["success"].astype(bool), epsilon=d["epsilon"],
        eval_episode=[int(v) for v in d["eval_episode"]],
        eval_success=[float(v) for v in d["eval_success"]],
        eval_moves=[float(v) for v in d["eval_moves"]],
        eval_reward=[float(v) for v in d["eval_reward"]],
        q=d["q"] if "q" in d.files else None,
        timesteps=d["timesteps"] if "timesteps" in d.files else None,
        eval_timestep=[int(v) for v in d["eval_timestep"]],
    )
    return log


def load_policy(npz_path: str | Path) -> dict[int, int] | None:
    """Greedy dice per square saved with a run (None if absent)."""
    d = np.load(npz_path)
    if "policy" not in d.files:
        return None
    return {i + 1: int(v) for i, v in enumerate(d["policy"])}


def load_logs(out_dir: str | Path, board_id: int, algos: list[str] | None = None) -> dict[str, list[TrainLog]]:
    """{algo: [TrainLog per seed]} for one board, from <out_dir>/runs/."""
    runs = Path(out_dir) / "runs"
    out: dict[str, list[TrainLog]] = {}
    for f in sorted(runs.glob(f"board{board_id}_*_seed*.npz")):
        algo = f.stem[len(f"board{board_id}_"):].rsplit("_seed", 1)[0]
        if algos is not None and algo not in algos:
            continue
        out.setdefault(algo, []).append(load_log(f))
    return out


def load_summaries(out_dir: str | Path, boards: list[int] | None = None, algos: list[str] | None = None) -> list[dict]:
    """All per-run summaries (dicts) found under <out_dir>/runs/."""
    rows: list[dict] = []
    for f in sorted((Path(out_dir) / "runs").glob("*.json")):
        s = json.loads(f.read_text(encoding="utf-8"))
        if boards is not None and s.get("board_id") not in boards:
            continue
        if algos is not None and s.get("algo") not in algos:
            continue
        rows.append(s)
    return rows


def summaries_frame(rows: list[dict]) -> pd.DataFrame:
    """Per-run summaries as a DataFrame (one row per run)."""
    return pd.DataFrame(rows)
