"""Stage 6c: dynamic board. Usage: python experiments/run_6c.py [--seeds 3] [--quick]
Prints Checkpoint 6c PASS/FAIL and writes experiments/results/ext6c_table.csv and ext6c_curves.html."""
import argparse, sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd
from src.extensions.dynamic import board_stream, run_stream, unseen_eval, adaptation_episodes

ap = argparse.ArgumentParser(); ap.add_argument("--seeds", type=int, default=3); ap.add_argument("--quick", action="store_true")
a = ap.parse_args()
KS = (100, 400) if a.quick else (200, 1000)
NB, EV = (8, 20) if a.quick else (12, 20)
test = board_stream(50, 5, 5, 30, 5000)
rows, curves = [], {}
for k in KS:
    for kind in ("random", "blind", "fresh", "features"):
        res = []
        for sd in range(a.seeds):
            boards = board_stream(50, 5, 5, NB, 100 * sd)
            ev = max(EV, k // 10)
            out = run_stream(kind, boards, k, sd, eval_every=ev)
            first, med, frac = adaptation_episodes(out["curves"], ev, skip_blocks=3)
            u = unseen_eval(out, kind, test)
            res.append((first, med, frac, u["success"], u["rolls"]))
            if sd == 0:
                curves[(k, kind)] = out["curves"]
        r = np.array(res, dtype=float)
        rows.append(dict(k=k, agent=kind, success_at_change=r[:, 0].mean(), median_ep_to_90=np.nanmedian(r[:, 1]),
                         blocks_reaching_90=r[:, 2].mean(), unseen_success=r[:, 3].mean(), unseen_rolls=np.nanmean(r[:, 4])))
t = pd.DataFrame(rows).round(3)
out_dir = pathlib.Path(__file__).resolve().parent / "results"; out_dir.mkdir(exist_ok=True)
t.to_csv(out_dir / "ext6c_table.csv", index=False)
print(t.to_string(index=False))
# plot: success at the start of each block (episode 0 after a change) across board changes
try:
    import plotly.graph_objects as go
    fig = go.Figure()
    for (k, kind), c in curves.items():
        if k == KS[-1]:
            fig.add_scatter(x=list(range(1, len(c) + 1)), y=[b[0] for b in c], mode="lines+markers", name=kind)
    fig.update_layout(title=f"Greedy success on the new board right after each change (k={KS[-1]})", xaxis_title="board change #", yaxis_title="success")
    fig.write_html(out_dir / "ext6c_curves.html")
except ImportError:
    print('plotly not installed: curves plot skipped')
big = t[t.k == KS[-1]].set_index("agent")
feat_ok = big.loc["features", "unseen_success"] >= 0.9
print(f"Hypothesis 'a feature-based agent transfers to unseen boards (>= 0.9 success)': {'CONFIRMED' if feat_ok else 'NOT CONFIRMED'} "
      f"({big.loc['features', 'unseen_success']:.3f}); it varies strongly between seeds, see the report.")
ok = bool(np.isfinite(t.drop(columns='agent')).all().all()) and big.loc["fresh", "unseen_success"] > big.loc["blind", "unseen_success"]
print("Checkpoint 6c", "PASS" if ok else "FAIL", "(mechanics finite and a fresh restart beats a stale table on unseen boards)")
