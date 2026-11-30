import sys; from pathlib import Path
import numpy as np
P = Path(__file__).resolve().parents[3]                    # repo root
EV = Path(__import__("os").environ.get("EVENTS_ROOT", P))   # folder holding data/vocabseq/events.parquet
R = P / "reader/step0/results_step0b"
sys.argv = ["x", str(EV), str(R)]
src = (P / "reader/step0/duration_probe.py").read_text().split("out = {}")[0]
ns = {}; exec(src, ns)
models, probe, valid, last, dur, sid = ns["models"], ns["probe"], ns["valid"], ns["last"], ns["dur"], ns["sid"]
view = ns["V"].view.to_numpy()
rows = np.flatnonzero(valid & ~last)
lg = np.log(dur[rows]); v = view[rows]
print("mean log gap by corpus:", {u: round(float(np.exp(lg[v == u].mean())), 3) for u in np.unique(v)})
cm = np.array([lg[v == u].mean() for u in v])            # corpus-mean target
print("r(corpus mean only, true gap) =", round(float(np.corrcoef(cm, lg)[0, 1]), 3))
def within(pred, yv):                                     # remove corpus means from both
    pm = np.array([pred[v == u].mean() for u in v]); ym = np.array([yv[v == u].mean() for u in v])
    return np.corrcoef(pred - pm, yv - ym)[0, 1]
for m in ["inc", "w1", "mean"]:
    out = []
    for c in ["B", "B_shift", "A", "A_shift"]:
        pred, yv, _ = probe(models[m][c], rows)
        out.append(f"{c}: r={np.corrcoef(pred, yv)[0,1]:.2f} within-corpus={within(pred, yv):.2f}")
    print(m, " | ".join(out))
