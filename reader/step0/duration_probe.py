"""Duration probe on the Step 0b outputs (no MEG needed): can the gap to the next word onset be read from a model's
50 output scores? Ridge regression from the per-row log-probabilities to log duration, cross-validated by
sentence; Pearson r with a sentence-bootstrap 95% CI. Outputs are a lower bound on what hidden states carry.

    python reader/step0/duration_probe.py <dir with events.parquet under data/vocabseq and vocabseq/> [results dir]

Target = gap to the next onset; for the last word of a sentence there is no next onset and its own duration is used
(as step0.py does), reported separately because only the epoch end (last word + 1 s) could reveal it.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(sys.argv[1])
RES = Path(sys.argv[2] if len(sys.argv) > 2 else Path(__file__).parent / "results_step0b")
MEMBERS = sys.argv[3].split(",") if len(sys.argv) > 3 else ["inc", "b0", "b1", "w1"]
CONDS = ["B", "B_shift", "B_shift_even", "B_zero", "A", "A_shift"]
VIEWS = {"TIMIT": {("TIMIT", 12), ("TIMIT", 13), ("TIMIT", 14)}, "MOCHA": {("MOCHATIMIT", 2)},
         "Sherlock": {("Sherlock1", 11), ("Sherlock1", 12)}}

# ---- validator rows, exactly as step0.py builds them
ev = pd.read_parquet(ROOT / "data/vocabseq/events.parquet")
ev = ev[ev.sent >= 0].reset_index(drop=True)
ev["view"] = [next((v for v, s in VIEWS.items() if k in s), "") for k in zip(ev.task, ev.session)]
ev["text"] = ev.groupby(["rec", "sent"]).word.transform(" ".join)
seen = set(ev.text[(ev.view == "") & ~((ev.task == "MOCHATIMIT") & (ev.session == 3))])
keep, kept = [], set()
for _, g in ev[ev.view != ""].groupby(["rec", "sent"], sort=False):
    txt = g.text.iat[0]
    if 4 <= len(g) <= 9 and txt not in seen and txt not in kept:
        kept.add(txt)
        keep.append(g.sort_values("t"))
V = pd.concat(keep, ignore_index=True)
V["sid"] = V.groupby(["rec", "sent"], sort=False).ngroup()
nxt = V.groupby("sid").t.shift(-1).to_numpy()
last = np.isnan(nxt)
dur = np.where(last, V.dur.to_numpy(), nxt - V.t.to_numpy())

D = {t: np.load(RES / f"step0_scores_{t}.npz", allow_pickle=True) for t in MEMBERS}
d0 = D[MEMBERS[0]]
assert len(V) == len(d0["y"]) and (V.label.to_numpy() == d0["y"]).all() and (V.word.to_numpy() == d0["word"]).all(), \
    "rebuilt validator rows differ from the saved scores"
sid = d0["sid"]
valid = np.all([D[t]["valid"] for t in D], 0)
lsm = lambda L: L - np.logaddexp.reduce(L, 1, keepdims=True)
models = {t: {c: lsm(D[t][c]) for c in CONDS} for t in MEMBERS}
models["mean"] = {c: np.mean([models[t][c] for t in MEMBERS], 0) for c in CONDS}
rng = np.random.default_rng(0)


def probe(X, rows, lam=10.0, folds=5):
    """Out-of-fold ridge predictions of log duration on `rows` (folds split by sentence)."""
    X, yv, s = X[rows], np.log(dur[rows]), sid[rows]
    X = np.concatenate([X - X.mean(0), np.ones((len(X), 1))], 1)
    fold = (np.unique(s, return_inverse=True)[1] * 7919) % folds
    pred = np.zeros(len(yv))
    for f in range(folds):
        tr, te = fold != f, fold == f
        A = X[tr].T @ X[tr] + lam * np.eye(X.shape[1])
        pred[te] = X[te] @ np.linalg.solve(A, X[tr].T @ yv[tr])
    return pred, yv, s


def r_ci(pred, yv, s, reps=1000):
    u, inv = np.unique(s, return_inverse=True)
    idx = [np.flatnonzero(inv == j) for j in range(len(u))]
    boot = []
    for _ in range(reps):
        b = np.concatenate([idx[j] for j in rng.integers(0, len(u), len(u))])
        boot.append(np.corrcoef(pred[b], yv[b])[0, 1])
    return round(float(np.corrcoef(pred, yv)[0, 1]), 3), np.percentile(boot, [2.5, 97.5]).round(3).tolist()


out = {}
for name, rows in [("non-final words", np.flatnonzero(valid & ~last)), ("sentence-final words", np.flatnonzero(valid & last))]:
    out[name] = {"n": int(len(rows)), "models": {}}
    print(f"\n== {name}: {len(rows)} words | Pearson r of predicted vs true log duration [95% CI]")
    print(f"{'model':6s} " + " ".join(f"{c:>20s}" for c in CONDS))
    for m, S in models.items():
        res = {c: r_ci(*probe(S[c], rows)) for c in CONDS}
        out[name]["models"][m] = {c: {"r": r, "ci95": ci} for c, (r, ci) in res.items()}
        print(f"{m:6s} " + " ".join(f"{r:+.2f} [{ci[0]:+.2f},{ci[1]:+.2f}]".rjust(20) for r, ci in res.values()))
json.dump(out, open(RES / "duration_probe.json", "w"), indent=1)
