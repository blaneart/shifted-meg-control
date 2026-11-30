"""Ceiling for the gap probe: how well does the true word identity alone predict log(gap to next onset)?
Out-of-fold per-type mean (same five sentence-split folds as duration_probe.py), on the same 1,612 non-final rows.
Run from the repo root: EVENTS_ROOT=<folder with data/vocabseq/events.parquet> python reader/step0/review_recheck_2026-11-28/gap_identity_ceiling.py"""
import os, sys
from pathlib import Path
import numpy as np, pandas as pd
P = Path(__file__).resolve().parents[3]; EV = Path(os.environ.get("EVENTS_ROOT", P)); R = P / "reader/step0/results_step0b"
sys.argv = ["x", str(EV), str(R)]
ns = {}; exec((P / "reader/step0/duration_probe.py").read_text().split("out = {}")[0], ns)
V, valid, last, dur, sid, probe, models = ns["V"], ns["valid"], ns["last"], ns["dur"], ns["sid"], ns["probe"], ns["models"]
rows = np.flatnonzero(valid & ~last); yv = np.log(dur[rows]); s = sid[rows]
fold = (np.unique(s, return_inverse=True)[1] * 7919) % 5
# word identity from all validation sentences is not enough data per type; fit type means on the training transcripts
ev = pd.read_parquet(EV / "data/vocabseq/events.parquet"); ev = ev[ev.sent >= 0].sort_values(["rec", "sent", "t"])
nx = ev.groupby(["rec", "sent"]).t.shift(-1); g = nx - ev.t
ev = ev[g > 0].assign(lg=np.log(g[g > 0]))                       # drop final words and zero gaps
heldout = set(V.rec.unique()); tr = ev[~ev.rec.isin(heldout)]
words = V.word.to_numpy()[rows]; lab = V.label.to_numpy()[rows]
def oof_type_mean(keys_tr, y_tr, keys_ev):
    m = pd.Series(y_tr).groupby(keys_tr).mean(); return pd.Series(keys_ev).map(m).fillna(y_tr.mean()).to_numpy()
full = oof_type_mean(tr.word.to_numpy(), tr.lg.to_numpy(), words)              # every word type
tr_lab = tr.label.to_numpy() if "label" in tr else np.full(len(tr), -1)
key50 = lambda w, l: np.where(l >= 0, w, "<OOV>")
v50 = oof_type_mean(key50(tr.word.to_numpy(), tr_lab), tr.lg.to_numpy(), key50(words, lab))   # 50 words + one OOV class
# identity + position/length (what Zero also has): ridge on [type-mean, k, n] within the validation folds
k, n = V.groupby("sid").cumcount().to_numpy()[rows], V.groupby("sid").word.transform("size").to_numpy()[rows]
X = np.column_stack([full, k, n, k / n]); pred = np.zeros(len(yv))
for f in range(5):
    a, b = fold != f, fold == f; A = np.column_stack([X[a], np.ones(a.sum())])
    w = np.linalg.lstsq(A, yv[a], rcond=None)[0]; pred[b] = np.column_stack([X[b], np.ones(b.sum())]) @ w
r = lambda p: np.corrcoef(p, yv)[0, 1]
print(f"rows {len(rows)} | training tokens {len(tr)} | types {tr.word.nunique()}")
print(f"identity (all types) r = {r(full):.2f} | 50 words + OOV r = {r(v50):.2f} | identity + position/length r = {r(pred):.2f}")
print(f"for comparison, ensemble outputs: Real r = {r(probe(models['mean']['B'], rows)[0]):.2f}, Shift r = {r(probe(models['mean']['B_shift'], rows)[0]):.2f}")
