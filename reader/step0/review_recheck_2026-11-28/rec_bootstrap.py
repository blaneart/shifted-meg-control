"""Recording-level (cluster) bootstrap for the ensemble decomposition on the 587 validation words (pre-decoder).
Run from the repo root: EVENTS_ROOT=<folder with data/vocabseq/events.parquet> python reader/step0/review_recheck_2026-11-28/rec_bootstrap.py"""
import os, sys
from pathlib import Path
import numpy as np
P = Path(__file__).resolve().parents[3]; EV = Path(os.environ.get("EVENTS_ROOT", P)); R = P / "reader/step0/results_step0b"
sys.argv = ["x", str(EV), str(R)]
ns = {}; exec((P / "reader/step0/duration_probe.py").read_text().split("rng = np.random")[0], ns)
V, valid, models = ns["V"], ns["valid"], ns["models"]
y = V.label.to_numpy(); rec = V.rec.to_numpy(); sc = np.flatnonzero(valid & (y >= 0))
hit = lambda S: (np.argsort(-S[sc], 1)[:, :10] == y[sc, None]).any(1)
H = {c: hit(models["mean"][c]).astype(float) for c in ["B", "B_shift", "B_shift_even", "B_zero"]}
C = np.eye(50)[y[sc]]
def bacc(w, h):
    num, den = (w * h) @ C, w @ C
    return np.nanmean(np.where(den > 0, num / np.where(den > 0, den, 1), np.nan), -1)
recs, inv = np.unique(rec[sc], return_inverse=True)
print("recordings:", dict(zip(recs, np.bincount(inv))))
rng = np.random.default_rng(0)
W = rng.multinomial(len(recs), np.full(len(recs), 1 / len(recs)), size=2000)[:, inv].astype(float)
one = np.ones(len(sc))
for name, a, b in [("dLocked", "B", "B_shift"), ("dSpacing", "B_shift", "B_shift_even"), ("Shift-Zero", "B_shift", "B_zero")]:
    pt = bacc(one, H[a]) - bacc(one, H[b]); bs = bacc(W, H[a]) - bacc(W, H[b])
    sp = bs - (bacc(W, H["B_shift"]) - bacc(W, H["B_shift_even"]))
    print(f"{name}: {pt:+.3f}  recording-bootstrap 95% [{np.nanpercentile(bs, 2.5):+.3f}, {np.nanpercentile(bs, 97.5):+.3f}]")
d = (bacc(W, H["B_shift"]) - bacc(W, H["B_shift_even"])) - (bacc(W, H["B"]) - bacc(W, H["B_shift"]))
print(f"dSpacing - dLocked recording-bootstrap 95% [{np.nanpercentile(d, 2.5):+.3f}, {np.nanpercentile(d, 97.5):+.3f}]")
# leave-one-recording-out
for r in recs:
    w = (rec[sc] != r).astype(float)
    print(f"  without {r}: dLocked {bacc(w, H['B']) - bacc(w, H['B_shift']):+.3f} dSpacing {bacc(w, H['B_shift']) - bacc(w, H['B_shift_even']):+.3f}")
