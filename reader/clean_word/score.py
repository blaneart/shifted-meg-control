"""Score clean per-word models from saved single-window logits (step0.py STEP0_HEAD=cls, or the 'A' readouts of the
Step 0b members). Pipeline: 50-way logits of one window -> minus tau * log word frequency -> 51-state text bigram
(final A's settings, no tuning). Every score is paired with the same pipeline on MEG shifted by +30 s; a clean model
must fall to the no-MEG level there. BAcc@10, 95% CI = bootstrap over sentences.

    python reader/clean_word/score.py <dir with step0_scores_<tag>.npz> tag[+tag...] [tag[+tag...] ...]
"""
import pickle
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
HF = next(p for p in (ROOT / "holdout_fusion", ROOT / "dist/pnpl-deep-final/holdout_fusion") if p.exists())
sys.path.insert(0, str(HF))
import fusion as F  # noqa: E402
import fusion51 as G  # noqa: E402

TAU, GAMMA, RHO, KAPPA = 0.55, 0.5, 0.5, -3.0
TB = pickle.load(open(HF / "tables51.pkl", "rb"))["short"]
LP = TB["logprior"]
RES, SPECS = Path(sys.argv[1]), sys.argv[2:]
tags = sorted({t for s in SPECS for t in s.split("+")})
D = {t: np.load(RES / f"step0_scores_{t}.npz", allow_pickle=True) for t in tags}
d0 = D[tags[0]]
y, sid = d0["y"], d0["sid"]
assert all((D[t]["y"] == y).all() for t in tags)
valid = np.all([D[t]["valid"] for t in tags], 0)
groups = [np.flatnonzero(sid == s) for s in range(sid.max() + 1)]
lsm = lambda L: L - np.logaddexp.reduce(L, 1, keepdims=True)
rows = np.flatnonzero((y >= 0) & valid)
C = np.eye(50)[y[rows]]
s_, inv = np.unique(sid[rows], return_inverse=True)
W = np.random.default_rng(0).multinomial(len(s_), np.full(len(s_), 1 / len(s_)), size=1000)[:, inv].astype(np.float32)


def hmm(eh):
    E = np.concatenate([eh - TAU * LP, np.full((len(eh), 1), KAPPA)], 1)
    out = eh - TAU * LP
    for b in F.batch_groups(groups).values():
        out[b] = G.forward_backward51(E[b], GAMMA * TB["trans"])[..., :50] - RHO * GAMMA * LP
    return out


def score(S):
    h = (np.argsort(-S[rows], 1)[:, :10] == y[rows, None]).any(1)
    num, den = (h[:, None] * C).sum(0), C.sum(0)
    n2, d2 = (W * h) @ C, W @ C
    return float(np.mean(num[den > 0] / den[den > 0])), np.nanmean(np.where(d2 > 0, n2 / np.maximum(d2, 1e-9), np.nan), 1)


fmt = lambda p, b: f"{p:.3f} [{np.percentile(b, 2.5):.2f},{np.percentile(b, 97.5):.2f}]"
nomeg = score(hmm(np.zeros((len(y), 50))))
print(f"{len(rows)} scored words, {len(s_)} sentences | no MEG (prior + bigram): {fmt(*nomeg)}")
print(f"{'model':28s} {'raw':>18s} {'raw +30s':>18s} {'+prior+bigram':>18s} {'same, +30s':>18s} {'real - shifted':>22s} {'other shifts':>20s}")
for spec in SPECS:
    ens = lambda k: np.mean([lsm(D[t][k]) for t in spec.split("+")], 0)
    a, ash, c, csh = score(ens("A")), score(ens("A_shift")), score(hmm(ens("A"))), score(hmm(ens("A_shift")))
    d = c[1] - csh[1]
    others = [f"{score(hmm(ens(k)))[0]:.3f}" for k in d0.files if k.startswith("A_shift_") and all(k in D[t].files for t in spec.split("+"))]
    print(f"{spec:28s} {fmt(*a):>18s} {fmt(*ash):>18s} {fmt(*c):>18s} {fmt(*csh):>18s} "
          f"{c[0] - csh[0]:+.3f} [{np.percentile(d, 2.5):+.2f},{np.percentile(d, 97.5):+.2f}] {' '.join(others):>20s}")
