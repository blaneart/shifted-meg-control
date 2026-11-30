"""Recompute numbers added to the paper on 2026-11-28 from the saved per-row scores (no MEG, no checkpoints).
Run from the repo root: EVENTS_ROOT=<folder with data/vocabseq/events.parquet> python reader/step0/review_recheck_2026-11-28/recheck.py
(recheck_v2.py: first-run w1 decoder numbers; gap_corpus.py: within-corpus gap probe). Output: output.txt, gap_corpus_output.txt."""
"""Recompute paper numbers that have no saved source, from reader/step0 saved per-row scores.
Same decoder (step0.hmm), metric (step0.bacc/hit) and probe (duration_probe.probe) as the originals."""
import pickle, sys
from pathlib import Path
import numpy as np, pandas as pd

P = Path(__file__).resolve().parents[3]                    # repo root
EV = Path(__import__("os").environ.get("EVENTS_ROOT", P))   # folder holding data/vocabseq/events.parquet
sys.path[:0] = [str(P), str(P / "holdout_fusion")]
import fusion as F, fusion51 as G  # noqa: E402

TAU, GAMMA, RHO, KAPPA = 0.55, 0.5, 0.5, -3.0
TB = pickle.load(open(P / "holdout_fusion/tables51.pkl", "rb"))["short"]; LP = TB["logprior"]
lsm = lambda L: L - np.logaddexp.reduce(L, 1, keepdims=True)
hit = lambda S, yy: (np.argsort(-S, 1)[:, :10] == yy[:, None]).any(1)

def hmm(eh, gs):
    E = np.concatenate([eh - TAU * LP, np.full((len(eh), 1), KAPPA)], 1)
    out = eh - TAU * LP
    for b in F.batch_groups(gs).values():
        out[b] = G.forward_backward51(E[b], GAMMA * TB["trans"])[..., :50] - RHO * GAMMA * LP
    return out

def bacc(h, yy):
    C = np.eye(50)[yy]; num, den = (h[:, None] * C).sum(0), C.sum(0)
    return float(np.mean(num[den > 0] / den[den > 0]))

def boot_diff(ha, hb, yy, s, reps=1000, seed=0):
    rng = np.random.default_rng(seed); u, inv = np.unique(s, return_inverse=True)
    W = rng.multinomial(len(u), np.full(len(u), 1 / len(u)), size=reps)[:, inv].astype(float)
    C = np.eye(50)[yy]
    def b(h):
        num, den = (W * h) @ C, W @ C
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.nanmean(np.where(den > 0, num / den, np.nan), 1)
    return np.percentile(b(ha) - b(hb), [2.5, 97.5]).round(3).tolist()

R = P / "reader/step0/results_step0b"
M = ["inc", "b0", "b1", "w1"]; CONDS = ["B", "B_shift", "B_shift_even", "B_zero"]
D = {t: np.load(R / f"step0_scores_{t}.npz", allow_pickle=True) for t in M}
d0 = D["inc"]; y, sid, view = d0["y"], d0["sid"], d0["view"]
valid = np.all([D[t]["valid"] for t in M], 0)
models = {t: {c: lsm(D[t][c]) for c in CONDS} for t in M}
models["ens"] = {c: np.mean([models[t][c] for t in M], 0) for c in CONDS}
groups = [np.flatnonzero(sid == s) for s in range(sid.max() + 1)]
sc = np.flatnonzero(valid & (y >= 0))
print("scored rows", len(sc), "sentences", len(np.unique(sid[sc])))

print("\n== classes present")
for v in ["all", "TIMIT", "Sherlock", "MOCHA"]:
    r = sc if v == "all" else sc[view[sc] == v]
    print(v, len(r), "classes", len(np.unique(y[r])))

print("\n== pre / post decoder, 587 rows")
for m, S in models.items():
    pre = {c: hit(S[c][sc], y[sc]) for c in CONDS}
    post = {c: hit(hmm(S[c], groups)[sc], y[sc]) for c in CONDS}
    f = lambda H: " ".join(f"{c[2:] or 'Real'}={bacc(H[c], y[sc]):.3f}" for c in CONDS)
    dl = bacc(post["B"], y[sc]) - bacc(post["B_shift"], y[sc])
    ds = bacc(post["B_shift"], y[sc]) - bacc(post["B_shift_even"], y[sc])
    print(f"{m:4s} pre  {f(pre)}\n     post {f(post)} | post dLocked {dl:+.3f} {boot_diff(post['B'], post['B_shift'], y[sc], sid[sc])}"
          f" dSpacing {ds:+.3f} {boot_diff(post['B_shift'], post['B_shift_even'], y[sc], sid[sc])}")

print("\n== gap probe: per-condition fit vs Real-trained transfer (non-final rows)")
ev = pd.read_parquet(EV / "data/vocabseq/events.parquet")
sys.argv = ["x", str(EV), str(R)]
src = (P / "reader/step0/duration_probe.py").read_text().split("D = {t:")[0]   # row rebuild only
ns = {}; exec(src, ns)
dur, last = ns["dur"], ns["last"]
rows = np.flatnonzero(valid & ~last)
yv, s = np.log(dur[rows]), sid[rows]
fold = (np.unique(s, return_inverse=True)[1] * 7919) % 5
def design(X): return np.concatenate([X - X.mean(0), np.ones((len(X), 1))], 1)
for m, S in models.items():
    Xr = design(S["B"][rows]); per, tr_pred = {}, {c: np.zeros(len(yv)) for c in CONDS}; ws = {}
    for c in CONDS:
        Xc = design(S[c][rows]); pred = np.zeros(len(yv)); wl = []
        for f in range(5):
            tr, te = fold != f, fold == f
            w = np.linalg.solve(Xc[tr].T @ Xc[tr] + 10 * np.eye(Xc.shape[1]), Xc[tr].T @ yv[tr]); pred[te] = Xc[te] @ w; wl.append(w)
            if c == "B":
                for c2 in CONDS:   # frozen Real weights on other conditions (each centred on its own mean, as the probe does)
                    tr_pred[c2][te] = design(S[c2][rows])[te] @ w
        per[c] = np.corrcoef(pred, yv)[0, 1]; ws[c] = np.mean(wl, 0)[:-1]
    cos = ws["B"] @ ws["B_shift"] / np.linalg.norm(ws["B"]) / np.linalg.norm(ws["B_shift"])
    print(f"{m:4s} per-cond " + " ".join(f"{c}={per[c]:.2f}" for c in CONDS)
          + " | transfer " + " ".join(f"{c}={np.corrcoef(tr_pred[c], yv)[0, 1]:.2f}" for c in CONDS[1:]) + f" | cos(Real,Shift)={cos:.2f}")
