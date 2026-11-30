"""Step 0b (Kaggle CPU kernel, or locally with STEP0_IN / STEP0_WORK / STEP0_LIMIT): the Step 0 controls for every
sentence-context member of the ens4 submission and for their equal log-prob mean.

Runs reader/step0/step0.py once per member (the window length is fixed at import, hence one process each), then
scores all models on the same rows. Per model, BAcc@10 on scored validator rows splits into
  prior      = B_zero                     all-zero MEG: word position, sentence length, class prior
  overlap    = B_shift - B_shift_even     MEG +30 s; real onset spacing vs even spacing: timing read through overlap
  timelocked = B - B_shift                real MEG vs MEG +30 s at identical window placement
(B_shift_even - B_zero is reported as 'other'.) 95% CIs: paired bootstrap over sentences.
"""
import glob
import json
import os
import subprocess
import sys

import numpy as np

IN = os.environ.get("STEP0_IN", "/kaggle/input")
WORK = os.environ.get("STEP0_WORK", "/kaggle/working")
find = lambda name: sorted(glob.glob(f"{IN}/**/{name}", recursive=True))
MEMBERS = {  # tag: (encoder, context stage, window "pre,post" at 125 Hz)
    "inc": ("inc_best.pt", "inc_ctx.pt", "62,312"),      # subject-0-only incumbent ep133, 3 s
    "b0": ("b0_best.pt", "b0_ctx.pt", "62,312"),         # broad_fv seed 0, 3 s
    "b1": ("b1_best.pt", "b1_ctx.pt", "62,312"),         # broad_fv seed 1, 3 s
    "w1": ("w1_best.pt", "w1_ctx_v1nt_refit.pt", "0,124"),   # broad_fv, 1 s (Step 0 v2 system)
}
if os.environ.get("STEP0_MEMBERS"):                      # other model sets, e.g. reader/clean_word/kernel_ctx
    MEMBERS = {t: tuple(v) for t, v in json.loads(os.environ["STEP0_MEMBERS"]).items()}
SHIFTS = os.environ.get("STEP0_SHIFTS", "-30,60,120")
REPS = 1000

for tag, (enc, ctx, win) in MEMBERS.items():
    if not os.path.exists(f"{WORK}/step0_scores_{tag}.npz"):
        subprocess.run([sys.executable, find("step0.py")[0]], check=True,
                       env={**os.environ, "STEP0_TAG": tag, "STEP0_ENC": enc, "STEP0_CTX": ctx, "STEP0_WIN": win,
                            "STEP0_SHIFTS": SHIFTS})

D = {t: np.load(f"{WORK}/step0_scores_{t}.npz", allow_pickle=True) for t in MEMBERS}
FIRST = next(iter(MEMBERS))
d0 = D[FIRST]
y, sid, view = d0["y"], d0["sid"], d0["view"].astype(str)
assert all((D[t]["y"] == y).all() for t in D)
valid = np.all([D[t]["valid"] for t in D], 0)            # rows whose shifted epochs fit the recording for every member
lsm = lambda L: L - np.logaddexp.reduce(L, 1, keepdims=True)
KEYS = [k for k in d0.files if k[:2] in ("A", "A_", "B", "B_") and all(k in D[t].files for t in D)]
models = {t: {k: D[t][k] for k in KEYS} for t in D}
if "STEP0_MEMBERS" not in os.environ:
    models["ens4"] = {k: np.mean([lsm(D[t][k]) for t in D], 0) for k in KEYS}
rng = np.random.default_rng(0)


def score(S, rows):
    """BAcc@10 per readout, the decomposition and paired sentence-bootstrap CIs on `rows`."""
    C = np.eye(50)[y[rows]]
    s, inv = np.unique(sid[rows], return_inverse=True)
    W = rng.multinomial(len(s), np.full(len(s), 1 / len(s)), size=REPS)[:, inv].astype(np.float32)
    point, boot = {}, {}
    for k, Sc in S.items():
        h = (np.argsort(-Sc[rows], 1)[:, :10] == y[rows, None]).any(1)
        num, den = (h[:, None] * C).sum(0), C.sum(0)
        point[k] = float(np.mean(num[den > 0] / den[den > 0]))
        num, den = (W * h) @ C, W @ C
        with np.errstate(invalid="ignore", divide="ignore"):
            boot[k] = np.nanmean(np.where(den > 0, num / den, np.nan), 1)
    terms = {"timelocked": ("B", "B_shift"), "overlap": ("B_shift", "B_shift_even"), "other": ("B_shift_even", "B_zero"),
             "own window timelocked": ("A", "A_shift")}
    terms.update({f"B - {k}": ("B", k) for k in S if k.startswith("B_shift_") and k != "B_shift_even"})
    ci = lambda b: np.percentile(b, [2.5, 97.5]).round(4).tolist()
    out = {k: {"bacc10": round(point[k], 4), "ci95": ci(boot[k])} for k in S}
    out["diffs"] = {name: {"delta": round(point[a] - point[b], 4), "ci95": ci(boot[a] - boot[b])}
                    for name, (a, b) in terms.items()}
    dd = (boot["B_shift"] - boot["B_shift_even"]) - (boot["B"] - boot["B_shift"])
    out["diffs"]["overlap - timelocked"] = {
        "delta": round(point["B_shift"] - point["B_shift_even"] - point["B"] + point["B_shift"], 4), "ci95": ci(dd)}
    out["n_scored"], out["n_sentences"] = int(len(rows)), int(len(s))
    return out


res = {"members": {t: list(v) for t, v in MEMBERS.items()}, "shifts_s": [30.0] + [float(s) for s in SHIFTS.split(",") if s],
       "rows_dropped_by_shift": int(((y >= 0) & ~valid).sum()), "views": {}}
for v in ["all", *sorted(set(view))]:
    rows = np.flatnonzero((y >= 0) & valid & ((view == v) | (v == "all")))
    res["views"][v] = {m: score(S, rows) for m, S in models.items()}
json.dump(res, open(f"{WORK}/step0b_results.json", "w"), indent=1)

# same metric as step0.py: on its own row set the w1 numbers must reproduce its JSON
own = json.load(open(f"{WORK}/step0_results_{FIRST}.json"))["views"]["all"]
chk = score(models[FIRST], np.flatnonzero((y >= 0) & D[FIRST]["valid"]))["B"]["bacc10"]
assert abs(chk - own["B"]["bacc10"]) < 1e-4, (chk, own["B"]["bacc10"])

for v, by_model in res["views"].items():
    print(f"\n== {v}: {next(iter(by_model.values()))['n_scored']} scored rows")
    print(f"{'model':6s} {'B':>6s} {'B+30':>6s} {'even':>6s} {'zero':>6s} {'A':>6s} {'A+30':>6s} | "
          f"{'timelocked':>22s} {'overlap':>22s} {'overlap-timelocked':>22s}")
    for m, r in by_model.items():
        f = lambda d: f"{d['delta']:+.3f} [{d['ci95'][0]:+.2f},{d['ci95'][1]:+.2f}]"
        print(f"{m:6s} " + " ".join(f"{r[k]['bacc10']:6.3f}" for k in ("B", "B_shift", "B_shift_even", "B_zero", "A", "A_shift"))
              + " | " + " ".join(f"{f(r['diffs'][k]):>22s}" for k in ("timelocked", "overlap", "overlap - timelocked")))
