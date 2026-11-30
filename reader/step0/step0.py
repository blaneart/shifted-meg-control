"""Step 0 of the MEG word-reader programme (docs/writeup/figures/reader_evaluation.svg): how much of the current
system's validator score comes from the brain. Runs as a Kaggle CPU kernel (or locally: STEP0_IN, STEP0_WORK).

System = final A's 1 s member: encoder w1 (mps_broad_fv_w1_s0/phase2/best.pt, window [onset, onset + 0.992 s]),
its brain-only refit context stage (refit/ctx_v1nt_refit.pt: no timing inputs, but it sees word position and
sentence length) and final A's 51-state text-bigram HMM (tables51 'short', tau .55 gamma .5 rho .5 kappa -3).
Validator = whole 4-9-word sentences in holdout geometry from recordings neither stage trained on: TIMIT 12-14,
MOCHATIMIT 2 (3 stays sealed), Sherlock1 ses 11/12. Texts heard in any other recording are dropped and repeated
texts keep their first copy. Every word is a row; vocabulary words are scored. BAcc@10, 95% CI = sentence bootstrap.

Readouts: A = ctx stage on the target window alone | B = ctx stage over the sentence | C = B + prior + HMM.
(encoder.cls is never trained in this recipe, so the encoder head is not a readout.)
Controls: MEG +30 s (real or even spacing), all-zero MEG, every window from another sentence.
No-MEG baselines: text = HMM over flat emissions; timing = text + onset-gap duration likelihoods.
Tests (target row read out, rest of the sentence intact): same-word swap, different-word swap, neighbours -> the
same words elsewhere, neighbours -> random words.
"""
import glob
import json
import os
import pickle
import shutil
import subprocess
import sys
import time

import numpy as np
import pandas as pd

T0 = time.time()
IN = os.environ.get("STEP0_IN", "/kaggle/input")
WORK = os.environ.get("STEP0_WORK", "/kaggle/working")
LIMIT = int(os.environ.get("STEP0_LIMIT", "0"))          # smoke test: sentences per recording (0 = all)
TAG = os.environ.get("STEP0_TAG", "w1")                  # member name; defaults = final A's 1 s member
ENC, CTXF = os.environ.get("STEP0_ENC", "w1_best.pt"), os.environ.get("STEP0_CTX", "w1_ctx_v1nt_refit.pt")
WIN = os.environ.get("STEP0_WIN", "0,124")               # "pre,post" samples at 125 Hz; "62,312" = 3 s members
EXTRA_SHIFTS = [float(s) for s in os.environ.get("STEP0_SHIFTS", "").split(",") if s]   # more shifts (s) besides +30
FILL = os.environ.get("STEP0_FILL") == "1"               # continuous MEG outside the sentence epoch instead of zeros
find = lambda name: sorted(glob.glob(f"{IN}/**/{name}", recursive=True))
SRC =os.path.dirname(os.path.dirname(find("vocabseq/core.py")[0]))
ROOT = f"{WORK}/pnpl"
if os.path.abspath(SRC) != os.path.abspath(ROOT):
    shutil.copytree(SRC, ROOT, dirs_exist_ok=True)
os.makedirs(f"{ROOT}/data/vocabseq", exist_ok=True)
shutil.copy(find("events.parquet")[0], f"{ROOT}/data/vocabseq/events.parquet")
os.environ.update(VOCABSEQ_TIMING="0", VOCABSEQ_WIN=WIN, VOCABSEQ_EXP035_CKPT=find(ENC)[0],
                  VOCABSEQ_CTX_FOLD=f"{ROOT}/final_brainonly/assets/ctx_fold.py")
CTX = find(CTXF)[0]
if subprocess.run([sys.executable, "-c", "import mne"]).returncode:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "mne==1.12.1"], check=True)
sys.path[:0] = [ROOT, f"{ROOT}/holdout_fusion"]
from vocabseq import core, ctx_train  # noqa: E402
import fusion as F  # noqa: E402
import fusion51 as G  # noqa: E402

TAU, GAMMA, RHO, KAPPA = 0.55, 0.5, 0.5, -3.0            # final A's HMM (final_brainonly/predict.py)
SHIFT_S = 30.0
VIEWS = {"TIMIT": {("TIMIT", 12), ("TIMIT", 13), ("TIMIT", 14)}, "MOCHA": {("MOCHATIMIT", 2)},
         "Sherlock": {("Sherlock1", 11), ("Sherlock1", 12)}}
SHARD = {os.path.basename(p)[4:-4]: p for p in find("meg_*.npy")}
lsm = lambda L: L - np.logaddexp.reduce(L, 1, keepdims=True)
rng = np.random.default_rng(0)
log = lambda *a: print(f"[{time.time() - T0:6.0f}s]", *a, flush=True)

# ------------------------------------------------------------------ validator rows (holdout geometry)
ev = core.load_events()
ev = ev[ev.sent >= 0].reset_index(drop=True)
ev["view"] = [next((v for v, s in VIEWS.items() if k in s), "") for k in zip(ev.task, ev.session)]
ev["text"] = ev.groupby(["rec", "sent"]).word.transform(" ".join)
seen = set(ev.text[(ev.view == "") & ~((ev.task == "MOCHATIMIT") & (ev.session == 3))])
keep, kept, per_rec = [], set(), {}
for (rec, _), g in ev[ev.view != ""].groupby(["rec", "sent"], sort=False):
    txt = g.text.iat[0]
    if 4 <= len(g) <= 9 and txt not in seen and txt not in kept and (not LIMIT or per_rec.get(rec, 0) < LIMIT):
        kept.add(txt)
        per_rec[rec] = per_rec.get(rec, 0) + 1
        keep.append(g.sort_values("t"))
V = pd.concat(keep, ignore_index=True)
V["sid"] = V.groupby(["rec", "sent"], sort=False).ngroup()
V["k"] = V.groupby("sid").cumcount()
V["n"] = V.groupby("sid").word.transform("size")
y, sid, k, n = V.label.to_numpy(), V.sid.to_numpy(), V.k.to_numpy(), V.n.to_numpy()
groups = [np.flatnonzero(sid == s) for s in range(sid.max() + 1)]
nxt = V.groupby("sid").t.shift(-1).to_numpy()
dur = np.where(np.isnan(nxt), V.dur.to_numpy(), nxt - V.t.to_numpy())    # gap to next onset; last word: duration
last = k == n - 1
log(f"validator: {len(groups)} sentences, {len(V)} rows, {(y >= 0).sum()} scored |",
    V.groupby("view").agg(sent=("sid", "nunique"), rows=("label", "size"),
                          scored=("label", lambda s: int((s >= 0).sum()))).to_dict("index"))


def windows(t, end, x, shift=0.0):
    """core.epoch_windows straight from the 125 Hz shard: [onset - PRE, onset + POST) per word, zero outside the
    epoch [first onset, end), then DEC block mean. None if the (shifted) epoch leaves the recording."""
    a, e = int(round((t[0] + shift) * core.SF125)), int(round((end + shift) * core.SF125))
    if a - core.PRE < 0 or e > x.shape[1]:
        return None
    if FILL:                                             # same rows as the padded run, no zero padding
        a, e = 0, x.shape[1]
    W = np.zeros((len(t), 306, core.PRE + core.POST), np.float32)
    for j, o in enumerate(t):
        c = int(round((o + shift) * core.SF125))
        lo, hi = max(c - core.PRE, a), min(c + core.POST, e)
        W[j, :, lo - c + core.PRE:hi - c + core.PRE] = x[:, lo:hi]
    return W.reshape(len(t), 306, core.FRAMES, core.DEC).mean(-1)


model = core.load_exp035()
checked = False


def encode(shift=0.0, even=None):
    """Encoder latents for every row; ok = rows whose (shifted) epoch fits the recording.
    even: windows every `even` s from the sentence's first onset instead of at its real onsets."""
    global checked
    Z = np.zeros((len(V), 768), np.float32)
    encode.logits = np.zeros((len(V), 50), np.float32)
    ok = np.zeros(len(V), bool)
    for rec, g in V.groupby("rec", sort=False):
        x = np.load(SHARD[rec], mmap_mode="r")
        idx, W = [], []
        for _, s in g.groupby("sid", sort=False):
            t = s.t.to_numpy()
            if even:
                t = t[0] + even * np.arange(len(t))
            w = windows(t, t[-1] + s.dur.iat[-1] + core.EXTRA_END_S, x, shift)
            if w is not None:
                idx.append(s.index.to_numpy())
                W.append(w)
                if not checked and not FILL:   # same windows as the holdout path: 250 Hz epoch (tesla) -> core.epoch_windows
                    a, e = int(round(t[0] * core.SF125)), int(round((t[-1] + s.dur.iat[-1] + 1) * core.SF125))
                    ep = np.repeat(np.asarray(x[:, a:e], np.float32), 2, 1) / 1e12
                    ref = core.epoch_windows(ep, (np.round(t * core.SF125) - a) / core.SF125)
                    assert np.allclose(ref, w, rtol=1e-4, atol=1e-3), np.abs(ref - w).max()
                    checked = True
        idx = np.concatenate(idx)
        Z[idx], encode.logits[idx] = core.encode(model, np.concatenate(W))   # cls logits: only for STEP0_HEAD=cls
        ok[idx] = True
        log(f"encoded {rec} shift {shift:g} even {even}: {len(idx)}/{len(g)} rows")
    return Z, ok


ctxm = ctx_train.load_newctx(CTX)
TB = pickle.load(open(f"{ROOT}/holdout_fusion/tables51.pkl", "rb"))["short"]
LP = TB["logprior"]


def ctx(Zm, gs, pos, nn, alone=False):
    """The refit context stage exactly as ctx_train.holdout_logits runs it (no timing features)."""
    d = {"pos": pos, "n": nn, "gap_prev": np.full(len(pos), np.nan), "gap_next": np.full(len(pos), np.nan),
         "sent_start": np.ones(len(pos), bool), "sent_end": np.ones(len(pos), bool)}
    f = ctx_train.features(d)
    if alone:
        f[:] = ctx_train.ISO_FEAT
    return ctx_train.predict(ctxm, {"Z": Zm, "y": np.full(len(Zm), -1)}, gs, f)


def hmm(eh, gs, d=None, is_last=None):
    """final_brainonly/predict.py's sentence HMM; d/is_last add tables51 duration likelihoods (timing baseline)."""
    E = np.concatenate([eh - TAU * LP, np.full((len(eh), 1), KAPPA)], 1)
    if d is not None:
        E[:, :51] += G.duration_loglik51(TB, d, is_last)
    out = eh - TAU * LP
    for b in F.batch_groups(gs).values():
        out[b] = G.forward_backward51(E[b], GAMMA * TB["trans"])[..., :50] - RHO * GAMMA * LP
    return out


if os.environ.get("STEP0_HEAD") == "cls":
    # Clean per-word model (reader/clean_word, CTX_ONLY=noctx): the encoder's own 50-way head on each window alone.
    # Saves raw logits for real MEG and every shift; scoring (prior, text bigram, CIs) is reader/clean_word/score.py.
    out, valid = {}, np.ones(len(V), bool)
    for sh in [0.0, SHIFT_S, *EXTRA_SHIFTS]:
        _, ok = encode(sh)
        out["A" if sh == 0 else "A_shift" if sh == SHIFT_S else f"A_shift_{sh:g}"] = encode.logits.copy()
        valid &= ok
    np.savez_compressed(f"{WORK}/step0_scores_{TAG}.npz", y=y, sid=sid, view=V.view.to_numpy(), word=V.word.to_numpy(),
                        k=k, n=n, valid=valid, **out)
    log(f"cls head saved for {TAG}")
    sys.exit(0)

Z, _ = encode()
B = ctx(Z, groups, k, n)
T = np.flatnonzero(y >= 0)
view = V.view.to_numpy()
word = V.word.to_numpy()
pool = lambda keys: {kk: np.flatnonzero(m) for kk, m in ((kk, keys == kk) for kk in set(keys))}
by_label = pool(np.char.add(view.astype(str), y.astype(str)))
by_word = pool(np.char.add(view.astype(str), word.astype(str)))
by_view = pool(view.astype(str))
scored_by_view = {v: np.flatnonzero((view == v) & (y >= 0)) for v in VIEWS}


def donor(cands, s):
    """Random row from cands outside sentence s, or -1."""
    c = cands[sid[cands] != s]
    return int(rng.choice(c)) if len(c) else -1


# ------------------------------------------------------------------ readouts and controls
EVEN_S = 0.25                                            # ~ holdout median inter-onset gap (0.21 s)
Zsh, ok_s = encode(SHIFT_S)
Zev, ok_e = encode(SHIFT_S, EVEN_S)
Z0 = np.repeat(core.encode(model, np.zeros((1, 306, core.FRAMES), np.float32))[0], len(V), 0)
Zr = Z[[donor(by_view[view[i]], sid[i]) for i in range(len(V))]]
one = [np.array([i]) for i in range(len(V))]
alone = lambda Zm: ctx(Zm, one, np.zeros(len(V), int), np.ones(len(V), int), alone=True)
B_shift = ctx(Zsh, groups, k, n)
S = {"text": hmm(np.zeros((len(V), 50)), groups),
     "timing": hmm(np.zeros((len(V), 50)), groups, dur, last),
     "B_zero": ctx(Z0, groups, k, n), "B_random": ctx(Zr, groups, k, n),
     "B_shift_even": ctx(Zev, groups, k, n), "B_shift": B_shift,
     "A_shift": alone(Zsh), "A": alone(Z), "B": B,
     "C_shift": hmm(lsm(B_shift), groups), "C": hmm(lsm(B), groups)}
LABEL = {"text": "no MEG: text-bigram HMM", "timing": "no MEG: HMM + onset-gap durations",
         "B_zero": "ctx stage, all-zero MEG (position+length only)",
         "B_random": "ctx stage, every window from another sentence",
         "B_shift_even": "ctx stage, MEG +30 s, windows evenly spaced",
         "B_shift": "ctx stage, MEG +30 s, real onset spacing",
         "A_shift": "A: own window alone, MEG +30 s", "A": "A: own window alone (ctx stage, 1 word)",
         "B": "B: ctx stage, real MEG", "C_shift": "C: B + HMM, MEG +30 s", "C": "C: B + HMM (final A member)"}
valid = ok_s & ok_e                                      # every readout is scored on the same rows
for sh in EXTRA_SHIFTS:
    Zx, okx = encode(sh)
    S[f"B_shift_{sh:g}"], S[f"A_shift_{sh:g}"] = ctx(Zx, groups, k, n), alone(Zx)
    LABEL[f"B_shift_{sh:g}"], LABEL[f"A_shift_{sh:g}"] = f"ctx stage, MEG {sh:+g} s", f"A: own window alone, MEG {sh:+g} s"
    valid &= okx
log("readouts done")


# ------------------------------------------------------------------ swap tests: one copy of the sentence per target
def run_swap(rule):
    """rule(i, g) -> {row: donor row}; returns target-row scores of B and C plus the fraction of rows swapped."""
    Zs, gs, P, N, read, done, want = [], [], [], [], [], 0, 0
    base = 0
    for i in T:
        g = groups[sid[i]]
        z = Z[g].copy()
        for r, j in rule(i, g).items():
            want += 1
            if j >= 0:
                z[np.flatnonzero(g == r)[0]] = Z[j]
                done += 1
        Zs.append(z)
        gs.append(np.arange(base, base + len(g)))
        P.append(k[g])
        N.append(n[g])
        read.append(base + int(np.flatnonzero(g == i)[0]))
        base += len(g)
    Zs, P, N, read = np.concatenate(Zs), np.concatenate(P), np.concatenate(N), np.array(read)
    b = ctx(Zs, gs, P, N)
    return b[read], hmm(lsm(b), gs)[read], done / max(want, 1)


tests = {}
for name, rule in [
        ("native (sanity)", lambda i, g: {}),
        ("same-word swap", lambda i, g: {i: donor(by_label[view[i] + str(y[i])], sid[i])}),
        ("different-word swap", lambda i, g: {i: donor(scored_by_view[view[i]][y[scored_by_view[view[i]]] != y[i]],
                                                        sid[i])}),
        ("neighbours -> same words elsewhere", lambda i, g: {r: donor(by_word[view[r] + str(word[r])], sid[i])
                                                             for r in g if r != i}),
        ("neighbours -> random words", lambda i, g: {r: donor(by_view[view[r]], sid[i]) for r in g if r != i})]:
    tests[name] = run_swap(rule)
    log(f"test '{name}': swapped {tests[name][2]:.3f}")
assert np.allclose(tests["native (sanity)"][0], B[T], atol=1e-3), "duplicated-sentence path differs from B"

# ------------------------------------------------------------------ BAcc@10 with sentence-bootstrap CIs
hit = lambda Sc, yy: (np.argsort(-Sc, 1)[:, :10] == yy[:, None]).any(1)
REPS = 1000
pct = lambda b: np.percentile(b, [2.5, 97.5]).round(4).tolist()


def bacc(h, rows, W=None):
    """Point BAcc@10 (W None) or (REPS,) bootstrap values; rows = scored rows, W (REPS, len(rows)) weights."""
    C = np.eye(50)[y[rows]]
    if W is None:
        num, den = (h[:, None] * C).sum(0), C.sum(0)
        return float(np.mean(num[den > 0] / den[den > 0]))
    num, den = (W * h) @ C, W @ C
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.nanmean(np.where(den > 0, num / den, np.nan), 1)


def block(H, rows, diffs):
    """Scores + CIs for hit arrays H over rows; diffs {name: (a, b)} = paired bootstrap of a - b."""
    s, inv = np.unique(sid[rows], return_inverse=True)
    W = rng.multinomial(len(s), np.full(len(s), 1 / len(s)), size=REPS)[:, inv].astype(np.float32)
    boot = {kk: bacc(h, rows, W) for kk, h in H.items()}
    out = {kk: {"bacc10": round(bacc(h, rows), 4), "ci95": pct(boot[kk])} for kk, h in H.items()}
    out["diffs"] = {d: {"delta": round(float(np.mean(boot[a] - boot[b])), 4), "ci95": pct(boot[a] - boot[b])}
                    for d, (a, b) in diffs.items()}
    out["n_scored"], out["n_sentences"] = int(len(rows)), int(len(s))
    return out


DIFFS = {"B - A (context gain)": ("B", "A"),
         "A - A +30 s (time-locked MEG, own window)": ("A", "A_shift"),
         "B - B +30 s (time-locked MEG, with context)": ("B", "B_shift"),
         "B +30 s - B +30 s even (onset spacing via overlap)": ("B_shift", "B_shift_even"),
         "B +30 s even - B zero-MEG": ("B_shift_even", "B_zero"),
         "B random windows - B zero-MEG": ("B_random", "B_zero"),
         "B zero-MEG - text HMM": ("B_zero", "text"),
         "C - B": ("C", "B"), "C - timing HMM": ("C", "timing")}
DIFFS.update({f"B | {kk} - B": (f"B | {kk}", "B") for kk in tests})
DIFFS.update({f"C | {kk} - C": (f"C | {kk}", "C") for kk in tests})
for sh in EXTRA_SHIFTS:
    DIFFS[f"B - B {sh:+g} s"], DIFFS[f"A - A {sh:+g} s"] = ("B", f"B_shift_{sh:g}"), ("A", f"A_shift_{sh:g}")
res = {"system": f"{TAG}: {ENC} + {CTXF} (window {WIN}, no timing inputs) + tables51 HMM", "views": {}, "labels": LABEL}
for v in [*VIEWS, "all"]:
    rows = T[valid[T] & ((view[T] == v) | (v == "all"))]
    at = np.searchsorted(T, rows)                       # rows' positions inside the test arrays
    H = {kk: hit(Sc[rows], y[rows]) for kk, Sc in S.items()}
    for kk, (b, c, _) in tests.items():
        H[f"B | {kk}"], H[f"C | {kk}"] = hit(b[at], y[rows]), hit(c[at], y[rows])
    res["views"][v] = block(H, rows, DIFFS)
res["swap_coverage"] = {kk: round(v[2], 4) for kk, v in tests.items()}
res["scored_rows_dropped_by_shift"] = int((~valid[T]).sum())
res["seconds"] = round(time.time() - T0)
json.dump(res, open(f"{WORK}/step0_results_{TAG}.json", "w"), indent=1)
np.savez_compressed(f"{WORK}/step0_scores_{TAG}.npz", y=y, sid=sid, view=view, word=word, k=k, n=n, valid=valid, **S)

for v, out in res["views"].items():
    print(f"\n== {v}: {out['n_scored']} scored rows, {out['n_sentences']} sentences")
    for kk, r in out.items():
        if isinstance(r, dict) and "bacc10" in r:
            print(f"  {LABEL.get(kk, kk):52s} {r['bacc10']:.4f}  [{r['ci95'][0]:.4f}, {r['ci95'][1]:.4f}]")
    for kk, r in out["diffs"].items():
        print(f"  Δ {kk:58s} {r['delta']:+.4f}  [{r['ci95'][0]:+.4f}, {r['ci95'][1]:+.4f}]")
print("\nswap coverage", res["swap_coverage"], "| scored rows dropped by shift", res["scored_rows_dropped_by_shift"])
log("done")
