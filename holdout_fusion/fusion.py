"""Duration likelihood + vocab-only bigram prior + prior correction over MEG posteriors."""
import glob
import os

import numpy as np
import pandas as pd

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "LibriBrain100")
VOCAB = "is,the,a,to,it,i,not,was,we,be,he,that,have,this,they,of,there,and,are,in,but,will,so,all,my,for,she,were,any,really,at,out,our,am,it's,had,him,an,very,has,do,can,time,think,good,always,new,people,as,on".split(",")
IDX = {w: i for i, w in enumerate(VOCAB)}
HELD_OUT = ("ses-11_task-Sherlock1", "ses-12_task-Sherlock1", "task-TIMIT", "task-MOCHATIMIT")
GRID = np.linspace(np.log(0.02), np.log(2.0), 161)


def training_events():
    """Word rows of every subject-0 recording except the validation ones."""
    out = []
    for f in sorted(glob.glob(f"{ROOT}/*/derivatives/events/sub-0_*_events.tsv")):
        if any(h in f for h in HELD_OUT):
            continue
        e = pd.read_csv(f, sep="\t")
        w = e[e.kind == "word"].reset_index(drop=True)
        w["tok"] = w.segment.astype(str).str.lower().str.replace("’", "'").str.strip(".,;:!?\"")
        w["file"] = f
        out.append(w)
    return out


def _density(x):
    h = np.histogram(x, bins=GRID)[0] + 0.5
    k = np.exp(-0.5 * (np.arange(-6, 7) / 2.0) ** 2)
    h = np.convolve(h / h.sum(), k / k.sum(), "same")
    return np.log(h / h.sum())


def fit_tables(events):
    """log p(log gap | c) for non-final words, log p(log dur | c) for final words,
    bigram over vocab-only runs (index 50 = sentence boundary), class frequencies."""
    gaps, lasts, trans, freq = [[] for _ in range(50)], [[] for _ in range(50)], np.full((51, 51), 0.1), np.zeros(50)
    for w in events:
        tok, t, dur, si, wi = w.tok.values, w.timemeg.values, w.duration.values, w.sentenceidx.values, w.wordidx.values
        prev = 50
        for j in range(len(w)):
            c = IDX.get(tok[j])
            if c is None:
                if prev != 50:
                    trans[prev, 50] += 1
                prev = 50
                continue
            freq[c] += 1
            adj = j + 1 < len(w) and si[j + 1] == si[j] and wi[j + 1] == wi[j] + 1 and t[j + 1] - t[j] < 1.0
            if adj and tok[j + 1] in IDX:
                gaps[c].append(np.log(max(t[j + 1] - t[j], 0.02)))
            else:
                lasts[c].append(np.log(max(dur[j], 0.02)))
            trans[prev, c] += 1
            prev = c if adj else 50
            if not adj:
                trans[c, 50] += 1
                prev = 50
    G = np.stack([_density(g) for g in gaps])
    L = np.stack([_density(x) for x in lasts])
    T = np.log(trans / trans.sum(1, keepdims=True))
    return dict(gap=G, last=L, trans=T, logprior=np.log(freq / freq.sum()))


def duration_loglik(tables, dur, is_last, shift=0.0):
    """(N,50) log p(duration | class); NaN durations -> zeros."""
    out = np.zeros((len(dur), 50))
    ok = np.isfinite(dur)
    b = np.clip(np.digitize(np.log(np.maximum(dur[ok], 0.02)) - shift, GRID) - 1, 0, len(GRID) - 2)
    out[ok] = np.where(is_last[ok, None], tables["last"][:, b].T, tables["gap"][:, b].T)
    return out


def _lse(x, axis):
    m = x.max(axis, keepdims=True)
    return (m + np.log(np.exp(x - m).sum(axis, keepdims=True))).squeeze(axis)


def forward_backward(E, T):
    """E (B,n,50) log emissions for B equal-length sentences, T (51,51) log transitions
    with index 50 = sentence boundary -> (B,n,50) log marginals."""
    B, n, _ = E.shape
    a, b = np.zeros_like(E), np.zeros_like(E)
    a[:, 0] = T[50, :50] + E[:, 0]
    for i in range(1, n):
        a[:, i] = _lse(a[:, i - 1][:, :, None] + T[None, :50, :50], 1) + E[:, i]
    b[:, -1] = T[:50, 50]
    for i in range(n - 2, -1, -1):
        b[:, i] = _lse(T[None, :50, :50] + (E[:, i + 1] + b[:, i + 1])[:, None, :], 2)
    m = a + b
    return m - _lse(m, 2)[..., None]


def batch_groups(groups):
    """Bucket sentence row-index lists (len > 1) by length -> {n: (B,n) index array}."""
    by = {}
    for g in groups:
        if len(g) > 1:
            by.setdefault(len(g), []).append(g)
    return {n: np.array(v) for n, v in by.items()}


def fuse(logp_meg, buckets, dur, is_last, tables, tau=1.0, beta=1.0, gamma=1.0, rho=1.0, shift=0.0):
    """Scores (N,50) for ranking. buckets from batch_groups (isolated rows are left out
    and get no duration/sequence term because their dur is NaN)."""
    E = logp_meg - tau * tables["logprior"] + beta * duration_loglik(tables, dur, is_last, shift)
    out = E.copy()
    if gamma > 0:
        T = gamma * tables["trans"]
        for idx in buckets.values():
            out[idx] = forward_backward(E[idx], T)
    # divide out the sequence prior's own unigram preference (balanced metric)
    return out - rho * gamma * tables["logprior"]


def bacc10(scores, labels):
    top = np.argsort(-scores, 1)[:, :10]
    hit = (top == labels[:, None]).any(1)
    return pd.Series(hit).groupby(labels).mean().mean()


def class_mean_logdur(tables):
    """(2,50) mean log duration per class under the gap / last-word tables."""
    c = 0.5 * (GRID[1:] + GRID[:-1])
    return np.stack([(np.exp(tables[k]) * c).sum(1) for k in ("gap", "last")])


def estimate_shift(logp_meg, buckets, dur, is_last, tables, iters=5, **kw):
    """Label-free global speaking-rate shift (log units) by EM: the residual of observed
    log durations against the expected class mean under the current fused posterior."""
    mu = class_mean_logdur(tables)
    ok = np.isfinite(dur)
    shift = 0.0
    for _ in range(iters):
        S = fuse(logp_meg, buckets, dur, is_last, tables, shift=shift, rho=0.0, **kw)
        q = np.exp(S - S.max(1, keepdims=True)); q /= q.sum(1, keepdims=True)
        expected = np.where(is_last, q @ mu[1], q @ mu[0])
        shift = float(np.mean(np.log(np.maximum(dur[ok], 0.02)) - expected[ok]))
    return shift
