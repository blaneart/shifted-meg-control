"""51-state sentence HMM over holdout rows: 50 vocab classes + one OOV state.

Emissions: MEG log-probs (vocab states only; OOV gets constant kappa) with train-prior
removal, plus duration likelihoods for all 51 states. Transitions: class bigram over
natural training sentences (index 51 = sentence boundary). Exact forward-backward.
"""
import numpy as np

from fusion import GRID, IDX, _density, _lse, batch_groups, training_events  # noqa: F401

OOV, BND = 50, 51


def fit_tables51(events, min_len=1, max_len=99):
    gaps, lasts = [[] for _ in range(51)], [[] for _ in range(51)]
    trans = np.full((52, 52), 0.1)
    freq = np.zeros(50)
    for w in events:
        for _, g in w.groupby("sentenceidx", sort=False):
            if not min_len <= len(g) <= max_len:
                continue
            g = g.sort_values("wordidx")
            c = np.array([IDX.get(t, OOV) for t in g.tok.values])
            t, dur = g.timemeg.values, g.duration.values
            for k in range(len(c)):
                if c[k] < OOV:
                    freq[c[k]] += 1
                if k + 1 < len(c):
                    gaps[c[k]].append(np.log(max(t[k + 1] - t[k], 0.02)))
                else:
                    lasts[c[k]].append(np.log(max(dur[k], 0.02)))
            for a, b in zip(np.r_[BND, c], np.r_[c, BND]):
                trans[a, b] += 1
    return dict(gap=np.stack([_density(x) for x in gaps]), last=np.stack([_density(x) for x in lasts]),
                trans=np.log(trans / trans.sum(1, keepdims=True)), logprior=np.log(freq / freq.sum()))


def duration_loglik51(tables, dur, is_last):
    out = np.zeros((len(dur), 51))
    ok = np.isfinite(dur)
    b = np.clip(np.digitize(np.log(np.maximum(dur[ok], 0.02)), GRID) - 1, 0, len(GRID) - 2)
    out[ok] = np.where(is_last[ok, None], tables["last"][:, b].T, tables["gap"][:, b].T)
    return out


def forward_backward51(E, T):
    """E (B,n,51) log emissions, T (52,52) log transitions (51 = boundary) -> log marginals."""
    B, n, S = E.shape
    a, b = np.zeros_like(E), np.zeros_like(E)
    a[:, 0] = T[BND, :S] + E[:, 0]
    for i in range(1, n):
        a[:, i] = _lse(a[:, i - 1][:, :, None] + T[None, :S, :S], 1) + E[:, i]
    b[:, -1] = T[:S, BND]
    for i in range(n - 2, -1, -1):
        b[:, i] = _lse(T[None, :S, :S] + (E[:, i + 1] + b[:, i + 1])[:, None, :], 2)
    m = a + b
    return m - _lse(m, 2)[..., None]


def fuse51(logp, buckets, dur, is_last, tables, tau=0.5, beta=1.0, gamma=1.0, rho=0.5, kappa=-4.0,
           tau_iso=0.25):
    """(N,50) ranking scores. Rows outside buckets (isolated words) get MEG with tau_iso."""
    D = beta * duration_loglik51(tables, dur, is_last)
    E = np.concatenate([logp - tau * tables["logprior"], np.full((len(logp), 1), kappa)], 1) + D
    out = logp - tau_iso * tables["logprior"]
    for idx in buckets.values():
        m = forward_backward51(E[idx], gamma * tables["trans"])
        out[idx] = m[..., :50] - rho * gamma * tables["logprior"]
    return out
