"""Post-hoc check (2026-11-24): corpus identity in shifted latents and within-corpus shuffle baseline. Run from reader/clean_v2."""
import sys, json, numpy as np
sys.path.insert(0, '.'); from analyze import bacc
for name in ['c2_d25','c2_d50','c2_d100']:
    d = np.load(f'latents/{name}/test.npz', allow_pickle=True)
    corp = np.array([r.split('_')[0] for r in d['rec']])
    m = d['y'] >= 0; y = d['y'][m]; c = corp[m]
    Zs = d['Zs'][m].astype(np.float32); Ls = d['Ls'][m].astype(np.float32)
    rng = np.random.default_rng(0); f = rng.integers(0, 2, len(y)); acc = []
    cs = np.unique(c)
    for k in (0, 1):
        tr, te = f != k, f == k
        C = np.stack([Zs[tr & (c == u)].mean(0) for u in cs])
        pred = cs[((Zs[te][:, None] - C) ** 2).sum(-1).argmin(1)]
        acc.append((pred == c[te]).mean())
    hit = lambda S: (np.argsort(-S, 1)[:, :10] == y[:, None]).any(1)
    within, glob = [], []
    for _ in range(200):
        P = np.arange(len(y)); Q = rng.permutation(len(y))
        for u in cs:
            ix = np.flatnonzero(c == u); P[ix] = rng.permutation(ix)
        within.append(bacc(hit(Ls[P]), y)); glob.append(bacc(hit(Ls[Q]), y))
    print(name, 'n', len(y), 'corpusID %.3f' % np.mean(acc), 'Ls %.4f' % bacc(hit(Ls), y),
          'within %.4f±%.4f' % (np.mean(within), np.std(within)), 'global %.4f±%.4f' % (np.mean(glob), np.std(glob)),
          'majority %.3f' % max((c == u).mean() for u in cs))
    # same on real Z, for reference
