"""Tests of reader/clean_v2/PROTOCOL.md on dumped per-word latents (modal_dump.py -> <dir>/{train,dev,test}.npz).

    python reader/clean_v2/analyze.py <latent dir> head|ctx|t1|t2 [--eval dev|test] [--steps N]

head  per-word 50-way head: real vs shifted MEG (Q1 scores, Q2 reference).
ctx   Q2: sequence Transformer on frozen word vectors, trained from scratch on sentences assembled from other
      occurrences of each word (no overlap), with / without word-position inputs; plus one trained on real
      (overlapping) sentences as the leaky reference.
t1    Q3-T1: predict the neighbouring word (offsets -1, +1, +2) from the target word's vector.
t2    Q3-T2: predict a text embedding of the sentence from the mean of its word vectors; retrieval among sentences
      with the same number of words.
Every number: top-10 balanced accuracy (or retrieval rank) with a 95% interval from a bootstrap over sentences, and
the same model on MEG shifted by 30 s. Results are appended to <latent dir>/results.json.
"""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

DEV = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
REPS = 1000


def load(d, split):
    z = np.load(Path(d) / f"{split}.npz", allow_pickle=True)
    o = {k: z[k] for k in z.files}
    key = np.char.add(o["rec"].astype(str), np.char.add("|", o["sent"].astype(int).astype(str)))
    _, first, inv = np.unique(key, return_index=True, return_inverse=True)
    o["sid"] = np.argsort(np.argsort(first))[inv]                  # sentence id in order of appearance
    o["insent"] = o["sent"] >= 0
    seqs = []                                                       # consecutive words of one sentence, <= 9 per chunk
    starts = np.flatnonzero(np.r_[True, o["sid"][1:] != o["sid"][:-1]])
    for a, b in zip(starts, np.r_[starts[1:], len(key)]):
        if o["insent"][a]:
            n = b - a
            seqs += [(np.arange(s, min(s + 9, b)), n) for s in range(a, b, 9)]
    o["chunks"] = [c for c, _ in seqs]
    o["whole"] = np.zeros(len(key), bool)                           # rows of whole 4-9-word sentences (holdout shape)
    for c, n in seqs:
        if 4 <= n <= 9:
            o["whole"][c] = True
    return o


def boot_weights(sid_rows, rng):
    s, inv = np.unique(sid_rows, return_inverse=True)
    return rng.multinomial(len(s), np.full(len(s), 1 / len(s)), size=REPS)[:, inv].astype(np.float32)


def bacc(hit, y, W=None, k_classes=50):
    C = np.eye(k_classes)[y]
    if W is None:
        num, den = (hit[:, None] * C).sum(0), C.sum(0)
        return float(np.mean(num[den > 0] / den[den > 0]))
    num, den = (W * hit) @ C, W @ C
    return np.nanmean(np.where(den > 0, num / np.maximum(den, 1e-9), np.nan), 1)


def report(name, S_real, S_shift, y, sid, rows, out, extra=None):
    """Score real and shifted outputs on `rows`; paired bootstrap of the difference."""
    rng = np.random.default_rng(0)
    yy, W = y[rows], boot_weights(sid[rows], rng)
    hit = lambda S: (np.argsort(-S[rows], 1)[:, :10] == yy[:, None]).any(1)
    hr, hs = hit(S_real), hit(S_shift)
    br, bs = bacc(hr, yy, W), bacc(hs, yy, W)
    ci = lambda b: [round(float(v), 3) for v in np.percentile(b, [2.5, 97.5])]
    r = {"real": round(bacc(hr, yy), 4), "real_ci": ci(br), "shift": round(bacc(hs, yy), 4), "shift_ci": ci(bs),
         "diff": round(bacc(hr, yy) - bacc(hs, yy), 4), "diff_ci": ci(br - bs), "n": int(len(rows)),
         "sentences": int(len(np.unique(sid[rows])))}
    if extra:
        r.update(extra)
    out[name] = r
    print(f"{name:46s} real {r['real']:.3f} {r['real_ci']}  shifted {r['shift']:.3f}  diff {r['diff']:+.3f} {r['diff_ci']}  n={r['n']}", flush=True)
    return br, bs


def donor_tables(tr):
    """For every training row: another occurrence of the same word type (single-occurrence types -> a random OOV row)."""
    code = np.unique(tr["word"].astype(str), return_inverse=True)[1]
    order = np.argsort(code, kind="stable")
    n_occ = np.bincount(code)
    start = np.r_[0, np.cumsum(n_occ)[:-1]]
    rank = np.empty(len(code), np.int64)
    rank[order] = np.arange(len(code)) - start[code[order]]
    oov = np.flatnonzero(tr["y"] < 0)
    rng = np.random.default_rng(2000)

    def donors(rows):
        c = code[rows]
        m = n_occ[c]
        d = order[start[c] + (rank[rows] + 1 + rng.integers(0, np.maximum(m - 1, 1))) % m]
        d[m == 1] = rng.choice(oov, int((m == 1).sum()))
        same = d == rows
        d[same] = oov[(np.searchsorted(oov, d[same]) + 1) % len(oov)]
        assert (d != rows).all() and (code[d][m > 1] == c[m > 1]).all()
        return d
    return donors, code


# ---------------------------------------------------------------------------------------------- Q2: sequence model
class Ctx(nn.Module):
    def __init__(self, pos_feats, d=384, layers=4, heads=6, drop=0.1):
        super().__init__()
        self.pos_feats = pos_feats
        self.inp = nn.Sequential(nn.LayerNorm(768), nn.Linear(768, d))
        self.order = nn.Embedding(40, d)                    # index along the chunk: word order
        self.feat = nn.Linear(4, d) if pos_feats else None  # position from both ends, first/last flags
        layer = nn.TransformerEncoderLayer(d, heads, 4 * d, drop, activation="gelu", batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, layers)
        self.out = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 50))

    def forward(self, z, mask, feats, offset):
        idx = torch.arange(z.shape[1], device=z.device)[None] + offset[:, None]
        h = self.inp(z) + self.order(idx)
        if self.feat is not None:
            h = h + self.feat(feats)
        return self.out(self.enc(h, src_key_padding_mask=~mask))


def batch(d, chunks, sel, Zkey="Z", donors=None, train=False, pos_feats=True):
    L = max(len(chunks[i]) for i in sel)
    Z = np.zeros((len(sel), L, 768), np.float32)
    Y = np.full((len(sel), L), -1, np.int64)
    M = np.zeros((len(sel), L), bool)
    Fe = np.zeros((len(sel), L, 4), np.float32)
    for j, i in enumerate(sel):
        c = chunks[i]
        Z[j, :len(c)] = d[Zkey][donors(c) if donors is not None else c]
        Y[j, :len(c)], M[j, :len(c)] = d["y"][c], True
        k = np.arange(len(c))
        Fe[j, :len(c)] = np.stack([k / 8, (len(c) - 1 - k) / 8, k == 0, k == len(c) - 1], 1)
    # without position inputs the order index starts at a random offset, so only relative order is visible
    off = np.zeros(len(sel), np.int64) if pos_feats else (np.random.randint(0, 25, len(sel)) if train else np.full(len(sel), 12))
    return [torch.from_numpy(a).to(DEV) for a in (Z, Y, M, Fe, off)]


@torch.inference_mode()
def predict(model, d, Zkey):
    model.eval()
    out = np.zeros((len(d["y"]), 50), np.float32)
    ch = d["chunks"]
    for s in range(0, len(ch), 512):
        sel = range(s, min(s + 512, len(ch)))
        Z, _, M, Fe, off = batch(d, ch, sel, Zkey, pos_feats=model.pos_feats)
        lg = model(Z, M, Fe, off).float().cpu().numpy()
        for j, i in enumerate(sel):
            out[ch[i]] = lg[j, :len(ch[i])]
    return out


def train_ctx(tr, ev, name, resample, pos_feats, steps, seed=0, bs=256, lr=3e-4):
    torch.manual_seed(seed)
    np.random.seed(seed)
    donors, _ = donor_tables(tr)
    cnt = np.bincount(tr["y"][tr["y"] >= 0], minlength=50).astype(float)
    w = torch.tensor(cnt ** -0.5 / (cnt ** -0.5).mean(), dtype=torch.float32, device=DEV)
    model = Ctx(pos_feats).to(DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=0.05)
    ch, t0, curve = tr["chunks"], time.time(), []
    rows_ev = np.flatnonzero((ev["y"] >= 0) & ev["insent"])
    for step in range(1, steps + 1):
        model.train()
        sel = np.random.randint(0, len(ch), bs)
        Z, Y, M, Fe, off = batch(tr, ch, sel, donors=donors if resample else None, train=True, pos_feats=pos_feats)
        lg = model(Z, M, Fe, off)
        loss = F.cross_entropy(lg[Y >= 0], Y[Y >= 0], weight=w)
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % 1000 == 0 or step == steps:
            hit = lambda S: (np.argsort(-S[rows_ev], 1)[:, :10] == ev["y"][rows_ev, None]).any(1)
            a, b = bacc(hit(predict(model, ev, "Z")), ev["y"][rows_ev]), bacc(hit(predict(model, ev, "Zs")), ev["y"][rows_ev])
            curve.append([step, round(a, 4), round(b, 4)])
            print(f"  [{name}] step {step} loss {loss.item():.3f}  eval real {a:.3f} shifted {b:.3f}  {time.time() - t0:.0f}s", flush=True)
    return model, curve


def gap_probe(S, d, rows_mask):
    """Correlation between the true log gap to the next onset and its ridge prediction from 50 outputs (5 folds by sentence)."""
    nxt_same = np.r_[d["sid"][1:] == d["sid"][:-1], False] & d["insent"]
    rows = np.flatnonzero(nxt_same & rows_mask)
    gap = np.log(np.maximum(d["t"][rows + 1] - d["t"][rows], 0.02))
    X = S[rows] - np.logaddexp.reduce(S[rows], 1, keepdims=True)
    X = np.concatenate([X - X.mean(0), np.ones((len(X), 1))], 1)
    fold = (d["sid"][rows] * 7919) % 5
    pred = np.zeros(len(rows))
    for f in range(5):
        tr, te = fold != f, fold == f
        pred[te] = X[te] @ np.linalg.solve(X[tr].T @ X[tr] + 10 * np.eye(X.shape[1]), X[tr].T @ gap[tr])
    return round(float(np.corrcoef(pred, gap)[0, 1]), 3)


def run_head(a, out):
    ev = load(a.dir, a.eval)
    for nm, m in [("all vocabulary words", ev["y"] >= 0), ("words in sentences", (ev["y"] >= 0) & ev["insent"]),
                  ("whole 4-9-word sentences", (ev["y"] >= 0) & ev["whole"])]:
        report(f"head | {nm}", ev["L"].astype(np.float32), ev["Ls"].astype(np.float32), ev["y"], ev["sid"], np.flatnonzero(m), out)
    for corpus in sorted({r.split("_")[0] for r in ev["rec"]}):
        m = (ev["y"] >= 0) & np.char.startswith(ev["rec"].astype(str), corpus)
        report(f"head | {corpus}", ev["L"].astype(np.float32), ev["Ls"].astype(np.float32), ev["y"], ev["sid"], np.flatnonzero(m), out)


def run_ctx(a, out):
    tr, ev = load(a.dir, "train"), load(a.dir, a.eval)
    rows = np.flatnonzero((ev["y"] >= 0) & ev["insent"])
    whole = np.flatnonzero((ev["y"] >= 0) & ev["whole"])
    L, Ls = ev["L"].astype(np.float32), ev["Ls"].astype(np.float32)
    ref = report("ctx | per-word head (reference)", L, Ls, ev["y"], ev["sid"], rows, out,
                 {"gap_r_real": gap_probe(L, ev, ev["insent"]), "gap_r_shift": gap_probe(Ls, ev, ev["insent"])})
    for name, resample, pos in [("no overlap, with position", True, True), ("no overlap, no position", True, False),
                                ("ordinary (overlap), no position", False, False)]:
        model, curve = train_ctx(tr, ev, name, resample, pos, a.steps)
        S, Ss = predict(model, ev, "Z"), predict(model, ev, "Zs")
        br, bs = report(f"ctx | {name}", S, Ss, ev["y"], ev["sid"], rows, out,
                        {"curve": curve, "gap_r_real": gap_probe(S, ev, ev["insent"]), "gap_r_shift": gap_probe(Ss, ev, ev["insent"])})
        dd = (br - bs) - (ref[0] - ref[1])                    # does it add brain-dependent score over the head?
        out[f"ctx | {name}"]["gain_over_head"] = {"delta": round(out[f"ctx | {name}"]["diff"] - out["ctx | per-word head (reference)"]["diff"], 4),
                                                   "ci": [round(float(v), 3) for v in np.percentile(dd, [2.5, 97.5])]}
        print(f"    real-minus-shifted vs head: {out[f'ctx | {name}']['gain_over_head']}  gap probe r real/shift "
              f"{out[f'ctx | {name}']['gap_r_real']}/{out[f'ctx | {name}']['gap_r_shift']}", flush=True)
        report(f"ctx | {name} | whole 4-9", S, Ss, ev["y"], ev["sid"], whole, out)


# ---------------------------------------------------------------------------------------------- Q3-T1: neighbours
def run_t1(a, out):
    tr, ev = load(a.dir, "train"), load(a.dir, a.eval)
    types, tcode = np.unique(tr["word"].astype(str), return_inverse=True)
    freq = np.bincount(tcode)
    keep = np.flatnonzero(freq >= 20)                         # word types with their own identity embedding; rest = UNK
    remap = np.full(len(types), len(keep))
    remap[keep] = np.arange(len(keep))
    lut = {w: remap[i] for i, w in enumerate(types)}
    wid = lambda d: np.array([lut.get(w, len(keep)) for w in d["word"].astype(str)])
    tr["wid"], ev["wid"] = wid(tr), wid(ev)

    class Probe(nn.Module):
        def __init__(self, use_meg, use_id):
            super().__init__()
            self.use_meg, self.use_id = use_meg, use_id
            self.emb = nn.Embedding(len(keep) + 1, 128) if use_id else None
            self.net = nn.Sequential(nn.Linear(768 * use_meg + 128 * use_id, 512), nn.GELU(), nn.Dropout(0.2), nn.Linear(512, 50))

        def forward(self, z, w):
            x = [F.layer_norm(z, (768,))] if self.use_meg else []
            if self.use_id:
                x.append(self.emb(w))
            return self.net(torch.cat(x, -1))

    for off in (-1, 1, 2):
        def pairs(d):
            i = np.arange(len(d["y"]))
            j = i + off
            ok = (j >= 0) & (j < len(i))
            ok[ok] &= (d["sid"][i[ok]] == d["sid"][j[ok]]) & d["insent"][i[ok]] & (d["y"][j[ok]] >= 0)
            return i[ok], d["y"][j[ok]]
        (ti, ty), (ei, ey) = pairs(tr), pairs(ev)
        cnt = np.bincount(ty, minlength=50).astype(float)
        w = torch.tensor(cnt ** -0.5 / (cnt ** -0.5).mean(), dtype=torch.float32, device=DEV)
        res, base = {}, None
        prev = Path(a.dir) / "results.json"
        chosen = json.load(open(prev)).get("t1@dev", {}).get("chosen_steps", {}) if prev.exists() else {}
        out.setdefault("chosen_steps", {})
        hit10 = lambda S: bacc((np.argsort(-S, 1)[:, :10] == ey[:, None]).any(1), ey)
        # "MEG + identity" = the frozen identity model plus a correction from the MEG vector that starts at zero, so it
        # equals the identity model at step 0; the number of correction steps is chosen on dev and reused on test.
        for name, use_meg, use_id in [("identity of the target only", False, True), ("MEG only", True, False), ("MEG + identity", True, True)]:
            torch.manual_seed(0)
            np.random.seed(0)
            m = Probe(use_meg, use_id).to(DEV)
            resid = name == "MEG + identity"
            if resid:
                nn.init.zeros_(m.net[-1].weight); nn.init.zeros_(m.net[-1].bias)
            opt = torch.optim.AdamW(m.parameters(), 3e-4 if resid else 1e-3, weight_decay=0.05 if resid else 0.01)

            def fwd(z, wv):
                lg = m(z, wv)
                return lg + base(z, wv).detach() if resid else lg

            @torch.inference_mode()
            def f(key):
                m.eval()
                o = np.concatenate([fwd(torch.from_numpy(ev[key][ei[s:s + 4096]].astype(np.float32)).to(DEV),
                                        torch.from_numpy(ev["wid"][ei[s:s + 4096]]).to(DEV)).float().cpu().numpy()
                                    for s in range(0, len(ei), 4096)])
                m.train()
                return o
            marks = [250, 500, 1000, 2000, a.steps] if resid else [a.steps]
            stop = int(chosen.get(str(off), a.steps)) if resid and a.eval == "test" else a.steps
            trace = {}
            for step in range(1, a.steps + 1):
                b = np.random.randint(0, len(ti), 1024)
                z = torch.from_numpy(tr["Z"][ti[b]].astype(np.float32)).to(DEV)
                lg = fwd(z, torch.from_numpy(tr["wid"][ti[b]]).to(DEV))
                loss = F.cross_entropy(lg, torch.from_numpy(ty[b]).to(DEV), weight=w)
                opt.zero_grad(); loss.backward(); opt.step()
                if resid and a.eval == "dev" and step in marks:
                    trace[step] = (hit10(f("Z")), {k: v.detach().clone() for k, v in m.state_dict().items()})
                if step == stop:
                    break
            if trace:                                           # dev: keep the best number of correction steps
                best = max(trace, key=lambda k: trace[k][0])
                m.load_state_dict(trace[best][1])
                out["chosen_steps"][str(off)] = best
                print(f"    offset {off:+d} correction steps on dev: {{{', '.join(f'{k}: {v[0]:.3f}' for k, v in trace.items())}}} -> {best}", flush=True)
            res[name] = (f("Z"), f("Zs"))
            if name == "identity of the target only":
                base = m.eval()
                for prm in base.parameters():
                    prm.requires_grad_(False)
        Y = np.full(len(ev["y"]), -1)                            # score the neighbour label at the target's row
        Y[ei] = ey
        full = lambda S: (lambda A: (A.__setitem__(ei, S), A)[1])(np.zeros((len(ev["y"]), 50), np.float32))
        boots = {}
        for name, (S, Ss) in res.items():
            boots[name] = report(f"t1 | offset {off:+d} | {name}", full(S), full(Ss), Y, ev["sid"], ei, out)
        d = boots["MEG + identity"][0] - boots["identity of the target only"][0]
        g = out[f"t1 | offset {off:+d} | MEG + identity"]["real"] - out[f"t1 | offset {off:+d} | identity of the target only"]["real"]
        out[f"t1 | offset {off:+d} | MEG adds over identity"] = {"delta": round(g, 4), "ci": [round(float(v), 3) for v in np.percentile(d, [2.5, 97.5])]}
        print(f"    offset {off:+d}: MEG adds over the target's identity {g:+.3f} {out[f't1 | offset {off:+d} | MEG adds over identity']['ci']}", flush=True)


# ---------------------------------------------------------------------------------------------- Q3-T3: neighbour evidence
def run_t3(a, out):
    """How accurate would knowledge of the two neighbouring words have to be to help? A text model predicts the word
    from the identities of its previous and next word; each neighbour identity is correct with probability `acc`
    (otherwise a random word by frequency). Its output is added to the per-word MEG head. `acc` actually available
    from MEG = P(neighbour is one of the 50 words) x top-1 accuracy of the head on such words."""
    tr, ev = load(a.dir, "train"), load(a.dir, a.eval)
    types, tcode = np.unique(tr["word"].astype(str), return_inverse=True)
    freq = np.bincount(tcode)
    keep = np.flatnonzero(freq >= 20)
    remap = np.full(len(types), len(keep))
    remap[keep] = np.arange(len(keep))
    lut = {w: remap[i] for i, w in enumerate(types)}
    K = len(keep) + 3                                        # + UNK, sentence start, sentence end
    UNK, BOS, EOS = len(keep), len(keep) + 1, len(keep) + 2

    def neigh(d):
        wid = np.array([lut.get(w, UNK) for w in d["word"].astype(str)])
        prev = np.r_[BOS, wid[:-1]]
        nxt = np.r_[wid[1:], EOS]
        prev[np.r_[True, d["sid"][1:] != d["sid"][:-1]]] = BOS
        nxt[np.r_[d["sid"][1:] != d["sid"][:-1], True]] = EOS
        return wid, prev, nxt, np.flatnonzero((d["y"] >= 0) & d["insent"])
    (wt, pt, nt, rt), (we, pe, ne, re_) = neigh(tr), neigh(ev)
    pfreq = np.bincount(wt, minlength=K).astype(float)
    pfreq /= pfreq.sum()
    cnt = np.bincount(tr["y"][rt], minlength=50).astype(float)
    cw = torch.tensor(cnt ** -0.5 / (cnt ** -0.5).mean(), dtype=torch.float32, device=DEV)
    rng = np.random.default_rng(0)

    def corrupt(x, acc):
        x = x.copy()
        bad = (rng.random(len(x)) > acc) & (x < BOS)            # sentence edges stay known
        x[bad] = rng.choice(K, int(bad.sum()), p=pfreq)
        return x
    lsm = lambda L: L - np.logaddexp.reduce(L, 1, keepdims=True)
    head = lsm(ev["L"].astype(np.float32))
    ye = ev["y"]
    top1 = float((ev["L"][re_].argmax(1) == ye[re_]).mean())
    p_vocab = float((ev["y"][ev["insent"]] >= 0).mean())
    out["t3 | MEG neighbour identity"] = {"top1_on_vocab_words": round(top1, 4), "share_of_words_in_vocab": round(p_vocab, 4),
                                          "effective_acc": round(top1 * p_vocab, 4)}
    print(f"t3 | MEG names a vocabulary word correctly (top-1) {top1:.3f}; {p_vocab:.3f} of words are in the vocabulary "
          f"-> exact neighbour identity available for about {top1 * p_vocab:.3f} of neighbours", flush=True)
    sid = ev["sid"]
    dev_t3 = json.load(open(Path(a.dir) / "results.json")).get("t3@dev", {}) if a.eval == "test" else {}
    for acc in (0.0, 0.05, 0.1, 0.2, 0.4, 0.6, 0.8, 1.0):
        torch.manual_seed(0)
        emb_p, emb_n = nn.Embedding(K, 128).to(DEV), nn.Embedding(K, 128).to(DEV)
        net = nn.Sequential(nn.Linear(256, 512), nn.GELU(), nn.Dropout(0.2), nn.Linear(512, 50)).to(DEV)
        opt = torch.optim.AdamW([*emb_p.parameters(), *emb_n.parameters(), *net.parameters()], 1e-3, weight_decay=0.01)
        for step in range(3000):
            b = rt[rng.integers(0, len(rt), 1024)]
            lg = net(torch.cat([emb_p(torch.from_numpy(corrupt(pt[b], acc)).to(DEV)), emb_n(torch.from_numpy(corrupt(nt[b], acc)).to(DEV))], -1))
            loss = F.cross_entropy(lg, torch.from_numpy(tr["y"][b]).to(DEV), weight=cw)
            opt.zero_grad(); loss.backward(); opt.step()
        net.eval()
        with torch.inference_mode():
            T = np.zeros((len(ye), 50), np.float32)
            T[re_] = net(torch.cat([emb_p(torch.from_numpy(corrupt(pe[re_], acc)).to(DEV)), emb_n(torch.from_numpy(corrupt(ne[re_], acc)).to(DEV))], -1)).float().cpu().numpy()
        hit = lambda S: bacc((np.argsort(-S[re_], 1)[:, :10] == ye[re_, None]).any(1), ye[re_])
        key = f"t3 | neighbour identity correct {acc:.2f}"
        o = out[key] = {"text_only": round(hit(T), 4), "meg_plus_text": round(hit(head + lsm(T)), 4), "meg_head": round(hit(head), 4)}
        # Added 2026-11-12, after the first reading: the plain sum (weight 1) scores below the head when the neighbours
        # are unknown, so the text model gets a mixing weight, chosen on dev per accuracy level and reused on test.
        byw = {w: round(hit(head + w * lsm(T)), 4) for w in (0.0, 0.1, 0.25, 0.5, 0.75, 1.0)}
        o["by_weight"] = {str(w): v for w, v in byw.items()}
        o["weight"] = max(byw, key=byw.get) if a.eval == "dev" else dev_t3[key]["weight"]
        o["meg_plus_text_tuned"] = byw[o["weight"]]
        print(f"t3 | neighbours known with accuracy {acc:.2f}: text model alone {o['text_only']:.3f}  + MEG head {o['meg_plus_text']:.3f}  "
              f"(MEG head alone {o['meg_head']:.3f})  tuned weight {o['weight']:g}: {o['meg_plus_text_tuned']:.3f}", flush=True)


# ---------------------------------------------------------------------------------------------- Q3-T2: sentence meaning
def run_t2(a, out):
    tr, ev = load(a.dir, "train"), load(a.dir, a.eval)
    # distributional word vectors from the training transcripts: PPMI of co-occurrence within +-4 words, SVD to 100-d
    types, tcode = np.unique(tr["word"].astype(str), return_inverse=True)
    freq = np.bincount(tcode)
    vocab = np.flatnonzero(freq >= 5)
    col = np.full(len(types), -1)
    col[vocab] = np.arange(len(vocab))
    ctxv = vocab[np.argsort(-freq[vocab])[:2000]]             # context features: the 2000 most frequent types
    ccol = np.full(len(types), -1)
    ccol[ctxv] = np.arange(len(ctxv))
    C = np.zeros((len(vocab), len(ctxv)), np.float32)
    for k in range(1, 5):
        same = tr["sid"][k:] == tr["sid"][:-k]
        for x, y_ in ((tcode[:-k][same], tcode[k:][same]), (tcode[k:][same], tcode[:-k][same])):
            ok = (col[x] >= 0) & (ccol[y_] >= 0)
            np.add.at(C, (col[x[ok]], ccol[y_[ok]]), 1)
    pmi = np.log(np.maximum(C * C.sum() / (C.sum(1, keepdims=True) * C.sum(0, keepdims=True) + 1e-9), 1e-9))
    U, s, _ = np.linalg.svd(np.maximum(pmi, 0), full_matrices=False)
    WV = U[:, :100] * np.sqrt(s[:100])
    idf = np.log(len(tcode) / freq[vocab])
    lut = {w: col[i] for i, w in enumerate(types) if col[i] >= 0}

    def sentences(d, content_only):
        S = []
        starts = np.flatnonzero(np.r_[True, d["sid"][1:] != d["sid"][:-1]])
        for s0, s1 in zip(starts, np.r_[starts[1:], len(d["sid"])]):
            if d["insent"][s0] and 4 <= s1 - s0 <= 20:
                use = d["y"][s0:s1] < 0 if content_only else np.ones(s1 - s0, bool)   # content = outside the 50 words
                ids = np.array([lut.get(w, -1) for w in d["word"][s0:s1].astype(str)])
                ids = ids[use & (ids >= 0)]
                if len(ids) >= 3:
                    e = (WV[ids] * idf[ids, None]).sum(0)
                    S.append((s0, s1, e / (np.linalg.norm(e) + 1e-9), " ".join(d["word"][s0:s1].astype(str))))
        return S
    pool = lambda d, key, S: np.stack([d[key][s0:s1].astype(np.float32).mean(0) for s0, s1, *_ in S])
    soft = lambda d, key, S: np.stack([torch.softmax(torch.from_numpy(d[key][s0:s1].astype(np.float32)), -1).numpy().mean(0) for s0, s1, *_ in S])
    prev = Path(a.dir) / "results.json"
    chosen = json.load(open(prev)).get("t2@dev", {}).get("chosen_lambda", {}) if prev.exists() else {}
    out["chosen_lambda"] = {}
    for target, content_only in [("all words", False), ("content words only", True)]:
        St, Se = sentences(tr, content_only), sentences(ev, content_only)
        seen = {t for *_, t in St}
        Se = [s for s in Se if s[3] not in seen]               # sentences whose text never occurs in training
        Et, Ee = np.stack([s[2] for s in St]), np.stack([s[2] for s in Se])
        n_words = np.array([s1 - s0 for s0, s1, *_ in Se])
        corpus = np.array([str(ev["rec"][s0]).split("_")[0] for s0, *_ in Se])   # candidates: same corpus, same length

        def ridge(Xt, Xe, lam):
            mu, sd = Xt.mean(0), Xt.std(0) + 1e-6
            Xt, Xe = (Xt - mu) / sd, (Xe - mu) / sd
            return Xe @ np.linalg.solve(Xt.T @ Xt + lam * np.eye(Xt.shape[1]), Xt.T @ Et)

        def rank_score(Pm):
            """Percentile rank of the true sentence among evaluation sentences of the same corpus and word count (0.5 = chance)."""
            Pm = Pm / (np.linalg.norm(Pm, axis=1, keepdims=True) + 1e-9)
            sim = Pm @ Ee.T
            r = np.full(len(Pm), np.nan)
            for i in range(len(Pm)):
                cand = np.flatnonzero((n_words == n_words[i]) & (corpus == corpus[i]))
                if len(cand) >= 5:
                    r[i] = (sim[i, cand] < sim[i, i]).sum() / (len(cand) - 1)
            return r
        res = {}
        for name, Xt, Xe, Xs, lams in [("word vectors", pool(tr, "Z", St), pool(ev, "Z", Se), pool(ev, "Zs", Se), [1000.0, 3000.0, 10000.0, 30000.0, 100000.0, 300000.0]),
                                       ("50-way word outputs", soft(tr, "L", St), soft(ev, "L", Se), soft(ev, "Ls", Se), [1.0, 10.0, 100.0, 1000.0])]:
            key = f"{target} | {name}"
            if a.eval == "dev":                                 # the ridge strength is chosen on dev and reused on test
                sc = {lam: float(np.nanmean(rank_score(ridge(Xt, Xe, lam)))) for lam in lams}
                lam = max(sc, key=sc.get)
                print(f"    {key}: dev rank by lambda {{{', '.join(f'{k:g}: {v:.3f}' for k, v in sc.items())}}} -> {lam:g}", flush=True)
            else:
                lam = float(chosen.get(key, lams[len(lams) // 2]))
            out["chosen_lambda"][key] = lam
            res[name] = (rank_score(ridge(Xt, Xe, lam)), rank_score(ridge(Xt, Xs, lam)))
        ok = ~np.isnan(res["word vectors"][0])
        idx = np.random.default_rng(0).integers(0, ok.sum(), (REPS, ok.sum()))
        ci = lambda v: [round(float(x), 3) for x in np.percentile(v[ok][idx].mean(1), [2.5, 97.5])]
        for name, (r, rs) in res.items():
            o = out[f"t2 | {target} | {name}"] = {
                "real": round(float(r[ok].mean()), 4), "real_ci": ci(r), "shift": round(float(rs[ok].mean()), 4), "shift_ci": ci(rs),
                "diff": round(float((r - rs)[ok].mean()), 4), "diff_ci": ci(r - rs), "sentences": int(ok.sum())}
            print(f"t2 | {target:18s} | {name:20s} rank real {o['real']:.3f} {o['real_ci']}  shifted {o['shift']:.3f}  "
                  f"diff {o['diff']:+.3f} {o['diff_ci']}  ({o['sentences']} sentences; 0.5 = chance)", flush=True)
        dv = res["word vectors"][0] - res["50-way word outputs"][0]
        out[f"t2 | {target} | vectors minus word outputs"] = {"delta": round(float(dv[ok].mean()), 4), "ci": ci(dv)}
        print(f"    {target}: vectors minus word outputs {out[f't2 | {target} | vectors minus word outputs']}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("test", choices=["head", "ctx", "t1", "t2", "t3"])
    ap.add_argument("--eval", default="dev", choices=["dev", "test"])
    ap.add_argument("--steps", type=int, default=6000)
    a = ap.parse_args()
    out = {}
    {"head": run_head, "ctx": run_ctx, "t1": run_t1, "t2": run_t2, "t3": run_t3}[a.test](a, out)
    p = Path(a.dir) / "results.json"
    allr = json.load(open(p)) if p.exists() else {}
    allr[f"{a.test}@{a.eval}"] = out
    json.dump(allr, open(p, "w"), indent=1)
