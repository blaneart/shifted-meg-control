"""New context stage over frozen EXP035 latents, trained in true holdout geometry.

Warm-started from EXP035's own 8 context blocks; adds a zero-initialised branch that
injects per-word timing and sentence-position features (log gaps to the previous/next
onset, sentence start/end flags, position from both ends). At step 0 it reproduces
EXP035 exactly, so any change is attributable to the new inputs and training data.

    python -m vocabseq.ctx_train --out data/vocabseq/ctx_v1.pt
"""
from __future__ import annotations

import argparse
import copy
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from vocabseq import core

N_FEAT = 9
ISO_FEAT = [0, 1, 0, 1, 1, 1, 0, 0, 1]   # isolated 1 s word: alone, no neighbours
ISO_W = 0.2                              # isolated share of scored holdout rows (~92 of ~450)
# VOCABSEQ_TIMING=0 -> brain-only variant: no gap/duration inputs (stimulus timing, not brain signal)
TIMING = os.environ.get("VOCABSEQ_TIMING", "1") == "1"
# VOCABSEQ_GEOM=post1 -> leak-free windows: every word sees only [onset, onset + 1 s] of MEG
GEOM = os.environ.get("VOCABSEQ_GEOM", "sent")
# VOCABSEQ_GEOM_EVAL: geometry of the validator/holdout latents (e.g. train on 'nat', test on padded 'sent')
GEOM_EVAL = os.environ.get("VOCABSEQ_GEOM_EVAL", GEOM)
# VOCABSEQ_NOCTX=1 -> control: every word decoded alone (no cross-word attention), same features
NOCTX = os.environ.get("VOCABSEQ_NOCTX", "0") == "1"
TEACHER = os.environ.get("VOCABSEQ_TEACHER", "teacher51")          # {split}_{TEACHER}.npy soft targets for --kd


def split_groups(groups):
    return [np.array([i]) for g in groups for i in g] if NOCTX else groups


def features(d) -> np.ndarray:
    first, last = d["pos"] == 0, d["pos"] == d["n"] - 1
    lg = lambda x: np.log(np.maximum(np.nan_to_num(x, nan=1.0), 0.02))
    f = np.stack([np.where(first, 0, lg(d["gap_prev"])), first, lg(d["gap_next"]), last,
                  first & d["sent_start"], last & d["sent_end"], d["pos"] / 8,
                  (d["n"] - 1 - d["pos"]) / 8, np.zeros(len(first))], 1).astype(np.float32)
    if not TIMING:
        f[:, [0, 2]] = 0
    return f


def chunks(d) -> list[np.ndarray]:
    c = d["chunk"]
    starts = np.flatnonzero(np.r_[True, c[1:] != c[:-1]])
    return np.split(np.arange(len(c)), starts[1:])


class NewCtx(nn.Module):
    def __init__(self, exp035, n_out: int = 50, aux: bool = False):
        super().__init__()
        self.blocks = copy.deepcopy(exp035.blocks)
        self.norm, self.cls = copy.deepcopy(exp035.norm), copy.deepcopy(exp035.cls)
        if n_out == 51:                      # + OOV class, so unlabelled words also supervise
            cls = nn.Linear(768, 51)
            with torch.no_grad():
                cls.weight.zero_(); cls.bias.fill_(-2.0)
                cls.weight[:50], cls.bias[:50] = self.cls.weight, self.cls.bias
            self.cls = cls
        self.aux = nn.Linear(768, 2) if aux else None     # log gap to previous / next onset
        self.phon_head = None                              # set by main() when --phon > 0
        self.time = nn.Sequential(nn.Linear(N_FEAT, 256), nn.GELU(), nn.Linear(256, 768))
        nn.init.zeros_(self.time[2].weight)
        nn.init.zeros_(self.time[2].bias)
        self.loop, self.inj = (0, 0, 1), None              # set_loop() when --loop
        self.proj = None                                   # early fusion: Linear(k*768 -> 768) over concatenated latents

    def set_loop(self, a: int, b: int, r: int):
        """Looped transformer (Universal Transformer; Geiping et al. 2025 recurrent depth): blocks[a:b] run r times,
        with a zero-initialised injection of their input before every extra pass. r=1 is exactly the plain stack."""
        self.loop = (a, b, r)
        self.register_buffer("loop_cfg", torch.tensor([a, b, r]))     # persists the loop in the checkpoint
        with torch.random.fork_rng(devices=[]):                        # leave the training RNG stream unchanged
            self.inj = nn.Linear(768, 768)
        nn.init.zeros_(self.inj.weight)
        nn.init.zeros_(self.inj.bias)

    def hidden(self, z, f, mask, r=None):
        h = (z if self.proj is None else self.proj(z)) + self.time(f)
        a, b, n = self.loop
        for blk in self.blocks[:a]:
            h = blk(h, mask)
        e = h
        for i in range(r or n):
            if i:
                h = h + self.inj(e)
            for blk in self.blocks[a:b]:
                h = blk(h, mask)
        for blk in self.blocks[b:]:
            h = blk(h, mask)
        return self.norm(h)

    def forward(self, z, f, mask):
        return self.cls(self.hidden(z, f, mask))


def load_newctx(ckpt: str) -> NewCtx:
    """Rebuild a NewCtx with the head shapes stored in its checkpoint (plain, or ft_train's 'ctx.*')."""
    sd = torch.load(ckpt, map_location="cpu")
    if any(k.startswith("ctx.") for k in sd):
        sd = {k[4:]: v for k, v in sd.items() if k.startswith("ctx.")}
    m = NewCtx(core.load_exp035(), n_out=sd["cls.weight"].shape[0], aux="aux.weight" in sd)
    if "phon_head.weight" in sd:
        m.phon_head = nn.Linear(768, sd["phon_head.weight"].shape[0])
    if "loop_cfg" in sd:
        m.set_loop(*sd["loop_cfg"].tolist())
    if "proj.weight" in sd:                         # early-fusion ctx (runs/fusion-ctx-20261012)
        m.proj = nn.Linear(sd["proj.weight"].shape[1], 768)
    m.load_state_dict(sd)
    return m.to(core.DEVICE)


def batchify(d, groups, feats, sel, with_targets=False):
    L = max(len(groups[i]) for i in sel)
    Z = np.zeros((len(sel), L, d["Z"].shape[1]), np.float32)
    Fz = np.zeros((len(sel), L, N_FEAT), np.float32)
    Y = np.full((len(sel), L), -1, np.int64)
    M = np.zeros((len(sel), L), bool)
    T = np.full((len(sel), L, 51), np.nan, np.float32)
    G = np.full((len(sel), L, 2), np.nan, np.float32)
    PH = np.zeros((len(sel), L, d["phon"].shape[1] if "phon" in d else 1), np.float32)
    NP = np.full((len(sel), L), np.nan, np.float32)
    for j, i in enumerate(sel):
        g = groups[i]
        Z[j, :len(g)], Fz[j, :len(g)], Y[j, :len(g)], M[j, :len(g)] = d["Z"][g], feats[g], d["y"][g], True
        if "teacher" in d:
            T[j, :len(g)], G[j, :len(g)] = d["teacher"][g], d["tgap"][g]
        if "phon" in d:
            PH[j, :len(g)] = d["phon"][g]
            NP[j, :len(g)] = np.where(d["has_phon"][g], d["nphon"][g], np.nan)
    out = [torch.from_numpy(a).to(core.DEVICE) for a in (Z, Fz, Y, M)]
    return out if not with_targets else out + [torch.from_numpy(a).to(core.DEVICE) for a in (T, G, PH, NP)]


@torch.inference_mode()
def predict(model, d, groups, feats, bs=1024, keep_oov=False):
    """keep_oov: also return a 51-way model's OOV logit (column 50)."""
    model.eval()
    k = model.cls.out_features if keep_oov else core.V
    out = np.zeros((len(d["y"]), k), np.float32)
    for s in range(0, len(groups), bs):
        sel = range(s, min(s + bs, len(groups)))
        Z, Fz, _, M = batchify(d, groups, feats, sel)
        lg = model(Z, Fz, M)[..., :k].float().cpu().numpy()
        for j, i in enumerate(sel):
            out[groups[i]] = lg[j, :len(groups[i])]
    return out


def load(split):
    """Sentence rows, then every vocab word again as an isolated 1 s singleton."""
    d = dict(np.load(core.WORK / f"{split}_{GEOM if split == 'train' else GEOM_EVAL}_exp035.npz"))
    v = d["y"] >= 0
    groups, feats = chunks(d), features(d)
    n = len(d["y"])
    d["Z"] = np.concatenate([d["Z"], d["Ziso"][v]]).astype(np.float32)
    d["ctx"] = np.concatenate([d["ctx"], d["ctxiso"][v]])
    d["y"] = np.concatenate([d["y"], d["y"][v]])
    d["iso"] = np.r_[np.zeros(n, bool), np.ones(v.sum(), bool)]
    feats = np.concatenate([feats, np.tile(np.float32(ISO_FEAT), (v.sum(), 1))])
    tpath = core.WORK / f"{split}_{TEACHER}.npy"
    T = np.load(tpath) if tpath.exists() else np.full((n, 51), np.nan, np.float32)
    d["teacher"] = np.concatenate([T, np.full((v.sum(), 51), np.nan, np.float32)])
    lg = lambda x: np.log(np.maximum(x, 0.02))
    G = np.stack([np.where(d["pos"] == 0, np.nan, lg(np.nan_to_num(d["gap_prev"], nan=1.0))), lg(d["gap_next"])], 1)
    d["tgap"] = np.concatenate([G, np.full((v.sum(), 2), np.nan)]).astype(np.float32)
    d["tok"] = np.r_[np.ones(n, bool), np.ones(v.sum(), bool)]
    ppath = core.WORK / f"{split}_phon.npz"
    if ppath.exists():
        ph = np.load(ppath)
        d["phon"] = np.concatenate([ph["phon"], ph["phon"][v]]).astype(np.float32)
        nph = np.log1p(ph["nphon"].astype(np.float32))
        d["nphon"] = np.r_[nph, nph[v]]
        d["has_phon"] = np.r_[ph["has"], ph["has"][v]]
    groups = split_groups(groups)
    return d, groups + [np.array([n + k]) for k in range(v.sum())], feats, len(groups)


def dedup_groups(d, groups, ntr):
    """Train each unique sentence-chunk text once (first occurrence) with the isolated copies of its words: repeated
    TIMIT/MOCHA text is memorised otherwise (runs/dedup-20261006, unseen-text TIMIT +2.2). Returns (groups, ntr)."""
    ev = core.load_events()
    ev = ev[ev.split == "train"]
    by_rec = {}
    for c in core.sentence_chunks(ev):                 # build order: recordings in first-seen order
        by_rec.setdefault(ev.rec[c[0][0]], []).append(c)
    rows = [r for cc in by_rec.values() for r, _, _ in cc]
    n0 = int((~d["iso"]).sum())
    ch = d["chunk"][:n0]
    assert ch.max() + 1 == len(rows), (ch.max() + 1, len(rows))
    for g in groups[:ntr:997]:                         # spot-check chunk/text alignment
        assert np.array_equal(d["y"][g], ev.label[rows[ch[g[0]]]].to_numpy()), "chunk/text misalignment"
    first = {}
    keep_chunk = np.array([first.setdefault(" ".join(ev.word[r]), i) == i for i, r in enumerate(rows)])
    rows_v = np.flatnonzero(d["y"][:n0] >= 0)
    keep = [keep_chunk[ch[g[0]]] for g in groups[:ntr]] + [keep_chunk[ch[rows_v[g[0] - n0]]] for g in groups[ntr:]]
    kept = [g for g, k in zip(groups, keep) if k]
    ntr2 = int(np.sum(keep[:ntr]))
    print(f"dedup: sentence groups {ntr} -> {ntr2}, isolated {len(groups) - ntr} -> {len(kept) - ntr2}", flush=True)
    return kept, ntr2


def score(p, d, lp, tau):
    """Holdout-shaped metric: sentence vocab rows and isolated rows, isolated weighted ISO_W."""
    s, i = (d["y"] >= 0) & ~d["iso"], (d["y"] >= 0) & d["iso"]
    a, b = core.bacc(p[s] - tau * lp, d["y"][s]), core.bacc(p[i] - tau * lp, d["y"][i])
    return (1 - ISO_W) * a + ISO_W * b, a, b


def dedup_mask(va) -> np.ndarray:
    """Validator rows of whole 4-9-word sentences, one chunk per sentence text (honest metric)."""
    ev = core.load_events()
    ho = ev[ev.split == "heldout"]
    rows = np.concatenate([r for r, _, _ in core.sentence_chunks(ho)])
    text = ho.groupby(["rec", "sent"]).word.transform(lambda w: " ".join(w))[rows].to_numpy()
    n = len(rows)
    whole = va["sent_start"][:n] & va["sent_end"][:n] & (va["n"][:n] >= 4) & (va["n"][:n] <= 9)
    first: dict = {}
    for c, t in zip(va["chunk"][:n][whole], text[whole]):
        first.setdefault(t, c)
    m = np.isin(va["chunk"][:n], list(first.values())) & whole & (va["y"][:n] >= 0)
    return np.r_[m, np.zeros(len(va["y"]) - n, bool)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--bs", type=int, default=256)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--lr_time", type=float, default=1e-3)
    ap.add_argument("--noise", type=float, default=0.0, help="latent Gaussian noise, x per-dim std")
    ap.add_argument("--tau", type=float, default=0.25)
    ap.add_argument("--iso_frac", type=float, default=0.2)
    # privileged information (training only): timing teacher, gap regression, OOV supervision
    ap.add_argument("--kd", type=float, default=0.0, help="weight of KL to the timing teacher")
    ap.add_argument("--kd_temp", type=float, default=2.0)
    ap.add_argument("--aux", type=float, default=0.0, help="weight of log-gap regression from MEG")
    ap.add_argument("--oov_w", type=float, default=0.0, help="CE weight of the OOV class (0: 50-way)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--phon", type=float, default=0.0, help="weight of the phoneme-bag head, every word")
    ap.add_argument("--nphon", type=float, default=0.0, help="weight of the phoneme-count (length) head")
    ap.add_argument("--fold", default="", help="k/K: train without training-fold k; save its out-of-fold logits")
    ap.add_argument("--only", default="", help="k/K: train on training-fold k alone (cross-fitting pilot)")
    # balanced-accuracy objectives (BAcc is dominated by rare verbs): logit adjustment and rare-class sampling
    ap.add_argument("--la", type=float, default=0.0, help="train on logits + la*log prior (Menon et al. 2021)")
    ap.add_argument("--cw_pow", type=float, default=0.5, help="CE class weight = count^-cw_pow (0.5: historical)")
    ap.add_argument("--dedup", action="store_true", help="each unique training chunk text once (dedup_groups)")
    ap.add_argument("--final", action="store_true",
                    help="save the last step, no selection (the validator may be inside the training data)")
    ap.add_argument("--rare", type=float, default=0.0,
                    help="sample groups with weight max_c (median count/count_c)^rare over their labelled words")
    # mode consistency (dual-mode ASR, arXiv 2010.06030; Parakeet-unified): the isolated 1 s copy of a word learns
    # the detached sentence-mode posterior of the same occurrence, computed in the same batch
    ap.add_argument("--cons", type=float, default=0.0, help="weight of KL(sentence mode || isolated mode)")
    ap.add_argument("--cons_temp", type=float, default=1.0)
    ap.add_argument("--pair", action="store_true",
                    help="put each sampled isolated word's own sentence group in the batch (implied by --cons)")
    # masked latent modelling (MEG-XL, arXiv 2602.02494): zero a share of sentence-word latents, keep their CE
    # (decode the word from context alone) and regress the hidden latent from the context output
    ap.add_argument("--mlm", type=float, default=0.0, help="share of sentence-word latents masked per step")
    ap.add_argument("--mlm_w", type=float, default=1.0, help="weight of the masked-latent reconstruction loss")
    # looped transformer: re-run a slice of the warm-started blocks (more depth, no new block weights)
    ap.add_argument("--loop", default="", help="a,b,r: blocks[a:b] run r times (r=1 == plain stack)")
    ap.add_argument("--loop_rand", action="store_true", help="train with r ~ U{1..r} per step, predict at r")
    # no-overlap training (reader/clean_word): every sentence word's latent is replaced by the latent of ANOTHER
    # occurrence of the same word type, so latents in a training sentence never come from overlapping windows and the
    # context stage cannot learn onset spacing from shared samples. Types heard once borrow a random OOV word.
    # ponytail: two donors can come from one source sentence (rare, ~780k words); exclude if the gap probe shows a leak
    ap.add_argument("--resample", action="store_true", help="train sentences from non-overlapping donor windows")
    ap.add_argument("--scratch", action="store_true", help="re-initialise the context blocks (no warm start from a "
                    "context stage that was trained on overlapping windows); use a higher --lr, e.g. 2e-4")
    a = ap.parse_args()
    # the validator has real, overlapping windows, so "best step" would pick the warm start that still reads overlap
    a.final = a.final or a.resample
    a.pair = a.pair or a.cons > 0
    assert not (a.resample and a.pair), "--resample: plain sampling only"
    assert not (a.pair and (a.fold or a.rare)), "--pair/--cons: plain sampling only"
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    (tr, gtr, ftr, ntr), (va, gva, fva, _) = load("train"), load("heldout")
    if a.dedup:
        gtr, ntr = dedup_groups(tr, gtr, ntr)
    oof = None
    if a.fold or a.only:                         # cross-fitting: hold out (or keep only) one fold of training recordings
        from featdec.train import fold_recs
        n0 = len(tr["rec"])
        rec_all = np.r_[tr["rec"], tr["rec"][tr["y"][:n0] >= 0]]
        held = set(fold_recs(core.load_events(), a.fold or a.only, inside=True))
        inside = np.array([rec_all[g[0]] in held for g in gtr])
        oof = [g for g, m in zip(gtr, inside) if m] if a.fold else None
        keep = inside if a.only else ~inside
        ntr = int(keep[:ntr].sum())
        gtr = [g for g, m in zip(gtr, keep) if m]
        print(f"fold {a.fold or a.only}: training on {len(gtr)} groups ({ntr} sentence)"
              + (f", out-of-fold {len(oof)}" if oof else ""), flush=True)
    if a.resample:
        ev = core.load_events()
        ev = ev[ev.split == "train"]
        by_rec = {}
        for c in core.sentence_chunks(ev):                 # build order, as in dedup_groups
            by_rec.setdefault(ev.rec[c[0][0]], []).append(c)
        ev_rows = np.concatenate([r for cc in by_rec.values() for r, _, _ in cc])
        n0 = int((~tr["iso"]).sum())
        assert len(ev_rows) == n0 and np.array_equal(tr["y"][:n0], ev.label[ev_rows].to_numpy()), "row/word misalignment"
        code = np.unique(ev.word[ev_rows].to_numpy().astype(str), return_inverse=True)[1]
        order = np.argsort(code, kind="stable")
        n_occ = np.bincount(code)
        start = np.r_[0, np.cumsum(n_occ)[:-1]]
        rank = np.empty(n0, np.int64)
        rank[order] = np.arange(n0) - start[code[order]]
        oov_rows = np.flatnonzero(tr["y"][:n0] < 0)
        rs_rng = np.random.default_rng(a.seed + 2000)       # own stream: batch sampling stays identical to the plain run

        def donors(rows):
            c = code[rows]
            m = n_occ[c]
            d_ = order[start[c] + (rank[rows] + 1 + rs_rng.integers(0, np.maximum(m - 1, 1))) % m]
            d_[m == 1] = rs_rng.choice(oov_rows, int((m == 1).sum()))
            same = d_ == rows                              # a once-heard word drew itself: take the next OOV row
            d_[same] = oov_rows[(np.searchsorted(oov_rows, d_[same]) + 1) % len(oov_rows)]
            assert (code[d_][m > 1] == c[m > 1]).all() and (d_ != rows).all(), "donor must be another occurrence"
            return d_
        print(f"resample: {n0} sentence rows, {len(n_occ)} word types, {(n_occ[code] == 1).mean():.3f} of rows are "
              f"single-occurrence types (random OOV donor)", flush=True)
    dd = dedup_mask(va)
    cnt = np.bincount(tr["y"][(tr["y"] >= 0) & ~tr["iso"]], minlength=core.V).astype(float)
    lp = np.log(cnt / cnt.sum())
    wv = cnt ** -a.cw_pow / (cnt ** -a.cw_pow).mean()
    lp_t = torch.tensor(lp, dtype=torch.float32, device=core.DEVICE)
    # group sampling weights: 1 unless the group holds a rare labelled word (sentence and isolated pools alike)
    rw = np.clip(np.median(cnt) / cnt, 1, None) ** a.rare
    gw = np.array([max([1.0] + [rw[c] for c in tr["y"][g] if c >= 0]) for g in gtr])
    p_sent, p_iso = gw[:ntr] / gw[:ntr].sum(), gw[ntr:] / gw[ntr:].sum()
    if a.pair:                              # isolated group ntr+k copies sentence row rows_v[k] (see load)
        n0 = int((~tr["iso"]).sum())
        rows_v = np.flatnonzero(tr["y"][:n0] >= 0)
        assert len(rows_v) == len(gtr) - ntr and all(gtr[ntr + k][0] == n0 + k for k in (0, len(rows_v) - 1))
        gidx, gpos = np.empty(n0, np.int64), np.empty(n0, np.int64)
        for j, g in enumerate(gtr[:ntr]):
            gidx[g], gpos[g] = j, np.arange(len(g))
        par_g, par_p = gidx[rows_v], gpos[rows_v]
        assert np.array_equal(tr["y"][rows_v], tr["y"][n0:])
    n_out = 51 if (a.kd or a.oov_w) else 50
    w = torch.tensor(np.r_[wv, a.oov_w][:n_out], dtype=torch.float32, device=core.DEVICE)
    zstd = torch.from_numpy(tr["Z"][::50].std(0)).to(core.DEVICE)
    model = NewCtx(core.load_exp035(), n_out=n_out, aux=a.aux > 0)
    if a.scratch:
        for mod in [*model.blocks.modules(), model.norm, model.cls]:
            if hasattr(mod, "reset_parameters"):
                mod.reset_parameters()
    if a.phon or a.nphon:                  # phoneme bag (P outputs) + phoneme count (1 output)
        model.phon_head = nn.Linear(768, tr["phon"].shape[1] + 1)
    if a.loop:
        model.set_loop(*map(int, a.loop.split(",")))
    loop_rng = np.random.default_rng(a.seed + 1000)    # own stream: batches stay identical to the plain run
    model = model.to(core.DEVICE)
    rec = nn.Linear(768, 768).to(core.DEVICE)          # not part of the saved model: training-only head
    heads = list(model.cls.parameters()) + (list(model.aux.parameters()) if model.aux is not None else [])
    new_heads = list(model.phon_head.parameters()) if model.phon_head is not None else []
    opt = torch.optim.AdamW([{"params": list(model.blocks.parameters()) + list(model.norm.parameters()), "lr": a.lr},
                             {"params": heads, "lr": a.lr if n_out == 50 and not a.aux else 10 * a.lr},
                             {"params": new_heads + list(rec.parameters()), "lr": 1e-3},
                             {"params": [*model.time.parameters(), *(model.inj.parameters() if model.inj else [])],
                              "lr": a.lr_time}], weight_decay=0.01)
    base = score(va["ctx"], va, lp, a.tau)
    base_dd = core.bacc(va["ctx"][dd] - a.tau * lp, va["y"][dd])
    best, t0 = -1.0, time.time()
    for step in range(a.steps + 1):
        if step % 500 == 0:
            p = predict(model, va, gva, fva)
            s, sa, sb = score(p, va, lp, a.tau)
            sd = core.bacc(p[dd] - a.tau * lp, va["y"][dd])
            print(f"step {step:5d}  val {s:.4f} [sent {sa:.4f} iso {sb:.4f}] dedup {sd:.4f}  "
                  f"(EXP035 {base[0]:.4f} [{base[1]:.4f} {base[2]:.4f}] dedup {base_dd:.4f})  "
                  f"{time.time() - t0:.0f}s", flush=True)
            if s > best and not a.final:
                best = s
                torch.save(model.state_dict(), a.out)
        if step == a.steps and a.final:
            torch.save(model.state_dict(), a.out)
            break
        model.train()
        n_iso = int(a.bs * a.iso_frac)
        if a.pair:                          # [parents of the isolated picks, random sentence groups, isolated picks]
            k = np.random.randint(0, len(gtr) - ntr, n_iso)
            sel = np.r_[par_g[k], np.random.randint(0, ntr, a.bs - 2 * n_iso), ntr + k]
        else:
            sel = (np.r_[np.random.randint(0, ntr, a.bs - n_iso), np.random.randint(ntr, len(gtr), n_iso)]
                   if not a.rare else                           # unchanged RNG stream when rare == 0
                   np.r_[np.random.choice(ntr, a.bs - n_iso, p=p_sent), ntr + np.random.choice(len(gtr) - ntr, n_iso, p=p_iso)])
        Z, Fz, Y, M, T, G, PH, NP = batchify(tr, gtr, ftr, sel, with_targets=True)
        if a.resample:                      # sentence groups only; isolated copies keep their own window
            jj, ll, rr = zip(*[(j, l, r) for j, i in enumerate(sel) if i < ntr for l, r in enumerate(gtr[i])])
            Z[list(jj), list(ll)] = torch.from_numpy(tr["Z"][donors(np.array(rr))]).to(Z.device)
        if a.noise:
            Z = Z + a.noise * zstd * torch.randn_like(Z)
        if a.mlm:
            Z0 = Z
            hide = M & (M.sum(1, keepdim=True) > 1) & (torch.rand(M.shape, device=M.device) < a.mlm)
            Z = Z.masked_fill(hide[..., None], 0.0)
        h = model.hidden(Z, Fz, M, r=int(loop_rng.integers(1, model.loop[2] + 1)) if a.loop_rand else None)
        lg = model.cls(h)
        tgt = torch.where((Y < 0) & M & (Fz[..., 8] == 0), torch.full_like(Y, 50), Y) if n_out == 51 else Y
        keep = tgt >= 0
        lg_ce = lg if not a.la else torch.cat([lg[..., :50] + a.la * lp_t, lg[..., 50:]], -1)
        loss = F.cross_entropy(lg_ce[keep], tgt[keep], weight=w)
        if a.kd:
            has = torch.isfinite(T[..., 0]) & M
            pt = torch.softmax(T[has] / a.kd_temp, -1)
            ls = torch.log_softmax(lg[has] / a.kd_temp, -1)
            loss = loss + a.kd * a.kd_temp ** 2 * (pt * (torch.log(pt + 1e-9) - ls)).sum(-1).mean()
        if a.cons:
            pp = torch.from_numpy(par_p[k]).to(lg.device)
            assert step > 3 or torch.equal(Y[torch.arange(n_iso), pp], Y[a.bs - n_iso:, 0]), "pairing broken"
            t = lg[torch.arange(n_iso), pp].detach() / a.cons_temp
            s = lg[a.bs - n_iso:, 0] / a.cons_temp
            loss = loss + a.cons * a.cons_temp ** 2 * F.kl_div(F.log_softmax(s, -1), F.log_softmax(t, -1),
                                                               log_target=True, reduction="batchmean")
        if model.phon_head is not None:
            po = model.phon_head(h)
            ok = M & torch.isfinite(NP)
            if a.phon:
                loss = loss + a.phon * F.binary_cross_entropy_with_logits(po[..., :-1][ok], PH[ok])
            if a.nphon:
                loss = loss + a.nphon * F.mse_loss(po[..., -1][ok], NP[ok])
        if a.mlm and hide.any():
            loss = loss + a.mlm_w * F.mse_loss(rec(h[hide]) / zstd, Z0[hide] / zstd)
        if a.aux:
            pg = model.aux(h)
            ok = torch.isfinite(G)
            loss = loss + a.aux * F.mse_loss(pg[ok], G[ok])
        opt.zero_grad()
        loss.backward()
        opt.step()
    print(f"best val {best:.4f} saved {a.out}")
    if oof is not None:                          # out-of-fold logits of the best checkpoint, training-row indices
        model.load_state_dict(torch.load(a.out, map_location=core.DEVICE))
        L = predict(model, tr, oof, ftr)
        rows = np.concatenate(oof)
        np.savez(a.out.replace(".pt", "_oof.npz"), rows=rows, logits=L[rows])
        print(f"saved out-of-fold logits for {len(rows)} rows", flush=True)


if __name__ == "__main__":
    main()


@torch.inference_mode()
def holdout_logits(ckpt: str, h=None) -> np.ndarray:
    """(960, 50) logits of a trained NewCtx on the Deep holdout, canonical order (h: vocabseq.holdout.encode output)."""
    if h is None:
        h = np.load(core.WORK / ("holdout_exp035.npz" if GEOM_EVAL == "sent" else f"holdout_{GEOM_EVAL}_exp035.npz"))
    gp, gn, pos, n = (h["timing"][:, k] for k in range(4))
    sent = h["source"] == "sentence"
    d = {"pos": np.where(sent, pos, 0).astype(int), "n": np.where(sent, n, 1).astype(int),
         "gap_prev": gp, "gap_next": gn, "sent_start": np.ones(len(gp), bool), "sent_end": np.ones(len(gp), bool)}
    feats = features(d)
    feats[~sent] = ISO_FEAT
    groups = [np.flatnonzero(sent & (h["epoch"] == e)) for e in np.unique(h["epoch"][sent])]
    groups = split_groups(groups) + [np.array([i]) for i in np.flatnonzero(~sent)]
    model = load_newctx(ckpt)
    dd = {"Z": h["Z"].astype(np.float32), "y": np.full(len(gp), -1)}
    return predict(model, dd, groups, feats)


def export(ckpt: str, tag: str):
    """Validator + holdout logits of a trained NewCtx, for HMM fusion elsewhere."""
    va, gva, fva, _ = load("heldout")
    model = load_newctx(ckpt)
    raw = dict(np.load(core.WORK / f"heldout_{GEOM_EVAL}_exp035.npz"))
    v = raw["y"] >= 0
    rep = lambda k: np.concatenate([raw[k], raw[k][v]])       # sentence rows, then isolated rows
    # sentence-text id (for dedup / group splits: TIMIT SA and MOCHA texts repeat across sessions)
    ev = core.load_events()
    ho = ev[ev.split == "heldout"]
    rows = np.concatenate([r for r, _, _ in core.sentence_chunks(ho)])
    text = ho.groupby(["rec", "sent"]).word.transform(lambda w: " ".join(w))[rows].to_numpy()
    text_id = np.unique(text, return_inverse=True)[1]
    whole = raw["sent_start"] & raw["sent_end"]
    np.savez(core.WORK / f"{tag}_heldout_logits.npz", logits=predict(model, va, gva, fva),
             exp035_logits=va["ctx"], y=va["y"], iso=va["iso"], rec=rep("rec"), chunk=rep("chunk"),
             pos=rep("pos"), n=rep("n"), gap_next=rep("gap_next"),
             text_id=np.r_[text_id, text_id[v]], whole=np.r_[whole, whole[v]])
    np.savez(core.WORK / f"{tag}_holdout_logits.npz", logits=holdout_logits(ckpt))
