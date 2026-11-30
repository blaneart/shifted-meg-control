"""PNPL 2026 Deep -- context Transformer over word sequences.

Decodes each word *in the company of its neighbours* rather than in isolation.
d'Ascoli et al. attribute roughly a 50% relative gain to this stage, and it is
the only remaining change that adds genuine information rather than restructuring
the same 50 labels.

Runs a matched pair on identical data, sequences, encoder init and budget:
  noctx_control    words encoded independently  (current best model)
  ctx_transformer  same encoder + 8-layer rotary Transformer across the sequence
so the delta isolates context and nothing else.

Three design choices worth stating:
  * Class balance: sequences are sampled uniformly (you cannot oversample a rare
    word without distorting its context), so balance is applied in the LOSS via
    1/sqrt(n_c) weights instead of in the sampler.
  * Variable context: training crops each run to a random contiguous length
    1..L, so the model degrades gracefully to the 92 isolated holdout words,
    which arrive as length-1 sequences.
  * Staged optimisation: the encoder is warm-started from the multitask run and
    fine-tuned at 1/10th the Transformer's learning rate.
"""
import os, json, glob, time, hashlib
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
os.system("pip install -q pnpl mne transformers 2>/dev/null")

PRE, POST, DEC = 62, 312, 2
WIN = PRE + POST
V = 50
DEV = "cuda" if torch.cuda.is_available() else "cpu"
torch.manual_seed(0); np.random.seed(0)

CHANNEL_NAMES = ["MEG0111", "MEG0112", "MEG0113", "MEG0121", "MEG0122", "MEG0123", "MEG0131", "MEG0132", "MEG0133", "MEG0141", "MEG0142", "MEG0143", "MEG0211", "MEG0212", "MEG0213", "MEG0221", "MEG0222", "MEG0223", "MEG0231", "MEG0232", "MEG0233", "MEG0241", "MEG0242", "MEG0243", "MEG0311", "MEG0312", "MEG0313", "MEG0321", "MEG0322", "MEG0323", "MEG0331", "MEG0332", "MEG0333", "MEG0341", "MEG0342", "MEG0343", "MEG0411", "MEG0412", "MEG0413", "MEG0421", "MEG0422", "MEG0423", "MEG0431", "MEG0432", "MEG0433", "MEG0441", "MEG0442", "MEG0443", "MEG0511", "MEG0512", "MEG0513", "MEG0521", "MEG0522", "MEG0523", "MEG0531", "MEG0532", "MEG0533", "MEG0541", "MEG0542", "MEG0543", "MEG0611", "MEG0612", "MEG0613", "MEG0621", "MEG0622", "MEG0623", "MEG0631", "MEG0632", "MEG0633", "MEG0641", "MEG0642", "MEG0643", "MEG0711", "MEG0712", "MEG0713", "MEG0721", "MEG0722", "MEG0723", "MEG0731", "MEG0732", "MEG0733", "MEG0741", "MEG0742", "MEG0743", "MEG0811", "MEG0812", "MEG0813", "MEG0821", "MEG0822", "MEG0823", "MEG0911", "MEG0912", "MEG0913", "MEG0921", "MEG0922", "MEG0923", "MEG0931", "MEG0932", "MEG0933", "MEG0941", "MEG0942", "MEG0943", "MEG1011", "MEG1012", "MEG1013", "MEG1021", "MEG1022", "MEG1023", "MEG1031", "MEG1032", "MEG1033", "MEG1041", "MEG1042", "MEG1043", "MEG1111", "MEG1112", "MEG1113", "MEG1121", "MEG1122", "MEG1123", "MEG1131", "MEG1132", "MEG1133", "MEG1141", "MEG1142", "MEG1143", "MEG1211", "MEG1212", "MEG1213", "MEG1221", "MEG1222", "MEG1223", "MEG1231", "MEG1232", "MEG1233", "MEG1241", "MEG1242", "MEG1243", "MEG1311", "MEG1312", "MEG1313", "MEG1321", "MEG1322", "MEG1323", "MEG1331", "MEG1332", "MEG1333", "MEG1341", "MEG1342", "MEG1343", "MEG1411", "MEG1412", "MEG1413", "MEG1421", "MEG1422", "MEG1423", "MEG1431", "MEG1432", "MEG1433", "MEG1441", "MEG1442", "MEG1443", "MEG1511", "MEG1512", "MEG1513", "MEG1521", "MEG1522", "MEG1523", "MEG1531", "MEG1532", "MEG1533", "MEG1541", "MEG1542", "MEG1543", "MEG1611", "MEG1612", "MEG1613", "MEG1621", "MEG1622", "MEG1623", "MEG1631", "MEG1632", "MEG1633", "MEG1641", "MEG1642", "MEG1643", "MEG1711", "MEG1712", "MEG1713", "MEG1721", "MEG1722", "MEG1723", "MEG1731", "MEG1732", "MEG1733", "MEG1741", "MEG1742", "MEG1743", "MEG1811", "MEG1812", "MEG1813", "MEG1821", "MEG1822", "MEG1823", "MEG1831", "MEG1832", "MEG1833", "MEG1841", "MEG1842", "MEG1843", "MEG1911", "MEG1912", "MEG1913", "MEG1921", "MEG1922", "MEG1923", "MEG1931", "MEG1932", "MEG1933", "MEG1941", "MEG1942", "MEG1943", "MEG2011", "MEG2012", "MEG2013", "MEG2021", "MEG2022", "MEG2023", "MEG2031", "MEG2032", "MEG2033", "MEG2041", "MEG2042", "MEG2043", "MEG2111", "MEG2112", "MEG2113", "MEG2121", "MEG2122", "MEG2123", "MEG2131", "MEG2132", "MEG2133", "MEG2141", "MEG2142", "MEG2143", "MEG2211", "MEG2212", "MEG2213", "MEG2221", "MEG2222", "MEG2223", "MEG2231", "MEG2232", "MEG2233", "MEG2241", "MEG2242", "MEG2243", "MEG2311", "MEG2312", "MEG2313", "MEG2321", "MEG2322", "MEG2323", "MEG2331", "MEG2332", "MEG2333", "MEG2341", "MEG2342", "MEG2343", "MEG2411", "MEG2412", "MEG2413", "MEG2421", "MEG2422", "MEG2423", "MEG2431", "MEG2432", "MEG2433", "MEG2441", "MEG2442", "MEG2443", "MEG2511", "MEG2512", "MEG2513", "MEG2521", "MEG2522", "MEG2523", "MEG2531", "MEG2532", "MEG2533", "MEG2541", "MEG2542", "MEG2543", "MEG2611", "MEG2612", "MEG2613", "MEG2621", "MEG2622", "MEG2623", "MEG2631", "MEG2632", "MEG2633", "MEG2641", "MEG2642", "MEG2643"]
CHANNEL_TYPES = ["mag", "grad", "grad", "mag", "grad", "grad", "mag", "grad", "grad", "mag", "grad", "grad", "mag", "grad", "grad", "mag", "grad", "grad", "mag", "grad", "grad", "mag", "grad", "grad", "mag", "grad", "grad", "mag", "grad", "grad", "mag", "grad", "grad", "mag", "grad", "grad", "mag", "grad", "grad", "mag", "grad", "grad", "mag", "grad", "grad", "mag", "grad", "grad", "mag", "grad", "grad", "mag", "grad", "grad", "mag", "grad", "grad", "mag", "grad", "grad", "mag", "grad", "grad", "mag", "grad", "grad", "mag", "grad", "grad", "mag", "grad", "grad", "mag", "grad", "grad", "mag", "grad", "grad", "mag", "grad", "grad", "mag", "grad", "grad", "mag", "grad", "grad", "mag", "grad", "grad", "mag", "grad", "grad", "mag", "grad", "grad", "mag", "grad", "grad", "mag", "grad", "grad", "mag", "grad", "grad", "mag", "grad", "grad", "mag", "grad", "grad", "mag", "grad", "grad", "mag", "grad", "grad", "mag", "grad", "grad", "mag", "grad", "grad", "mag", "grad", "grad", "mag", "grad", "grad", "mag", "grad", "grad", "mag", "grad", "grad", "mag", "grad", "grad", "mag", "grad", "grad", "mag", "grad", "grad", "mag", "grad", "grad", "mag", "grad", "grad", "mag", "grad", "grad", "mag", "grad", "grad", "mag", "grad", "grad", "mag", "grad", "grad", "mag", "grad", "grad", "mag", "grad", "grad", "mag", "grad", "grad", "mag", "grad", "grad", "mag", "grad", "grad", "mag", "grad", "grad", "mag", "grad", "grad", "mag", "grad", "grad", "mag", "grad", "grad", "mag", "grad", "grad", "mag", "grad", "grad", "mag", "grad", "grad", "mag", "grad", "grad", "mag", "grad", "grad", "mag", "grad", "grad", "mag", "grad", "grad", "mag", "grad", "grad", "mag", "grad", "grad", "mag", "grad", "grad", "mag", "grad", "grad", "mag", "grad", "grad", "mag", "grad", "grad", "mag", "grad", "grad", "mag", "grad", "grad", "mag", "grad", "grad", "mag", "grad", "grad", "mag", "grad", "grad", "mag", "grad", "grad", "mag", "grad", "grad", "mag", "grad", "grad", "mag", "grad", "grad", "mag", "grad", "grad", "mag", "grad", "grad", "mag", "grad", "grad", "mag", "grad", "grad", "mag", "grad", "grad", "mag", "grad", "grad", "mag", "grad", "grad", "mag", "grad", "grad", "mag", "grad", "grad", "mag", "grad", "grad", "mag", "grad", "grad", "mag", "grad", "grad", "mag", "grad", "grad", "mag", "grad", "grad", "mag", "grad", "grad", "mag", "grad", "grad", "mag", "grad", "grad"]



class SEBlock(nn.Module):
    """Squeeze over time, excite per channel."""
    def __init__(self, dim, r=8):
        super().__init__()
        self.fc = nn.Sequential(nn.Linear(dim, dim//r), nn.GELU(),
                                nn.Linear(dim//r, dim), nn.Sigmoid())
    def forward(self, x):                    # (B, C, T)
        return x * self.fc(x.mean(-1))[..., None]


class MultiScaleStem(nn.Module):
    """Parallel kernels so the model sees fast transients and slow envelopes
    at the same depth, instead of only through stacked dilations."""
    def __init__(self, cin, dim, kernels=(3, 9, 27), dropout=0.1):
        super().__init__()
        per = dim // len(kernels)
        self.branches = nn.ModuleList([
            nn.Sequential(nn.Conv1d(cin, per, k, padding=k//2),
                          nn.BatchNorm1d(per), nn.GELU())
            for k in kernels])
        self.out = nn.Sequential(nn.Conv1d(per*len(kernels), dim, 1),
                                 nn.BatchNorm1d(dim), nn.GELU(), nn.Dropout(dropout))
    def forward(self, x):
        return self.out(torch.cat([b(x) for b in self.branches], 1))


class ConformerBlock(nn.Module):
    """Macaron layout, per MEGConformer: FF/2 -> MHSA -> depthwise conv -> FF/2."""
    def __init__(self, dim, heads=4, kernel=31, dropout=0.1, ff_mult=4):
        super().__init__()
        ff = lambda: nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim*ff_mult),
                                   nn.GELU(), nn.Dropout(dropout),
                                   nn.Linear(dim*ff_mult, dim), nn.Dropout(dropout))
        self.ff1, self.ff2 = ff(), ff()
        self.nattn = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.nconv = nn.LayerNorm(dim)
        self.conv = nn.Sequential(
            nn.Conv1d(dim, dim*2, 1), nn.GLU(dim=1),
            nn.Conv1d(dim, dim, kernel, padding=kernel//2, groups=dim),
            nn.BatchNorm1d(dim), nn.GELU(), nn.Conv1d(dim, dim, 1), nn.Dropout(dropout))
        self.norm = nn.LayerNorm(dim)
    def forward(self, x):                    # (B, C, T)
        h = x.transpose(1, 2)                # (B, T, C)
        h = h + 0.5*self.ff1(h)
        a = self.nattn(h); h = h + self.attn(a, a, a, need_weights=False)[0]
        h = h + self.conv(self.nconv(h).transpose(1, 2)).transpose(1, 2)
        h = h + 0.5*self.ff2(h)
        return self.norm(h).transpose(1, 2)


ARPA = {
 "is":"IH Z", "the":"DH AH", "a":"AH", "to":"T UW", "it":"IH T", "i":"AY",
 "not":"N AA T", "was":"W AA Z", "we":"W IY", "be":"B IY", "he":"HH IY",
 "that":"DH AE T", "have":"HH AE V", "this":"DH IH S", "they":"DH EY",
 "of":"AH V", "there":"DH EH R", "and":"AH N D", "are":"AA R", "in":"IH N",
 "but":"B AH T", "will":"W IH L", "so":"S OW", "all":"AO L", "my":"M AY",
 "for":"F AO R", "she":"SH IY", "were":"W ER", "any":"EH N IY",
 "really":"R IH L IY", "at":"AE T", "out":"AW T", "our":"AW ER", "am":"AE M",
 "it's":"IH T S", "had":"HH AE D", "him":"HH IH M", "an":"AE N",
 "very":"V EH R IY", "has":"HH AE Z", "do":"D UW", "can":"K AE N",
 "time":"T AY M", "think":"TH IH NG K", "good":"G UH D",
 "always":"AO L W EY Z", "new":"N UW", "people":"P IY P AH L",
 "as":"AE Z", "on":"AA N",
}

PHONES = sorted({p for v in ARPA.values() for p in v.split()})


def phoneme_vector(word):
    """presence multi-hot ++ mean normalised position per phone.

    Captures both *which* phones occur and roughly *where*, so `was` (W AA Z)
    and `as` (AE Z) differ in the ordered half even where they overlap.
    """
    seq = ARPA.get(word, "").split()
    n = len(PHONES)
    pres = np.zeros(n, dtype=np.float32)
    pos = np.zeros(n, dtype=np.float32)
    cnt = np.zeros(n, dtype=np.float32)
    for i, p in enumerate(seq):
        j = PHONES.index(p)
        pres[j] = 1.0
        pos[j] += (i + 1) / max(len(seq), 1)
        cnt[j] += 1
    pos = np.divide(pos, np.maximum(cnt, 1))
    v = np.concatenate([pres, pos])
    nrm = np.linalg.norm(v)
    return v / nrm if nrm > 0 else v


def phoneme_matrix(vocab):
    return np.stack([phoneme_vector(w) for w in vocab]).astype(np.float32)



class InstanceNorm(nn.Module):
    """Per-sample, per-channel normalisation across time. No running stats."""
    def __init__(self, clamp=5.0, eps=1e-5):
        super().__init__(); self.clamp = clamp; self.eps = eps
    def forward(self, x):                       # (B, C, T)
        m = x.mean(-1, keepdim=True)
        s = x.std(-1, keepdim=True) + self.eps
        return torch.clamp((x - m) / s, -self.clamp, self.clamp)


class SpatialAttention(nn.Module):
    """Defossez-style spatial attention over real sensor geometry.

    Each of `out_ch` learned virtual sensors is a softmax-weighted mixture of
    the 306 physical sensors, where the weights are produced by a 2-D Fourier
    basis evaluated at each sensor's (x, y) position. This bakes in the fact
    that neighbouring sensors carry related signal -- a plain 1x1 conv has to
    learn that from scratch.
    """
    def __init__(self, sensor_xy, out_ch=270, k_harmonics=32, dropout=0.1,
                 init_std=0.1):
        super().__init__()
        xy = torch.as_tensor(sensor_xy, dtype=torch.float32)      # (S, 2) in [0,1]
        k = torch.arange(k_harmonics, dtype=torch.float32)
        # basis: cos/sin(2*pi*(kx*x + ky*y)) for all (kx, ky) pairs
        kx, ky = torch.meshgrid(k, k, indexing="ij")
        phase = 2 * np.pi * (kx.reshape(-1)[None, :] * xy[:, :1]
                             + ky.reshape(-1)[None, :] * xy[:, 1:])
        basis = torch.cat([torch.cos(phase), torch.sin(phase)], dim=1)  # (S, 2K^2)
        self.register_buffer("basis", basis)
        # init_std matters a lot: at 0.02 the softmax is within 4% of uniform,
        # every virtual sensor becomes the same channel average (pairwise |r|
        # 0.64) and layer 1 destroys the spatial information. 0.1 gives
        # entropy 2.5 vs 5.7 uniform and |r| 0.07.
        self.w = nn.Parameter(torch.randn(out_ch, basis.shape[1]) * init_std)
        self.drop = nn.Dropout(dropout)
    def forward(self, x):                        # (B, S, T)
        a = torch.softmax(self.w @ self.basis.T, dim=-1)   # (out_ch, S)
        return self.drop(torch.einsum("os,bst->bot", a, x))


class ResBlock(nn.Module):
    def __init__(self, dim, k=3, d=1, p=0.2):
        super().__init__()
        pad = d * (k - 1) // 2
        self.net = nn.Sequential(
            nn.Conv1d(dim, dim, k, padding=pad, dilation=d), nn.BatchNorm1d(dim),
            nn.GELU(), nn.Dropout(p),
            nn.Conv1d(dim, dim, k, padding=pad, dilation=d), nn.BatchNorm1d(dim))
        self.act = nn.GELU()
    def forward(self, x): return self.act(x + self.net(x))


class AttnPool(nn.Module):
    def __init__(self, dim, heads=4):
        super().__init__(); self.score = nn.Conv1d(dim, heads, 1)
    def forward(self, x):
        w = torch.softmax(self.score(x), -1)
        return torch.einsum("bct,bht->bhc", x, w).flatten(1)


class BrainEncoder(nn.Module):
    def __init__(self, sensor_xy, n_classes=50, dim=320, emb_dim=1024,
                 dropout=0.2, n_blocks=6, spatial_ch=270, phon_dim=68,
                 use_se=False, use_multiscale=False, n_conformer=0):
        super().__init__()
        self.inorm = InstanceNorm()
        self.spatial = SpatialAttention(sensor_xy, spatial_ch, dropout=dropout)
        # Parallel 1x1 path: guarantees direct access to individual sensors even
        # if the geometric attention is unhelpful, so this can never be worse
        # than the plain channel-mixing stem it replaces.
        self.direct = nn.Conv1d(306, spatial_ch, 1)
        self.stem = (MultiScaleStem(spatial_ch*2, dim, dropout=dropout)
                     if use_multiscale else
                     nn.Sequential(nn.Conv1d(spatial_ch*2, dim, 1),
                                   nn.BatchNorm1d(dim), nn.GELU()))
        self.blocks = nn.Sequential(
            *[ResBlock(dim, 3, d, dropout) for d in (1, 2, 4, 8, 16, 32)[:n_blocks]])
        self.se = SEBlock(dim) if use_se else nn.Identity()
        self.conformer = (nn.Sequential(*[ConformerBlock(dim, 4, 31, dropout)
                                          for _ in range(n_conformer)])
                          if n_conformer else nn.Identity())
        self.pool = AttnPool(dim, 4)
        self.trunk = nn.Sequential(nn.LayerNorm(dim * 4), nn.Dropout(dropout),
                                   nn.Linear(dim * 4, 768), nn.GELU())
        self.proj = nn.Linear(768, emb_dim)      # semantic head  -> t5 space
        self.cls  = nn.Linear(768, n_classes)    # lexical head   -> 50 logits
        self.phon = nn.Linear(768, phon_dim)     # phonetic head  -> ARPAbet vec
    def latent(self, x):
        """Shared representation z, before the task heads."""
        x = self.inorm(x)
        h = torch.cat([self.spatial(x), self.direct(x)], dim=1)
        h = self.conformer(self.se(self.blocks(self.stem(h))))
        return self.trunk(self.pool(h))

    def forward(self, x):
        h = self.latent(x)
        return self.proj(h), self.cls(h), self.phon(h)


class DSigLIP(nn.Module):
    """Deduplicated SigLIP (d'Ascoli et al. 2025).

    Sigmoid pairwise loss between brain features and word embeddings. Within a
    batch, any *repeat* of a word is dropped from the negative set for that
    word, so a frequent word like `the` does not supply hundreds of spurious
    negatives against its own other occurrences.
    """
    def __init__(self, word_emb, init_t=10.0, init_b=-10.0):
        super().__init__()
        self.register_buffer("W", F.normalize(torch.as_tensor(word_emb,
                                              dtype=torch.float), dim=-1))
        self.logit_scale = nn.Parameter(torch.tensor(float(np.log(init_t))))
        self.bias = nn.Parameter(torch.tensor(float(init_b)))
    def forward(self, feats, labels):
        z = F.normalize(feats, dim=-1)
        logits = z @ self.W.T * self.logit_scale.exp() + self.bias   # (B, V)
        tgt = -torch.ones_like(logits)
        tgt[torch.arange(len(labels)), labels] = 1.0
        # NOTE: d'Ascoli's deduplication applies to the batch x batch similarity
        # matrix, where a repeated word shows up as a spurious off-diagonal
        # negative. Here we score against the fixed 50-word vocabulary, so each
        # column IS a distinct class -- there are no duplicates to remove, and
        # the correct negative set is simply every class but the true one.
        return -F.logsigmoid(tgt * logits).mean()

    def scores(self, feats):
        return F.normalize(feats, dim=-1) @ self.W.T


class FullVocabularyDSigLIP(nn.Module):
    """Batchwise D-SigLIP over occurrence-level T5 targets.

    All aligned words are positives, irrespective of membership in the fixed
    evaluation vocabulary.  Repeated word identities are removed from the
    off-diagonal negative set.  In-vocabulary anchor rows are class-balanced
    and receive a fixed share of the semantic objective, while OOV anchor rows
    receive the remainder.  Targets still serve as negatives across both
    groups, so mixed batches structure one shared embedding space.
    """
    def __init__(self, init_t=10.0, init_b=-10.0):
        super().__init__()
        self.logit_scale = nn.Parameter(torch.tensor(float(np.log(init_t))))
        self.bias = nn.Parameter(torch.tensor(float(init_b)))

    def forward(self, feats, targets, word_types, labels, class_weights,
                iv_fraction=0.5):
        assert feats.ndim == targets.ndim == 2
        assert len(feats) == len(targets) == len(word_types) == len(labels)
        z = F.normalize(feats, dim=-1)
        t = F.normalize(targets, dim=-1)
        assert torch.isfinite(t).all(), "non-finite contextual-T5 targets"
        assert (targets.norm(dim=-1) > 1e-6).all(), "zero contextual-T5 target"
        logits = z @ t.T * self.logit_scale.exp() + self.bias
        n = len(feats)
        eye = torch.eye(n, dtype=torch.bool, device=feats.device)
        same_word = word_types[:, None].eq(word_types[None, :])
        valid_pair = eye | ~same_word
        signs = torch.where(eye, torch.ones_like(logits), -torch.ones_like(logits))
        pair_loss = -F.logsigmoid(signs * logits)
        row_loss = (pair_loss * valid_pair).sum(1) / valid_pair.sum(1).clamp_min(1)

        iv = labels >= 0
        pieces = []
        if iv.any():
            w = class_weights[labels[iv]]
            pieces.append(iv_fraction * (row_loss[iv] * w).sum() / w.sum())
        if (~iv).any():
            pieces.append((1.0 - iv_fraction) * row_loss[~iv].mean())
        # A batch containing only one group must not shrink the loss merely
        # because the other group's requested mass is absent.
        if len(pieces) == 1:
            return pieces[0] / (iv_fraction if iv.any() else 1.0-iv_fraction)
        return sum(pieces)



class RotaryPE(nn.Module):
    """Rotary positional embeddings (d'Ascoli use rotary, not learned/sinusoid)."""
    def __init__(self, dim, base=10000.0):
        super().__init__()
        inv = 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer("inv", inv)

    def forward(self, x):                        # (B, L, H, D)
        L, D = x.shape[1], x.shape[-1]
        t = torch.arange(L, device=x.device).float()
        f = torch.einsum("l,d->ld", t, self.inv)          # (L, D/2)
        cos, sin = f.cos()[None, :, None, :], f.sin()[None, :, None, :]
        x1, x2 = x[..., 0::2], x[..., 1::2]
        out = torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], -1)
        return out.flatten(-2)


class Block(nn.Module):
    def __init__(self, dim, heads, dropout=0.1, ff_mult=4):
        super().__init__()
        self.h, self.dh = heads, dim // heads
        self.n1, self.n2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        self.o = nn.Linear(dim, dim)
        self.rope = RotaryPE(self.dh)
        self.ff = nn.Sequential(nn.Linear(dim, dim*ff_mult), nn.GELU(),
                                nn.Dropout(dropout), nn.Linear(dim*ff_mult, dim))
        self.drop = nn.Dropout(dropout)

    def forward(self, x, pad_mask):               # x (B,L,C); pad_mask (B,L) True=real
        B, L, C = x.shape
        q, k, v = self.qkv(self.n1(x)).chunk(3, -1)
        q, k, v = [t.view(B, L, self.h, self.dh) for t in (q, k, v)]
        q, k = self.rope(q), self.rope(k)
        q, k, v = [t.transpose(1, 2) for t in (q, k, v)]           # (B,H,L,D)
        am = pad_mask[:, None, None, :].expand(B, self.h, L, L)
        a = torch.nn.functional.scaled_dot_product_attention(
            q, k, v, attn_mask=am)
        a = a.transpose(1, 2).reshape(B, L, C)
        x = x + self.drop(self.o(a))
        return x + self.drop(self.ff(self.n2(x)))


class ContextTransformer(nn.Module):
    """Wraps a frozen-or-finetuned word encoder with a contextual Transformer."""

    def __init__(self, encoder, dim=768, n_layers=8, heads=8, n_classes=50,
                 dropout=0.1, emb_dim=1024, phon_dim=68):
        super().__init__()
        self.encoder = encoder
        self.blocks = nn.ModuleList([Block(dim, heads, dropout) for _ in range(n_layers)])
        self.norm = nn.LayerNorm(dim)
        self.cls = nn.Linear(dim, n_classes)
        self.proj = nn.Linear(dim, emb_dim)
        self.phon = nn.Linear(dim, phon_dim)

    def encode_words(self, x):                    # x (B, L, 306, T)
        B, L = x.shape[:2]
        z = self.encoder.latent(x.reshape(B * L, *x.shape[2:]))
        return z.reshape(B, L, -1)

    def forward(self, x, pad_mask):
        h = self.encode_words(x)
        for b in self.blocks:
            h = b(h, pad_mask)
        h = self.norm(h)
        return self.proj(h), self.cls(h), self.phon(h)


def sensor_xy():
    try:
        import mne
        lay = mne.channels.read_layout("Vectorview-all")
        idx = {n.replace(" ", ""): i for i, n in enumerate(lay.names)}
        xy = np.array([lay.pos[idx[n]][:2] for n in CHANNEL_NAMES], dtype=np.float32)
        xy = (xy - xy.min(0)) / (xy.max(0) - xy.min(0))
        print("sensor geometry from mne layout:", xy.shape, flush=True)
        return xy
    except Exception as e:
        print("mne layout unavailable, using a learned grid:", e, flush=True)
        g = int(np.ceil(np.sqrt(len(CHANNEL_NAMES))))
        xy = np.stack(np.meshgrid(np.linspace(0,1,g), np.linspace(0,1,g)), -1)
        return xy.reshape(-1, 2)[:len(CHANNEL_NAMES)].astype(np.float32)
XY = sensor_xy()


# ------------------------------------------------------------------ data
IDXF = sorted(glob.glob("/kaggle/input/**/index_full.parquet", recursive=True))
MEGF = glob.glob("/kaggle/input/**/meg_*.npy", recursive=True)
assert IDXF, "index_full.parquet not found (run pnpl-reindex first)"
idx = pd.concat([pd.read_parquet(f) for f in IDXF], ignore_index=True)
loc = {os.path.basename(p): p for p in MEGF}
idx = idx[idx.file.isin(loc)].reset_index(drop=True)
idx = idx.sort_values(["file", "onset"]).reset_index(drop=True)
print(f"words={len(idx):,} in-vocab={int((idx.label>=0).sum()):,} files={idx.file.nunique()}",
      flush=True)

# EXP040: optionally keep every aligned word in the supervised fine-tuning
# stream and use its occurrence-level contextual-T5 vector as the semantic
# target.  The default remains byte-for-byte equivalent to the historical
# top-50-only recipe.
FULL_VOCAB_T5 = os.environ.get("FULL_VOCAB_T5", "0") == "1"
FULL_T5_DIR = os.environ.get("FULL_T5_DIR", "/kaggle/input/ctxtext")
FULL_T5_IV_FRACTION = float(os.environ.get("FULL_T5_IV_FRACTION", "0.5"))
assert 0.0 < FULL_T5_IV_FRACTION < 1.0

# Exact word identity is used only to remove false negatives when the same word
# occurs twice in a D-SigLIP batch.  It is deliberately independent of the
# 50-class integer label used by the competition heads.
_word_key = (idx["word"].fillna("").astype(str).str.lower()
             .str.replace("’", "'", regex=False))
idx["word_type"] = pd.factorize(_word_key, sort=True)[0].astype(np.int64)
idx["teacher_pos"] = idx.groupby("file", sort=False).cumcount().astype(np.int64)

T5_OCC_LOC = {}
_T5_OCC_CACHE = {}
if FULL_VOCAB_T5:
    _teacher_files = glob.glob(f"{FULL_T5_DIR}/txt_*.npy")
    T5_OCC_LOC = {os.path.basename(p)[4:-4]: p for p in _teacher_files}
    _missing = []
    for _f, _d in idx.groupby("file", sort=False):
        _stem = _f[4:-4]
        _path = T5_OCC_LOC.get(_stem)
        if _path is None:
            _missing.append(_f)
            continue
        _shape = np.load(_path, mmap_mode="r").shape
        assert _shape == (len(_d), 1024), (_f, _shape, (len(_d), 1024))
    assert not _missing, f"missing contextual-T5 shards: {_missing[:8]}"
    print(
        f"FULL_VOCAB_T5=1 teacher_dir={FULL_T5_DIR} "
        f"shards={len(T5_OCC_LOC)} types={idx.word_type.nunique():,} "
        f"iv_fraction={FULL_T5_IV_FRACTION:.2f}",
        flush=True,
    )

def t5_occurrence(f):
    stem = f[4:-4]
    if stem not in _T5_OCC_CACHE:
        _T5_OCC_CACHE[stem] = np.load(T5_OCC_LOC[stem], mmap_mode="r")
    return _T5_OCC_CACHE[stem]

_MM = {}
def mm(f):
    if f not in _MM: _MM[f] = np.load(loc[f], mmap_mode="r")
    return _MM[f]

ok = (idx["onset"] - PRE >= 0) & (idx["onset"] + POST <= idx["n_times"])
is_val   = (idx.task=="Sherlock1") & (idx.session==11)
is_test  = (idx.task=="Sherlock1") & (idx.session==12)
is_cross = idx.task.isin(["TIMIT","MOCHATIMIT"])
idx["split"] = np.where(is_val,"val",np.where(is_test,"test",
                 np.where(is_cross,"cross","train")))
idx.loc[~ok, "split"] = "drop"

# DECISION D001: with FOLD_SPLITS=1 the held-out sessions and corpora go back
# into training (+68,313 words). Offline metrics did not rank models, so the
# data they cost was not buying anything.
#
# But the training loop below saves a checkpoint only when the validation
# metric improves. Folding every split in leaves that loop with an EMPTY
# validation loader -- it would score nothing and save nothing, i.e. burn a
# ~2.6 h run for no output. So we carve back a small COLLAPSE DETECTOR: a fixed
# slice used ONLY to check the model has not degenerated to a constant ranking,
# never to select a checkpoint. Under FOLD_SPLITS the checkpoint is the FINAL
# epoch, per the fixed-schedule decision.
FOLD_SPLITS = os.environ.get("FOLD_SPLITS","0")=="1"
DETECT_N    = int(os.environ.get("DETECT_N", 400))
if FOLD_SPLITS:
    held = idx.index[idx.split.isin(["val","test","cross"])].to_numpy()
    idx.loc[held, "split"] = "train"
    vpos = idx.index[is_val & ok].to_numpy()          # contiguous tail of val
    det  = vpos[-DETECT_N:] if len(vpos) >= DETECT_N else vpos
    idx.loc[det, "split"] = "detect"
    print(f"FOLD_SPLITS=1: folded {len(held):,} words into train; "
          f"collapse-detector slice = {len(det)} words (NOT used for selection)",
          flush=True)

# Sequences = contiguous word runs within one recording, matching the holdout's
# structure (consecutive natural speech, median gap 0.21 s, 1-9 words).
MAXLEN = 9
def build_sequences(split, fixed_len=None):
    seqs = []
    for f, d in idx[idx.split == split].groupby("file", sort=False):
        pos = d.index.to_numpy()
        # break runs wherever the split mask skipped a word
        brk = np.flatnonzero(np.diff(pos) != 1) + 1
        for run in np.split(pos, brk):
            L = fixed_len or MAXLEN
            for s in range(0, len(run), L):
                chunk = run[s:s+L]
                # Evaluation remains exactly top-50 retrieval.  Only the
                # training stream admits OOV-only natural chunks.
                supervised = (split == "train" and FULL_VOCAB_T5)
                if len(chunk) and (supervised or (idx.label.values[chunk] >= 0).any()):
                    seqs.append(chunk)
    return seqs

TR = build_sequences("train")
if FOLD_SPLITS:
    DET = build_sequences("detect"); VA = TE = CR = DET
else:
    VA, TE, CR = (build_sequences(s) for s in ("val","test","cross"))
print(f"sequences: train={len(TR):,} val={len(VA)} test={len(TE)} cross={len(CR)}",
      flush=True)

class SeqDS(torch.utils.data.Dataset):
    def __init__(self, seqs, train):
        self.seqs, self.train = seqs, train
    def __len__(self): return len(self.seqs)
    def __getitem__(self, k):
        run = self.seqs[k]
        if self.train and len(run) > 1:
            # random contiguous crop of length 1..len(run): teaches the model to
            # work with any amount of context, including the 92 isolated holdout
            # words which arrive as length-1 sequences.
            L = np.random.randint(1, len(run)+1)
            s = np.random.randint(0, len(run)-L+1)
            run = run[s:s+L]
        X = np.zeros((MAXLEN, 306, WIN//DEC), dtype=np.float32)
        y = np.full(MAXLEN, -1, dtype=np.int64)
        pm = np.zeros(MAXLEN, dtype=bool)
        teacher = np.zeros((MAXLEN, 1024), dtype=np.float32)
        word_type = np.full(MAXLEN, -1, dtype=np.int64)
        for j, i in enumerate(run[:MAXLEN]):
            o = int(idx["onset"].values[i])
            if self.train:
                o = int(np.clip(o + np.random.randint(-6,7), PRE,
                                int(idx["n_times"].values[i]) - POST))
            w = np.asarray(mm(idx.file.values[i])[:, o-PRE:o+POST], dtype=np.float32)
            X[j] = w.reshape(306, WIN//DEC, DEC).mean(-1)
            y[j] = idx.label.values[i]; pm[j] = True
            if FULL_VOCAB_T5:
                pos = int(idx.teacher_pos.values[i])
                teacher[j] = np.asarray(
                    t5_occurrence(idx.file.values[i])[pos], dtype=np.float32)
                word_type[j] = idx.word_type.values[i]

        if self.train:
            # Existing onset jitter above is already +/-24 ms.  Add the two
            # augmentations that survive the model's per-window InstanceNorm.
            # Amplitude scaling and per-channel z-scoring would be algebraic
            # no-ops before that layer, so they are intentionally not faked.
            sensor_p = float(os.environ.get("SENSOR_DROPOUT", "0"))
            if sensor_p > 0:
                assert sensor_p < 0.5
                dropped = np.random.random(306) < sensor_p
                X[:, dropped, :] = 0.0
            mask_p = float(os.environ.get("TIME_MASK_PROB", "0"))
            mask_width = int(os.environ.get("TIME_MASK_WIDTH", "6"))
            assert 0 <= mask_p <= 1 and 0 <= mask_width <= 20
            if mask_width and mask_p > 0:
                # Avoid the onset neighbourhood (sample 31 after decimation).
                starts = np.concatenate([
                    np.arange(0, max(1, 25-mask_width+1)),
                    np.arange(45, WIN//DEC-mask_width+1),
                ])
                for j in np.flatnonzero(pm):
                    if np.random.random() < mask_p:
                        s = int(np.random.choice(starts))
                        X[j, :, s:s+mask_width] = 0.0

        base = (torch.from_numpy(X), torch.from_numpy(y), torch.from_numpy(pm))
        if FULL_VOCAB_T5:
            return (*base, torch.from_numpy(teacher), torch.from_numpy(word_type))
        return base

# ------------------------------------------------------------------ targets
from pnpl.competition.submission import PRIMARY_VOCAB
VOCAB = [w.replace("’", "'") for w in PRIMARY_VOCAB]
PHON = torch.as_tensor(phoneme_matrix(VOCAB)).to(DEV)

T5_MODEL_ID = os.environ.get("T5_MODEL_ID", "t5-large")
T5_REVISION = os.environ.get("T5_REVISION", "")
STRICT_T5_TARGET = os.environ.get("STRICT_T5_TARGET", "0") == "1"

def t5_embeddings(words):
    from transformers import AutoTokenizer, T5EncoderModel
    pinned = {"revision": T5_REVISION} if T5_REVISION else {}
    tok = AutoTokenizer.from_pretrained(T5_MODEL_ID, **pinned)
    mdl = T5EncoderModel.from_pretrained(T5_MODEL_ID, **pinned).eval()
    out = []
    with torch.no_grad():
        for w in words:
            h = mdl(**tok(w, return_tensors="pt"), output_hidden_states=True).hidden_states
            out.append(h[len(h)//2][0].mean(0).numpy())
    del mdl
    return np.stack(out).astype(np.float32)
try:
    WEMB = t5_embeddings(VOCAB)
    print(
        f"t5: {WEMB.shape} model={T5_MODEL_ID} "
        f"revision={T5_REVISION or 'UNPINNED'}",
        flush=True,
    )
except Exception as e:
    if STRICT_T5_TARGET:
        raise RuntimeError("required pinned T5 semantic target load failed") from e
    print("t5 failed:", e, flush=True); WEMB = np.eye(V,1024,dtype=np.float32)

# class weights from the training words only
lab = idx.loc[idx.split=="train","label"].values
lab = lab[lab>=0]
cnt = np.bincount(lab, minlength=V).astype(float); cnt[cnt==0]=0.5
CE_W = torch.as_tensor((1/np.sqrt(cnt))/(1/np.sqrt(cnt)).mean(),
                       dtype=torch.float, device=DEV)
NORM = {"ce":4.345, "sem":0.201, "ph":1.017}
LAM  = {
    "ce": float(os.environ.get("LAMBDA_WORD", "1.0")),
    "sem": float(os.environ.get("LAMBDA_T5", "0.25")),
    "ph": float(os.environ.get("LAMBDA_PHON", "0.25")),
}

# EXP043: optional metric-aligned pressure at the top-10 decision boundary.
# This is disabled by default, so historical runs and active baked Modal jobs
# retain exactly their original objective.  For 50 classes, the true class is
# in the top 10 iff it beats the tenth-highest negative.  The piecewise-smooth
# topk boundary sends gradient only through the negative currently defining the
# competition cutoff instead of spending all capacity on rank 1.
LAMBDA_TOP10 = float(os.environ.get("LAMBDA_TOP10", "0.0"))
TOP10_MARGIN = float(os.environ.get("TOP10_MARGIN", "0.0"))
assert LAMBDA_TOP10 >= 0 and TOP10_MARGIN >= 0


def topk_boundary_loss(logits, labels, class_weights, k=10, margin=0.0):
    assert logits.ndim == 2 and labels.ndim == 1
    assert len(logits) == len(labels) and 0 < k < logits.shape[1]
    logits = logits.float()
    labels = labels.long()
    true = logits.gather(1, labels[:, None]).squeeze(1)
    negatives = logits.scatter(
        1, labels[:, None], torch.full_like(labels[:, None], -torch.inf,
                                            dtype=logits.dtype)
    )
    boundary = negatives.topk(k, dim=1).values[:, -1]
    per_row = F.softplus(boundary - true + float(margin))
    weights = class_weights[labels]
    return (per_row * weights).sum() / weights.sum().clamp_min(1e-8)

# Optional EXP039 training-only target.  The prototypes are fixed class-level
# audio summaries, never occurrence-level targets and never inference inputs.
# Keeping the projection outside ContextTransformer preserves the exact model
# state-dict contract consumed by infer_big.py.
AUDIO_PROTO_PATH = os.environ.get("AUDIO_PROTO_PATH", "")
LAMBDA_AUDIO = float(os.environ.get("LAMBDA_AUDIO", "0.0"))
NORM_AUDIO = float(os.environ.get("NORM_AUDIO", "1.0"))
AUDIO_PROTO = None
AUDIO_PROTO_SHA256 = ""
if AUDIO_PROTO_PATH:
    with open(AUDIO_PROTO_PATH, "rb") as _handle:
        AUDIO_PROTO_SHA256 = hashlib.sha256(_handle.read()).hexdigest()
    _audio_np = np.load(AUDIO_PROTO_PATH, allow_pickle=False).astype(np.float32)
    assert _audio_np.shape == (V, 768), (
        f"audio prototypes must be {(V, 768)}, got {_audio_np.shape}")
    assert np.isfinite(_audio_np).all(), "audio prototypes contain non-finite values"
    _audio_norm = np.linalg.norm(_audio_np, axis=1)
    assert np.allclose(_audio_norm, 1.0, atol=2e-4), (
        "audio prototypes must be row-normalized", _audio_norm.min(), _audio_norm.max())
    AUDIO_PROTO = torch.as_tensor(_audio_np, dtype=torch.float, device=DEV)
elif LAMBDA_AUDIO != 0:
    raise RuntimeError("LAMBDA_AUDIO is nonzero but AUDIO_PROTO_PATH is empty")
assert NORM_AUDIO > 0
print(
    f"loss weights: word={LAM['ce']} t5={LAM['sem']} phon={LAM['ph']} "
    f"top10={LAMBDA_TOP10} top10_margin={TOP10_MARGIN} "
    f"audio={LAMBDA_AUDIO} audio_proto={AUDIO_PROTO_PATH or 'NONE'} "
    f"audio_sha256={AUDIO_PROTO_SHA256 or 'NONE'}",
    flush=True,
)

def bacc_at_k(y,S,k=10):
    t=np.argsort(-S,1)[:,:k]; h=(t==y[:,None]).any(1)
    return float(np.mean([h[y==c].mean() for c in range(V) if (y==c).sum()]))

# Cap the training epoch so it is comparable to every other experiment
# (~80k word-windows). Without this an epoch is the FULL set -- about 777k
# windows, ~10x everything else, which is what made the first run 8.7 h.
SEQ_PER_EPOCH = int(os.environ.get("SEQ_PER_EPOCH", 9000))

PAIR_SAMPLING_SEED_TEXT = os.environ.get("PAIR_SAMPLING_SEED", "")
PAIR_SAMPLING_SEED = (
    int(PAIR_SAMPLING_SEED_TEXT) if PAIR_SAMPLING_SEED_TEXT else None
)
SAMPLER_GENERATOR = None
TRAIN_WORKER_GENERATOR = None

def _seed_train_worker(worker_id):
    # torch derives each worker's seed deterministically from the DataLoader
    # generator. NumPy drives SeqDS crops and onset jitter, so seed it from the
    # same source. With persistent_workers=False, saving both generator states
    # at epoch boundaries also makes preemption/resume reproducible.
    del worker_id
    np.random.seed(torch.initial_seed() % (2**32))

def loaders():
    global SAMPLER_GENERATOR, TRAIN_WORKER_GENERATOR
    train_ds = SeqDS(TR, True)
    deterministic = PAIR_SAMPLING_SEED is not None
    if deterministic:
        SAMPLER_GENERATOR = torch.Generator().manual_seed(PAIR_SAMPLING_SEED)
        TRAIN_WORKER_GENERATOR = torch.Generator().manual_seed(
            PAIR_SAMPLING_SEED + 1
        )
    tr_sampler = torch.utils.data.RandomSampler(
        train_ds, replacement=True,
        num_samples=min(len(TR), SEQ_PER_EPOCH),
        generator=SAMPLER_GENERATOR)
    dtr = torch.utils.data.DataLoader(train_ds, batch_size=24,
        sampler=tr_sampler, num_workers=4, pin_memory=True, drop_last=True,
        persistent_workers=not deterministic,
        worker_init_fn=_seed_train_worker if deterministic else None,
        generator=TRAIN_WORKER_GENERATOR)
    mk=lambda s,bs: torch.utils.data.DataLoader(SeqDS(s,False),batch_size=bs,
        shuffle=False,num_workers=4,pin_memory=True)
    return dtr, mk(VA,32), mk(TE,32), mk(CR,32)
dl_tr, dl_va, dl_te, dl_cr = loaders()
print(
    f"paired sampling: "
    f"{PAIR_SAMPLING_SEED if PAIR_SAMPLING_SEED is not None else 'disabled'}",
    flush=True,
)

# Architecture variant is driven by env vars so one script covers every arm.
ENC_KW = dict(use_se=os.environ.get("USE_SE","0")=="1",
              use_multiscale=os.environ.get("USE_MS","0")=="1",
              n_conformer=int(os.environ.get("N_CONF","0")))
print("encoder config:", ENC_KW, flush=True)

def build(with_ctx, n_layers=8):
    enc = BrainEncoder(XY, n_classes=V, emb_dim=WEMB.shape[1],
                       phon_dim=PHON.shape[1], **ENC_KW)
    # WARM_CKPT lets us swap the pretrained encoder without touching anything
    # else, so a run is directly comparable to the 0.47892 baseline.
    _w = os.environ.get("WARM_CKPT", "")
    ck = ([_w] if _w and os.path.exists(_w)
          else glob.glob("/kaggle/input/**/E_ce_sem_phon.pt", recursive=True))
    global WARM
    if ck:
        # strict=False silently accepts a checkpoint that matches NOTHING, and
        # the old code printed "warm-started" anyway. That failure mode -- a
        # random encoder trained at the fine-tuning LR -- produced div=1 and
        # chance-level results across four runs before it was noticed. Count
        # the tensors that actually land and refuse to continue on zero.
        _sd = torch.load(ck[0], map_location="cpu")
        _own = enc.state_dict()
        _hit = [k for k,v in _sd.items()
                if k in _own and tuple(_own[k].shape)==tuple(v.shape)]
        _absent = [k for k in _sd if k not in _own]
        _shape  = [k for k in _sd if k in _own and tuple(_own[k].shape)!=tuple(_sd[k].shape)]
        enc.load_state_dict(_sd, strict=False)
        print(f"warm-started encoder from {ck[0]}: {len(_hit)}/{len(_own)} tensors "
              f"loaded ({len(_absent)} absent from model, {len(_shape)} shape-mismatched)",
              flush=True)
        assert len(_hit) > 0, (
            f"WARM-START NO-OP: {ck[0]} matched 0 of {len(_own)} encoder tensors")
        WARM = True
    else:
        WARM = False
        print("!! NO warm-start checkpoint found -- encoder trains from scratch, "
              "so lr_enc must NOT stay at the fine-tuning value", flush=True)
    if not with_ctx:
        return enc.to(DEV)
    return ContextTransformer(enc, dim=768, n_layers=n_layers, heads=8,
                              n_classes=V, emb_dim=WEMB.shape[1],
                              phon_dim=PHON.shape[1]).to(DEV)

def fwd(model, X, pm, with_ctx, return_hidden=False):
    if with_ctx:
        # Spell out ContextTransformer.forward so an auxiliary training-only
        # head can consume the word-local encoder representation without adding
        # parameters to the inference model or its checkpoint.  The ordinary
        # heads still consume the post-context representation exactly as before.
        word_h = model.encode_words(X)
        h = word_h
        for block in model.blocks:
            h = block(h, pm)
        h = model.norm(h)
        out = (model.proj(h), model.cls(h), model.phon(h))
        auxiliary_h = word_h
    else:
        B,L = X.shape[:2]
        auxiliary_h = model.latent(X.reshape(B*L,*X.shape[2:])).view(B,L,-1)
        out = (model.proj(auxiliary_h), model.cls(auxiliary_h), model.phon(auxiliary_h))
    return (*out, auxiliary_h) if return_hidden else out

def predict(model, dl, with_ctx):
    model.eval(); P=[];Y=[]
    with torch.no_grad():
        for batch in dl:
            X,y,pm = batch[:3]
            X,pm = X.to(DEV,non_blocking=True), pm.to(DEV,non_blocking=True)
            with torch.amp.autocast(DEV, enabled=(DEV=="cuda")):
                _,log,_ = fwd(model,X,pm,with_ctx)
            m = (y>=0).numpy() & pm.cpu().numpy()
            P.append(torch.softmax(log.float(),-1).cpu().numpy()[m]); Y.append(y.numpy()[m])
    return np.concatenate(P), np.concatenate(Y)

WARM = None
RESUME_PATH = os.environ.get("RESUME_PATH", "")
BEST_PATH = os.environ.get("BEST_PATH", "")
RESUME_RUN_ID = os.environ.get("RESUME_RUN_ID", "")

def atomic_torch_save(obj, path):
    """Write a complete checkpoint before atomically replacing its name."""
    tmp = path + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)

def train(tag, with_ctx, epochs, lr_enc=2e-5, lr_ctx=2e-4):
    sd=int(os.environ.get("SEED",0)); torch.manual_seed(sd); np.random.seed(sd)
    model = build(with_ctx)
    audio_head = (nn.Linear(768, AUDIO_PROTO.shape[1]).to(DEV)
                  if AUDIO_PROTO is not None else None)
    crit = (FullVocabularyDSigLIP().to(DEV)
            if FULL_VOCAB_T5 else DSigLIP(WEMB).to(DEV))
    initialization_digest = hashlib.sha256()
    for module_name, module in (
        ("model", model), ("audio_head", audio_head), ("criterion", crit)
    ):
        if module is None:
            continue
        for state_name, value in sorted(module.state_dict().items()):
            initialization_digest.update(f"{module_name}.{state_name}\0".encode())
            initialization_digest.update(
                value.detach().cpu().contiguous().numpy().tobytes()
            )
    print(
        f"   initialization_sha256={initialization_digest.hexdigest()} seed={sd}",
        flush=True,
    )
    ce = nn.CrossEntropyLoss(weight=CE_W, label_smoothing=0.05, ignore_index=-1)
    if not WARM:
        lr_enc = lr_ctx      # from scratch: the encoder needs a real LR
        print(f"   training from scratch -> lr_enc raised to {lr_enc}", flush=True)
    if with_ctx:
        groups=[{"params":model.encoder.parameters(),"lr":lr_enc},
                {"params":[p for n,p in model.named_parameters()
                           if not n.startswith("encoder.")],"lr":lr_ctx}]
    else:
        groups=[{"params":model.parameters(),"lr":lr_ctx}]
    auxiliary_groups = [{"params":crit.parameters(),"lr":lr_ctx}]
    if audio_head is not None:
        auxiliary_groups.append({"params":audio_head.parameters(),"lr":lr_ctx})
    opt=torch.optim.AdamW(groups+auxiliary_groups,
                          weight_decay=5e-2)
    # Clip the inference model and the training-only audio head SEPARATELY.
    # A single shared clip_grad_norm_ would fold ||audio_head grads|| into the
    # norm that rescales the MODEL's gradients, so the lambda=0.05 arm would
    # take smaller model steps than the lambda=0 arm for a reason that is not
    # the audio gradient reaching the encoder. Clipping apart keeps the model's
    # clip factor a function of model gradients only -- which still includes
    # the audio term's legitimate contribution through the encoder.
    clipped_parameters = list(model.parameters())
    clipped_audio_parameters = (list(audio_head.parameters())
                                if audio_head is not None else [])
    sched=torch.optim.lr_scheduler.OneCycleLR(opt,
        max_lr=[g.get("lr",lr_ctx)*4 for g in opt.param_groups],
        total_steps=epochs*len(dl_tr))
    scaler=torch.amp.GradScaler(DEV, enabled=(DEV=="cuda"))
    best=-1; hist=[]; start_ep=0
    resume_meta = dict(
        run_id=RESUME_RUN_ID,
        epochs=epochs,
        steps_per_epoch=len(dl_tr),
        seq_per_epoch=SEQ_PER_EPOCH,
        warm_ckpt=os.environ.get("WARM_CKPT", ""),
        fold_splits=bool(FOLD_SPLITS),
        with_ctx=bool(with_ctx),
        lambda_word=float(LAM["ce"]),
        lambda_t5=float(LAM["sem"]),
        lambda_phon=float(LAM["ph"]),
        lambda_top10=float(LAMBDA_TOP10),
        top10_margin=float(TOP10_MARGIN),
        lambda_audio=float(LAMBDA_AUDIO),
        norm_audio=float(NORM_AUDIO),
        audio_proto_sha256=AUDIO_PROTO_SHA256,
        t5_model_id=T5_MODEL_ID,
        t5_revision=T5_REVISION,
        strict_t5_target=bool(STRICT_T5_TARGET),
        full_vocab_t5=bool(FULL_VOCAB_T5),
        full_t5_dir=FULL_T5_DIR,
        full_t5_iv_fraction=float(FULL_T5_IV_FRACTION),
        sensor_dropout=float(os.environ.get("SENSOR_DROPOUT", "0")),
        time_mask_prob=float(os.environ.get("TIME_MASK_PROB", "0")),
        time_mask_width=int(os.environ.get("TIME_MASK_WIDTH", "6")),
        pair_sampling_seed=PAIR_SAMPLING_SEED,
        source_sha256=os.environ.get("RESUME_SOURCE_SHA256", ""),
    )
    if RESUME_PATH and os.path.exists(RESUME_PATH):
        state = torch.load(RESUME_PATH, map_location="cpu", weights_only=False)
        assert state.get("meta") == resume_meta, (
            "resume checkpoint/config mismatch", state.get("meta"), resume_meta)
        model.load_state_dict(state["model"])
        crit.load_state_dict(state["criterion"])
        if audio_head is not None:
            assert state.get("audio_head") is not None, "resume is missing audio head"
            audio_head.load_state_dict(state["audio_head"])
        else:
            assert state.get("audio_head") is None, "unexpected audio head in resume"
        opt.load_state_dict(state["optimizer"])
        sched.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        start_ep = int(state["completed_epochs"])
        best = float(state["best"]); hist = list(state["history"])
        torch.set_rng_state(state["torch_rng"])
        np.random.set_state(state["numpy_rng"])
        if DEV == "cuda" and state.get("cuda_rng") is not None:
            torch.cuda.set_rng_state_all(state["cuda_rng"])
        if PAIR_SAMPLING_SEED is not None:
            assert state.get("sampler_rng") is not None
            assert state.get("train_worker_rng") is not None
            SAMPLER_GENERATOR.set_state(state["sampler_rng"])
            TRAIN_WORKER_GENERATOR.set_state(state["train_worker_rng"])
        assert 0 < start_ep <= epochs, (start_ep, epochs)
        assert (not BEST_PATH) or os.path.exists(BEST_PATH), \
            f"resume state exists but best model is missing: {BEST_PATH}"
        print(f"resumed {RESUME_RUN_ID} after epoch {start_ep}/{epochs}: "
              f"best={best:.4f}", flush=True)
    for ep in range(start_ep, epochs):
        model.train()
        if audio_head is not None: audio_head.train()
        t0=time.time(); tot=0; component_totals={
            "word":0., "top10":0., "t5":0., "phon":0., "audio":0.
        }
        sampling_digest = hashlib.sha256() if ep == 0 else None
        for batch_number,batch in enumerate(dl_tr):
            X,y,pm = batch[:3]
            teacher = batch[3] if FULL_VOCAB_T5 else None
            word_type = batch[4] if FULL_VOCAB_T5 else None
            if sampling_digest is not None and batch_number < 4:
                # Hash full labels/masks plus a deterministic sparse view of
                # the MEG tensor. This is cheap enough to audit both arms while
                # still detecting different sequence/crop/jitter plans.
                sampling_digest.update(y.numpy().tobytes())
                sampling_digest.update(pm.numpy().tobytes())
                sampling_digest.update(
                    X[:, :, ::37, ::23].contiguous().numpy().tobytes()
                )
            X,y,pm = (X.to(DEV,non_blocking=True), y.to(DEV,non_blocking=True),
                      pm.to(DEV,non_blocking=True))
            if FULL_VOCAB_T5:
                teacher = teacher.to(DEV, non_blocking=True)
                word_type = word_type.to(DEV, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(DEV, enabled=(DEV=="cuda")):
                sem,log,ph,h = fwd(model,X,pm,with_ctx,return_hidden=True)
                m = (y>=0)
                all_words = pm
                word_loss = (ce(log[m], y[m])/NORM["ce"] if m.any()
                             else torch.zeros((), device=DEV))
                loss = LAM["ce"]*word_loss
                top10_loss = torch.zeros((), device=DEV)
                if m.any() and LAMBDA_TOP10 > 0:
                    top10_loss = topk_boundary_loss(
                        log[m], y[m], CE_W, k=10, margin=TOP10_MARGIN)
                    loss = loss + LAMBDA_TOP10*top10_loss
                t5_loss = torch.zeros((), device=DEV)
                phon_loss = torch.zeros((), device=DEV)
                audio_loss = torch.zeros((), device=DEV)
                if FULL_VOCAB_T5 and all_words.any():
                    t5_loss = crit(
                        sem[all_words].float(), teacher[all_words].float(),
                        word_type[all_words], y[all_words], CE_W,
                        FULL_T5_IV_FRACTION,
                    ) / NORM["sem"]
                    loss = loss + LAM["sem"]*t5_loss
                if m.any():
                    if not FULL_VOCAB_T5:
                        t5_loss = crit(sem[m].float(), y[m])/NORM["sem"]
                        loss = loss + LAM["sem"]*t5_loss
                    phon_loss = (1-F.cosine_similarity(
                        ph[m].float(), PHON[y[m]], dim=-1)).mean()/NORM["ph"]
                    loss = loss + LAM["ph"]*phon_loss
                    if audio_head is not None:
                        audio_loss = (1-F.cosine_similarity(
                            audio_head(h[m]).float(), AUDIO_PROTO[y[m]], dim=-1
                        )).mean()/NORM_AUDIO
                        # Compute this in both paired arms, including lambda=0,
                        # so architecture and stochastic execution stay matched.
                        loss = loss + LAMBDA_AUDIO*audio_loss
            scaler.scale(loss).backward(); scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(clipped_parameters,1.0)
            if clipped_audio_parameters:
                nn.utils.clip_grad_norm_(clipped_audio_parameters,1.0)
            scaler.step(opt); scaler.update(); sched.step(); tot+=float(loss.detach())
            component_totals["word"] += float(word_loss.detach())
            component_totals["top10"] += float(top10_loss.detach())
            component_totals["t5"] += float(t5_loss.detach())
            component_totals["phon"] += float(phon_loss.detach())
            component_totals["audio"] += float(audio_loss.detach())
        if sampling_digest is not None:
            print(
                f"  paired_sampling_sha256={sampling_digest.hexdigest()} "
                f"batches={min(4, len(dl_tr))}",
                flush=True,
            )
        Sv,Yv=predict(model,dl_va,with_ctx); vb=bacc_at_k(Yv,Sv)
        if len(CR):
            Sc,Yc=predict(model,dl_cr,with_ctx); cb=bacc_at_k(Yc,Sc)
        else:
            cb = vb        # no held-out corpora present -> fall back to session val
        hist.append(dict(
            epoch=ep+1, loss=tot/len(dl_tr), val=vb, cross=cb,
            word_loss=component_totals["word"]/len(dl_tr),
            top10_loss=component_totals["top10"]/len(dl_tr),
            t5_loss=component_totals["t5"]/len(dl_tr),
            phon_loss=component_totals["phon"]/len(dl_tr),
            audio_loss=component_totals["audio"]/len(dl_tr),
        ))
        print(f"  [{tag}] ep {ep+1:2d} loss={tot/len(dl_tr):.3f} val={vb:.4f} "
              f"cross={cb:.4f} div={len(np.unique(Sv.argmax(1))):2d} "
              f"parts=({component_totals['word']/len(dl_tr):.3f},"
              f"{component_totals['top10']/len(dl_tr):.3f},"
              f"{component_totals['t5']/len(dl_tr):.3f},"
              f"{component_totals['audio']/len(dl_tr):.3f}) "
              f"{time.time()-t0:.0f}s", flush=True)
        saved_best = False
        if FOLD_SPLITS:
            # fixed schedule, no selection: the final epoch IS the model. Save
            # every epoch so a crash at epoch 44 still leaves something usable.
            best = cb
            saved_best = True
            _d = len(np.unique(Sv.argmax(1)))
            if _d <= 3:
                print(f"  !! COLLAPSE DETECTOR: {_d} distinct argmax classes at "
                      f"epoch {ep+1} -- a constant ranking scores exactly 0.20000",
                      flush=True)
        elif cb>best:
            best=cb; saved_best = True
        if saved_best:
            best_path = BEST_PATH or f"/kaggle/working/{tag}.pt"
            atomic_torch_save(model.state_dict(), best_path)
        if RESUME_PATH:
            state = dict(
                meta=resume_meta,
                completed_epochs=ep+1,
                best=best,
                history=hist,
                model=model.state_dict(),
                criterion=crit.state_dict(),
                audio_head=(audio_head.state_dict() if audio_head is not None else None),
                optimizer=opt.state_dict(),
                scheduler=sched.state_dict(),
                scaler=scaler.state_dict(),
                torch_rng=torch.get_rng_state(),
                cuda_rng=(torch.cuda.get_rng_state_all() if DEV == "cuda" else None),
                numpy_rng=np.random.get_state(),
                sampler_rng=(SAMPLER_GENERATOR.get_state()
                             if SAMPLER_GENERATOR is not None else None),
                train_worker_rng=(TRAIN_WORKER_GENERATOR.get_state()
                                  if TRAIN_WORKER_GENERATOR is not None else None),
            )
            atomic_torch_save(state, RESUME_PATH)
            print(f"  __RESUME_COMMIT__ epoch={ep+1} path={RESUME_PATH}",
                  flush=True)
    best_path = BEST_PATH or f"/kaggle/working/{tag}.pt"
    assert os.path.exists(best_path), f"no checkpoint was ever saved for {tag}"
    model.load_state_dict(torch.load(best_path, map_location=DEV))
    St,Yt=predict(model,dl_te,with_ctx)
    return dict(tag=tag,cross=best,test=bacc_at_k(Yt,St),
                div=int(len(np.unique(St.argmax(1)))),history=hist), model

EPOCHS=int(os.environ.get("EPOCHS",18))
RES=[]
ARMS=[("ctx",True)] if os.environ.get("CTX_ONLY","1")=="1" else [("noctx",False),("ctx",True)]
for tag,ctx in ARMS:
    print(f"\n===== {tag}", flush=True)
    r,mdl=train(tag,ctx,EPOCHS); RES.append(r)
    json.dump(RES,open("/kaggle/working/ctx.json","w"),indent=2)
print("\n"+"="*66)
print(f"{'run':20s}{'cross-corpus':>14s}{'test':>10s}{'div':>7s}")
for r in RES: print(f"{r['tag']:20s}{r['cross']:>14.4f}{r['test']:>10.4f}{r['div']:>7d}")
if len(RES)==2:
    print(f"\ncontext Transformer delta: cross {RES[1]['cross']-RES[0]['cross']:+.4f}  "
          f"test {RES[1]['test']-RES[0]['test']:+.4f}")
    print("Both runs share the same encoder init, data, sequences and budget;")
    print("the ONLY difference is whether words see each other.")
print("done")
