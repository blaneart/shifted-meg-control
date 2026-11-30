"""PNPL 2026 Deep -- semantic + phonetic multitask ablation (runs A-E).

Hypothesis under test: MEG carries lexical, semantic AND phonetic information
simultaneously, and forcing one representation to preserve all three
generalises better to unseen linguistic material than any single objective.

  A  semantic only  (D-SigLIP vs t5-large)          <- d'Ascoli style
  B  word CE only                                   <- plain classification
  C  word CE + phonetic
  D  word CE + semantic
  E  word CE + semantic + phonetic

Everything else -- data, encoder, normalisation, splits, budget, seed -- is
identical across runs. Selection and the kill criterion use CROSS-CORPUS
validation (TIMIT+MOCHA held out entirely), never the IID session split,
because session-held-out validation demonstrably failed to predict the
leaderboard on earlier runs.

Kill criterion (user-specified): stop if cross-corpus dBAcc@10 < 0.01 for the
multitask runs relative to B.
"""
import os, json, glob, time
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
os.system("pip install -q pnpl mne transformers 2>/dev/null")

CHANNEL_NAMES = ["MEG0111", "MEG0112", "MEG0113", "MEG0121", "MEG0122", "MEG0123", "MEG0131", "MEG0132", "MEG0133", "MEG0141", "MEG0142", "MEG0143", "MEG0211", "MEG0212", "MEG0213", "MEG0221", "MEG0222", "MEG0223", "MEG0231", "MEG0232", "MEG0233", "MEG0241", "MEG0242", "MEG0243", "MEG0311", "MEG0312", "MEG0313", "MEG0321", "MEG0322", "MEG0323", "MEG0331", "MEG0332", "MEG0333", "MEG0341", "MEG0342", "MEG0343", "MEG0411", "MEG0412", "MEG0413", "MEG0421", "MEG0422", "MEG0423", "MEG0431", "MEG0432", "MEG0433", "MEG0441", "MEG0442", "MEG0443", "MEG0511", "MEG0512", "MEG0513", "MEG0521", "MEG0522", "MEG0523", "MEG0531", "MEG0532", "MEG0533", "MEG0541", "MEG0542", "MEG0543", "MEG0611", "MEG0612", "MEG0613", "MEG0621", "MEG0622", "MEG0623", "MEG0631", "MEG0632", "MEG0633", "MEG0641", "MEG0642", "MEG0643", "MEG0711", "MEG0712", "MEG0713", "MEG0721", "MEG0722", "MEG0723", "MEG0731", "MEG0732", "MEG0733", "MEG0741", "MEG0742", "MEG0743", "MEG0811", "MEG0812", "MEG0813", "MEG0821", "MEG0822", "MEG0823", "MEG0911", "MEG0912", "MEG0913", "MEG0921", "MEG0922", "MEG0923", "MEG0931", "MEG0932", "MEG0933", "MEG0941", "MEG0942", "MEG0943", "MEG1011", "MEG1012", "MEG1013", "MEG1021", "MEG1022", "MEG1023", "MEG1031", "MEG1032", "MEG1033", "MEG1041", "MEG1042", "MEG1043", "MEG1111", "MEG1112", "MEG1113", "MEG1121", "MEG1122", "MEG1123", "MEG1131", "MEG1132", "MEG1133", "MEG1141", "MEG1142", "MEG1143", "MEG1211", "MEG1212", "MEG1213", "MEG1221", "MEG1222", "MEG1223", "MEG1231", "MEG1232", "MEG1233", "MEG1241", "MEG1242", "MEG1243", "MEG1311", "MEG1312", "MEG1313", "MEG1321", "MEG1322", "MEG1323", "MEG1331", "MEG1332", "MEG1333", "MEG1341", "MEG1342", "MEG1343", "MEG1411", "MEG1412", "MEG1413", "MEG1421", "MEG1422", "MEG1423", "MEG1431", "MEG1432", "MEG1433", "MEG1441", "MEG1442", "MEG1443", "MEG1511", "MEG1512", "MEG1513", "MEG1521", "MEG1522", "MEG1523", "MEG1531", "MEG1532", "MEG1533", "MEG1541", "MEG1542", "MEG1543", "MEG1611", "MEG1612", "MEG1613", "MEG1621", "MEG1622", "MEG1623", "MEG1631", "MEG1632", "MEG1633", "MEG1641", "MEG1642", "MEG1643", "MEG1711", "MEG1712", "MEG1713", "MEG1721", "MEG1722", "MEG1723", "MEG1731", "MEG1732", "MEG1733", "MEG1741", "MEG1742", "MEG1743", "MEG1811", "MEG1812", "MEG1813", "MEG1821", "MEG1822", "MEG1823", "MEG1831", "MEG1832", "MEG1833", "MEG1841", "MEG1842", "MEG1843", "MEG1911", "MEG1912", "MEG1913", "MEG1921", "MEG1922", "MEG1923", "MEG1931", "MEG1932", "MEG1933", "MEG1941", "MEG1942", "MEG1943", "MEG2011", "MEG2012", "MEG2013", "MEG2021", "MEG2022", "MEG2023", "MEG2031", "MEG2032", "MEG2033", "MEG2041", "MEG2042", "MEG2043", "MEG2111", "MEG2112", "MEG2113", "MEG2121", "MEG2122", "MEG2123", "MEG2131", "MEG2132", "MEG2133", "MEG2141", "MEG2142", "MEG2143", "MEG2211", "MEG2212", "MEG2213", "MEG2221", "MEG2222", "MEG2223", "MEG2231", "MEG2232", "MEG2233", "MEG2241", "MEG2242", "MEG2243", "MEG2311", "MEG2312", "MEG2313", "MEG2321", "MEG2322", "MEG2323", "MEG2331", "MEG2332", "MEG2333", "MEG2341", "MEG2342", "MEG2343", "MEG2411", "MEG2412", "MEG2413", "MEG2421", "MEG2422", "MEG2423", "MEG2431", "MEG2432", "MEG2433", "MEG2441", "MEG2442", "MEG2443", "MEG2511", "MEG2512", "MEG2513", "MEG2521", "MEG2522", "MEG2523", "MEG2531", "MEG2532", "MEG2533", "MEG2541", "MEG2542", "MEG2543", "MEG2611", "MEG2612", "MEG2613", "MEG2621", "MEG2622", "MEG2623", "MEG2631", "MEG2632", "MEG2633", "MEG2641", "MEG2642", "MEG2643"]
CHANNEL_TYPES = ["mag", "grad", "grad", "mag", "grad", "grad", "mag", "grad", "grad", "mag", "grad", "grad", "mag", "grad", "grad", "mag", "grad", "grad", "mag", "grad", "grad", "mag", "grad", "grad", "mag", "grad", "grad", "mag", "grad", "grad", "mag", "grad", "grad", "mag", "grad", "grad", "mag", "grad", "grad", "mag", "grad", "grad", "mag", "grad", "grad", "mag", "grad", "grad", "mag", "grad", "grad", "mag", "grad", "grad", "mag", "grad", "grad", "mag", "grad", "grad", "mag", "grad", "grad", "mag", "grad", "grad", "mag", "grad", "grad", "mag", "grad", "grad", "mag", "grad", "grad", "mag", "grad", "grad", "mag", "grad", "grad", "mag", "grad", "grad", "mag", "grad", "grad", "mag", "grad", "grad", "mag", "grad", "grad", "mag", "grad", "grad", "mag", "grad", "grad", "mag", "grad", "grad", "mag", "grad", "grad", "mag", "grad", "grad", "mag", "grad", "grad", "mag", "grad", "grad", "mag", "grad", "grad", "mag", "grad", "grad", "mag", "grad", "grad", "mag", "grad", "grad", "mag", "grad", "grad", "mag", "grad", "grad", "mag", "grad", "grad", "mag", "grad", "grad", "mag", "grad", "grad", "mag", "grad", "grad", "mag", "grad", "grad", "mag", "grad", "grad", "mag", "grad", "grad", "mag", "grad", "grad", "mag", "grad", "grad", "mag", "grad", "grad", "mag", "grad", "grad", "mag", "grad", "grad", "mag", "grad", "grad", "mag", "grad", "grad", "mag", "grad", "grad", "mag", "grad", "grad", "mag", "grad", "grad", "mag", "grad", "grad", "mag", "grad", "grad", "mag", "grad", "grad", "mag", "grad", "grad", "mag", "grad", "grad", "mag", "grad", "grad", "mag", "grad", "grad", "mag", "grad", "grad", "mag", "grad", "grad", "mag", "grad", "grad", "mag", "grad", "grad", "mag", "grad", "grad", "mag", "grad", "grad", "mag", "grad", "grad", "mag", "grad", "grad", "mag", "grad", "grad", "mag", "grad", "grad", "mag", "grad", "grad", "mag", "grad", "grad", "mag", "grad", "grad", "mag", "grad", "grad", "mag", "grad", "grad", "mag", "grad", "grad", "mag", "grad", "grad", "mag", "grad", "grad", "mag", "grad", "grad", "mag", "grad", "grad", "mag", "grad", "grad", "mag", "grad", "grad", "mag", "grad", "grad", "mag", "grad", "grad", "mag", "grad", "grad", "mag", "grad", "grad", "mag", "grad", "grad", "mag", "grad", "grad", "mag", "grad", "grad", "mag", "grad", "grad", "mag", "grad", "grad", "mag", "grad", "grad", "mag", "grad", "grad", "mag", "grad", "grad"]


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
                 dropout=0.2, n_blocks=6, spatial_ch=270, phon_dim=68):
        super().__init__()
        self.inorm = InstanceNorm()
        self.spatial = SpatialAttention(sensor_xy, spatial_ch, dropout=dropout)
        # Parallel 1x1 path: guarantees direct access to individual sensors even
        # if the geometric attention is unhelpful, so this can never be worse
        # than the plain channel-mixing stem it replaces.
        self.direct = nn.Conv1d(306, spatial_ch, 1)
        self.stem = nn.Sequential(nn.Conv1d(spatial_ch * 2, dim, 1),
                                  nn.BatchNorm1d(dim), nn.GELU())
        self.blocks = nn.Sequential(
            *[ResBlock(dim, 3, d, dropout) for d in (1, 2, 4, 8, 16, 32)[:n_blocks]])
        self.pool = AttnPool(dim, 4)
        self.trunk = nn.Sequential(nn.LayerNorm(dim * 4), nn.Dropout(dropout),
                                   nn.Linear(dim * 4, 768), nn.GELU())
        self.proj = nn.Linear(768, emb_dim)      # semantic head  -> t5 space
        self.cls  = nn.Linear(768, n_classes)    # lexical head   -> 50 logits
        self.phon = nn.Linear(768, phon_dim)     # phonetic head  -> ARPAbet vec
    def forward(self, x):
        x = self.inorm(x)
        h = torch.cat([self.spatial(x), self.direct(x)], dim=1)
        h = self.trunk(self.pool(self.blocks(self.stem(h))))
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



LAMBDA_W, LAMBDA_S, LAMBDA_P = 1.0, 0.25, 0.25
EPOCHS = int(os.environ.get("EPOCHS", 25))
NPER   = int(os.environ.get("NPER", 80000))
BS     = 128
PRE, POST = 62, 312
WIN, DEC = PRE + POST, 2
V = 50
DEV = "cuda" if torch.cuda.is_available() else "cpu"


def bacc_at_k(y, S, k=10):
    top = np.argsort(-S, 1)[:, :k]; hit = (top == y[:, None]).any(1)
    return float(np.mean([hit[y == c].mean() for c in range(V) if (y == c).sum()]))


def confusion_groups(y, S, vocab, groups):
    """Top-1 confusion rate within each hypothesis group."""
    pred = S.argmax(1); out = {}
    for name, words in groups.items():
        ids = [vocab.index(w) for w in words if w in vocab]
        m = np.isin(y, ids)
        if m.sum() == 0: out[name] = None; continue
        # of the group's trials, how often did we predict a DIFFERENT group member
        wrong_in_group = np.isin(pred[m], ids) & (pred[m] != y[m])
        out[name] = float(wrong_in_group.mean())
    return out


GROUPS = {                     # semantically close, phonetically distinct
    "is/was/be": ["is", "was", "be"],
    "this/that": ["this", "that"],
    "i/we/he":   ["i", "we", "he"],
    "do/can/will": ["do", "can", "will"],
}

# ------------------------------------------------ sensor geometry + data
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

# ---------------------------------------------------------------- data
IDX = sorted(glob.glob("/kaggle/input/**/index.parquet", recursive=True))
MEG = glob.glob("/kaggle/input/**/meg_*.npy", recursive=True)
assert IDX and MEG, "prep outputs not found"
idx = pd.concat([pd.read_parquet(f) for f in IDX], ignore_index=True)
loc = {os.path.basename(p): p for p in MEG}
idx = idx[idx.file.isin(loc)].reset_index(drop=True)
_MM = {}
def mm(f):
    if f not in _MM: _MM[f] = np.load(loc[f], mmap_mode="r")
    return _MM[f]

ok = (idx["onset"] - PRE >= 0) & (idx["onset"] + POST <= idx["n_times"])
is_val   = (idx.task == "Sherlock1") & (idx.session == 11)
is_test  = (idx.task == "Sherlock1") & (idx.session == 12)
is_cross = idx.task.isin(["TIMIT", "MOCHATIMIT"])          # held-out corpora
tr_i = idx.index[ok & ~is_val & ~is_test & ~is_cross].to_numpy()
va_i = idx.index[ok & is_val].to_numpy()
te_i = idx.index[ok & is_test].to_numpy()
cr_i = idx.index[ok & is_cross].to_numpy()
print(f"train={len(tr_i):,} val={len(va_i):,} test={len(te_i):,} cross={len(cr_i):,}", flush=True)

class DS(torch.utils.data.Dataset):
    def __init__(self, ids, train): self.ids, self.train = ids, train
    def __len__(self): return len(self.ids)
    def __getitem__(self, k):
        i = self.ids[k]; s = int(idx["onset"][i])
        if self.train:
            s = int(np.clip(s + np.random.randint(-6, 7), PRE,
                            int(idx["n_times"][i]) - POST))
        x = np.asarray(mm(idx.file[i])[:, s-PRE:s+POST], dtype=np.float32)
        x = x.reshape(306, WIN // DEC, DEC).mean(-1)        # -> 62.5 Hz
        return torch.from_numpy(x), int(idx["label"][i])


# ---------------------------------------------------------------- targets
try:
    from pnpl.competition.submission import PRIMARY_VOCAB
    VOCAB = [w.replace("’", "'") for w in PRIMARY_VOCAB]
except Exception:
    VOCAB = [idx.drop_duplicates("label").set_index("label")["word"].to_dict().get(i, f"w{i}")
             for i in range(V)]

PHON = torch.as_tensor(phoneme_matrix(VOCAB)).to(DEV)          # (50, 68)

def t5_embeddings(words):
    from transformers import AutoTokenizer, T5EncoderModel
    tok = AutoTokenizer.from_pretrained("t5-large")
    mdl = T5EncoderModel.from_pretrained("t5-large").eval()
    out = []
    with torch.no_grad():
        for w in words:
            h = mdl(**tok(w, return_tensors="pt"), output_hidden_states=True).hidden_states
            out.append(h[len(h) // 2][0].mean(0).numpy())
    del mdl
    return np.stack(out).astype(np.float32)

try:
    WEMB = t5_embeddings(VOCAB); print("t5 embeddings:", WEMB.shape, flush=True)
except Exception as e:
    print("t5 failed, semantic runs will be skipped:", e, flush=True); WEMB = None
SEM = (F.normalize(torch.as_tensor(WEMB), dim=-1).to(DEV) if WEMB is not None else None)

# ---------------------------------------------------------------- train / eval
labels_tr = idx.loc[tr_i, "label"].to_numpy()
cnt = np.bincount(labels_tr, minlength=V).astype(float); cnt[cnt == 0] = 0.5
wts = (1.0 / np.sqrt(cnt))[labels_tr]
CE_W = torch.as_tensor((1/np.sqrt(cnt))/(1/np.sqrt(cnt)).mean(), dtype=torch.float, device=DEV)

def train_loader(seed=0):
    g = torch.Generator().manual_seed(seed)
    s = torch.utils.data.WeightedRandomSampler(torch.as_tensor(wts, dtype=torch.double),
        num_samples=min(len(tr_i), NPER), replacement=True, generator=g)
    return torch.utils.data.DataLoader(DS(tr_i, True), batch_size=BS, sampler=s,
        num_workers=4, pin_memory=True, drop_last=True, persistent_workers=True)
def loader(ids): return torch.utils.data.DataLoader(DS(ids, False), batch_size=256,
        shuffle=False, num_workers=4, pin_memory=True)
dl_va, dl_te = loader(va_i), loader(te_i)
dl_cr = loader(cr_i) if len(cr_i) else None

def score_of(sem, log, pho, mode):
    if mode == "semantic":
        return F.normalize(sem.float(), dim=-1) @ SEM.T
    return torch.softmax(log.float(), -1)

def predict(enc, dl, mode):
    enc.eval(); P=[]; Y=[]
    with torch.no_grad():
        for xb, yb in dl:
            with torch.amp.autocast(DEV, enabled=(DEV=="cuda")):
                sem, log, pho = enc(xb.to(DEV, non_blocking=True))
            P.append(score_of(sem, log, pho, mode).cpu().numpy()); Y.append(yb.numpy())
    return np.concatenate(P), np.concatenate(Y)

def run(tag, use_ce, use_sem, use_phon, seed=0):
    torch.manual_seed(seed); np.random.seed(seed)
    enc = BrainEncoder(XY, n_classes=V, emb_dim=(WEMB.shape[1] if WEMB is not None else 1024),
                       phon_dim=PHON.shape[1]).to(DEV)
    crit = DSigLIP(WEMB if WEMB is not None else np.eye(V,1024,dtype=np.float32)).to(DEV)
    ce = nn.CrossEntropyLoss(weight=CE_W, label_smoothing=0.05)
    dl = train_loader(seed)
    opt = torch.optim.AdamW(list(enc.parameters())+list(crit.parameters()),
                            lr=1e-4, weight_decay=5e-2)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1.2e-3, total_steps=EPOCHS*len(dl))
    scaler = torch.amp.GradScaler(DEV, enabled=(DEV=="cuda"))
    mode = "semantic" if (use_sem and not use_ce) else "logits"
    best=-1; state=None; hist=[]
    EMA = {'ce':None,'sem':None,'ph':None}; RAW = {'ce':0,'sem':0,'ph':0}
    for ep in range(EPOCHS):
        enc.train(); t0=time.time(); tot=0
        for xb, yb in dl:
            xb, yb = xb.to(DEV, non_blocking=True), yb.to(DEV, non_blocking=True)
            if np.random.rand() < 0.5:
                xb = xb * (torch.rand(xb.size(0),306,1,device=DEV) > 0.1).float()
            if np.random.rand() < 0.5:
                s0 = np.random.randint(0, xb.size(2)-20); xb = xb.clone(); xb[:,:,s0:s0+20]=0
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(DEV, enabled=(DEV=="cuda")):
                sem, log, pho = enc(xb)
                l_ce  = ce(log, yb) if use_ce else None
                l_sem = crit(sem.float(), yb) if use_sem else None
                l_ph  = ((1 - F.cosine_similarity(pho.float(), PHON[yb], dim=-1)).mean()
                         if use_phon else None)
                # The three objectives differ ~20x in raw magnitude (CE ~4.3,
                # D-SigLIP ~0.20, cosine ~1.0). Applying lambdas directly would
                # give the semantic term ~1% of the gradient rather than the
                # intended 25%, so normalise each by an EMA of its own scale
                # first -- then lambda means what it says.
                loss = 0.0
                for key, val, lam in (("ce", l_ce, LAMBDA_W),
                                      ("sem", l_sem, LAMBDA_S if use_ce else 1.0),
                                      ("ph",  l_ph,  LAMBDA_P)):
                    if val is None: continue
                    v = float(val.detach())
                    EMA[key] = v if EMA[key] is None else 0.99*EMA[key] + 0.01*v
                    loss = loss + lam * val / max(EMA[key], 1e-6)
                    RAW[key] = v
            scaler.scale(loss).backward(); scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(list(enc.parameters())+list(crit.parameters()), 1.0)
            scaler.step(opt); scaler.update(); sched.step(); tot += float(loss.detach())
        Sv,Yv = predict(enc, dl_va, mode); vb = bacc_at_k(Yv,Sv)
        if dl_cr is not None:
            Sc,Yc = predict(enc, dl_cr, mode); cb = bacc_at_k(Yc,Sc)
        else: cb = vb
        hist.append(dict(epoch=ep+1, loss=tot/len(dl), val=vb, cross=cb))
        print(f"  [{tag}] ep {ep+1:2d} loss={tot/len(dl):.3f} "
              f"[ce={RAW['ce']:.3f} sem={RAW['sem']:.3f} ph={RAW['ph']:.3f}] "
              f"val={vb:.4f} cross={cb:.4f} div={len(np.unique(Sv.argmax(1))):2d} "
              f"{time.time()-t0:.0f}s", flush=True)
        if cb > best:
            best = cb; state = {k:v.detach().cpu().clone() for k,v in enc.state_dict().items()}
            torch.save(state, f"/kaggle/working/{tag}.pt")
    enc.load_state_dict(state)
    St,Yt = predict(enc, dl_te, mode)
    Sc,Yc = (predict(enc, dl_cr, mode) if dl_cr is not None else (St,Yt))
    return dict(tag=tag, cross=best, test=bacc_at_k(Yt,St),
                div=int(len(np.unique(St.argmax(1)))),
                confusions=confusion_groups(Yc, Sc, VOCAB, GROUPS), history=hist), enc

CONFIGS = [
    ("B_ce",            True,  False, False),
    ("A_semantic",      False, True,  False),
    ("C_ce_phon",       True,  False, True ),
    ("D_ce_sem",        True,  True,  False),
    ("E_ce_sem_phon",   True,  True,  True ),
]
RES=[]
for tag, uce, usem, uph in CONFIGS:
    if usem and WEMB is None: print("skip", tag, "(no t5)"); continue
    print(f"\n===== {tag}  CE={uce} SEM={usem} PHON={uph}", flush=True)
    r,_ = run(tag, uce, usem, uph); RES.append(r)
    json.dump(RES, open("/kaggle/working/multitask.json","w"), indent=2)

print("\n"+"="*78)
print(f"{'run':18s}{'cross-corpus':>14s}{'test':>10s}{'div':>6s}   confusion within group")
base = next((r["cross"] for r in RES if r["tag"]=="B_ce"), None)
for r in RES:
    d = f"{r['cross']-base:+.4f}" if base is not None else "  n/a "
    cf = " ".join(f"{k}={v:.2f}" for k,v in r["confusions"].items() if v is not None)
    print(f"{r['tag']:18s}{r['cross']:>14.4f}{r['test']:>10.4f}{r['div']:>6d}   {cf}")
    print(f"{'':18s}{'  vs B: '+d:>14s}")
print("\nKILL CRITERION: multitask must beat B_ce by >= +0.01 cross-corpus.")
best = max(RES, key=lambda r: r["cross"])
print(f"BEST: {best['tag']} cross={best['cross']:.4f} "
      f"(delta vs B = {best['cross']-base:+.4f})" if base else "")
json.dump(RES, open("/kaggle/working/multitask.json","w"), indent=2)
print("done")
