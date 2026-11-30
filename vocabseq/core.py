"""Holdout-geometry tooling around the frozen EXP035 encoder.

The Deep holdout's sentence rows are ALL words of short natural sentences (4-9 words;
only in-vocabulary rows are scored), cut from the first word onset to 1 s after the
last word. This module rebuilds that geometry from the labelled recordings so models
can be trained and validated on what the leaderboard actually scores.
(`vocab_runs` belongs to an earlier, refuted vocab-only hypothesis.)
"""
from __future__ import annotations

import functools
import glob
import os
import re
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "LibriBrain100"
WORK = ROOT / "data" / "vocabseq"
HOLDOUT = ROOT / "data" / "holdout" / "COMPETITION_HOLDOUT"
CTX_FOLD = Path(os.environ.get("VOCABSEQ_CTX_FOLD", ROOT.parent / "brain" / "src" / "volume_scripts" / "ctx_fold.py"))
EXP035_CKPT = Path(os.environ.get("VOCABSEQ_EXP035_CKPT", ROOT.parent / "brain" / "out" / "ctx_scratch_p34_ctx.pt"))

VOCAB = ("is,the,a,to,it,i,not,was,we,be,he,that,have,this,they,of,there,and,are,in,but,"
         "will,so,all,my,for,she,were,any,really,at,out,our,am,it's,had,him,an,very,has,"
         "do,can,time,think,good,always,new,people,as,on").split(",")
W2I = {w: i for i, w in enumerate(VOCAB)}
V = 50
SF, SF125 = 250, 125
PRE, POST, DEC = 62, 312, 2          # EXP035 window: -0.496 s .. +2.496 s at 125 Hz, then /2
if os.environ.get("VOCABSEQ_WIN"):   # "pre,post[,dec]" for an encoder trained with WIN_PRE/WIN_POST[/WIN_DEC] ("0,124" = 1 s)
    PRE, POST, DEC = (list(map(int, os.environ["VOCABSEQ_WIN"].split(","))) + [DEC])[:3]
FRAMES = (PRE + POST) // DEC         # 187
EXTRA_END_S = 1.0                    # holdout epochs end 1 s after the last word
SHIFT_S = float(os.environ.get("VOCABSEQ_SHIFT", 0))   # test-time window jitter (s), 0 = exact onsets
HELD_OUT = {("Sherlock1", 11), ("Sherlock1", 12)}   # + TIMIT/MOCHATIMIT: never seen by EXP035
DEVICE = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"


def norm_word(s) -> str:
    return str(s).strip().lower().replace("’", "'")


def exp035_split(task: str, session: int) -> str:
    if task in ("TIMIT", "MOCHATIMIT") or (task, session) in HELD_OUT:
        return "heldout"
    return "train"


def load_events() -> pd.DataFrame:
    """Every spoken word of subject 0, one row per word, cached."""
    out = WORK / "events.parquet"
    if out.exists():
        return pd.read_parquet(out)
    rows = []
    for ev in sorted(glob.glob(str(DATA / "*/derivatives/events/sub-0_*_events.tsv"))):
        m = re.search(r"sub-0_ses-(\d+)_task-(\w+?)_run-(\d+)_events", ev)
        ses, task, run = int(m.group(1)), m.group(2), int(m.group(3))
        h5 = glob.glob(str(DATA / task / "derivatives/serialised" /
                           f"sub-0_ses-{ses}_task-{task}_run-{run}_proc-*_meg.h5"))
        assert len(h5) == 1, (ev, h5)
        e = pd.read_csv(ev, sep="\t", dtype={"segment": str}, low_memory=False)
        e = e[e.kind == "word"].copy()
        e["word"] = e.segment.map(norm_word)
        e["label"] = e.word.map(W2I).fillna(-1).astype(int)
        e["t"] = e.timeds.astype(float)
        e = e.sort_values("t").reset_index(drop=True)
        rows.append(pd.DataFrame({
            "task": task, "session": ses, "run": run, "h5": h5[0],
            "t": e.t.values, "dur": e.duration.astype(float).values,
            "word": e.word.values, "label": e.label.values,
            "sent": e.sentenceidx.fillna(-1).astype(float).values,
            "pos": np.arange(len(e)),
        }))
    df = pd.concat(rows, ignore_index=True)
    df["rec"] = df.task + "_" + df.session.astype(str) + "_" + df.run.astype(str)
    df["split"] = [exp035_split(a, b) for a, b in zip(df.task, df.session)]
    WORK.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)
    return df


def load_recording(h5_path: str) -> np.ndarray:
    """(306, T) float32 at 250 Hz, raw (tesla). Downsampling happens per epoch."""
    with h5py.File(h5_path, "r") as h:
        return h["data"][:].astype(np.float32)


def vocab_runs(ev: pd.DataFrame, max_gap: float = 1.0, max_len: int = 9) -> list[np.ndarray]:
    """Maximal runs of adjacent in-vocabulary words (row indices into `ev`).

    Adjacent = consecutive transcript positions in one recording and sentence with
    onset gap < max_gap. Runs longer than max_len are split, as holdout epochs hold <= 9.
    """
    runs = []
    for _, d in ev.groupby("rec", sort=False):
        idx = d.index.to_numpy()
        lab, sent, t = d.label.to_numpy(), d.sent.to_numpy(), d.t.to_numpy()
        cur: list[int] = []
        for k in range(len(d)):
            join = (lab[k] >= 0 and cur and sent[k] == sent[cur[-1] - idx[0]]
                    and t[k] - t[cur[-1] - idx[0]] < max_gap)
            if lab[k] >= 0 and (not cur or join):
                cur.append(idx[k])
            else:
                if cur:
                    runs.append(np.array(cur))
                cur = [idx[k]] if lab[k] >= 0 else []
        if cur:
            runs.append(np.array(cur))
    out = []
    for r in runs:
        out += [r[s:s + max_len] for s in range(0, len(r), max_len)]
    return out


def sentence_chunks(ev: pd.DataFrame, max_len: int = 9) -> list[tuple[np.ndarray, bool, bool]]:
    """Natural sentences (every word, vocab or not) split into <= max_len chunks.

    This is the true holdout geometry: holdout sentence rows are all words of short
    natural sentences, starting at the sentence's first word. Returns
    (row indices, chunk starts the sentence, chunk ends the sentence).
    """
    out = []
    for _, d in ev[ev.sent >= 0].groupby(["rec", "sent"], sort=False):
        idx = d.index.to_numpy()
        for s in range(0, len(idx), max_len):
            out.append((idx[s:s + max_len], s == 0, s + max_len >= len(idx)))
    return out


def cut_epoch(raw: np.ndarray, t0: float, t_end: float) -> np.ndarray:
    """Holdout-style epoch at 250 Hz: samples [t0, t_end), zero beyond the recording."""
    a, b = int(round(t0 * SF)), int(round(t_end * SF))
    ep = np.zeros((raw.shape[0], b - a), dtype=np.float32)
    lo, hi = max(a, 0), min(b, raw.shape[1])
    ep[:, lo - a:hi - a] = raw[:, lo:hi]
    return ep


def epoch_windows(epoch250: np.ndarray, onsets_s) -> np.ndarray:
    """Exactly infer_big.py / infer_ctx_holdout.py: 250->125 Hz block mean, x1e12,
    [-PRE, +POST) window zero-filled outside the epoch, then /2 block mean."""
    n = epoch250.shape[-1] // 2 * 2
    s = epoch250[:, :n].reshape(306, n // 2, 2).mean(-1) * 1e12
    out = np.zeros((len(onsets_s), 306, PRE + POST), dtype=np.float32)
    for k, o in enumerate(onsets_s):
        c = int(round((float(o) + SHIFT_S) * SF125))
        lo, hi = c - PRE, c + POST
        a, b = max(lo, 0), min(hi, s.shape[-1])
        out[k, :, a - lo:b - lo] = s[:, a:b]
    return out.reshape(len(onsets_s), 306, FRAMES, DEC).mean(-1)


# ------------------------------------------------------------------ EXP035 model
def _exp035_namespace() -> dict:
    """Execute the model-definition part of ctx_fold.py, the exact source that trained EXP035."""
    src = CTX_FOLD.read_text()
    start = src.index("CHANNEL_NAMES = ")
    stop = src.index("# ------------------------------------------------------------------ data")
    ns: dict = {}
    exec("import os, numpy as np, torch, torch.nn as nn, torch.nn.functional as F\n"
         + src[start:stop], ns)
    return ns


class MaskedInstanceNorm(torch.nn.Module):
    """EXP035's per-window InstanceNorm over the real frames only. epoch_windows zero-fills frames outside the
    epoch; those are excluded from the mean/std and output as 0. Identical to the original on fully real windows
    (every EXP035 training window), so the encoder needs no retraining."""

    def __init__(self, clamp: float = 5.0, eps: float = 1e-5):
        super().__init__()
        self.clamp, self.eps = clamp, eps

    def forward(self, x):                                            # (B, C, T)
        v = (x != 0).any(1, keepdim=True).to(x.dtype)                # (B, 1, T): 0 = zero-filled frame
        n = v.sum(-1, keepdim=True).clamp_min(2)
        m = (x * v).sum(-1, keepdim=True) / n
        s = ((((x - m) * v) ** 2).sum(-1, keepdim=True) / (n - 1)).sqrt() + self.eps   # unbiased, as torch.std
        return torch.clamp((x - m) / s, -self.clamp, self.clamp) * v


def load_exp035(device: str = DEVICE):
    """EXP035; with VOCABSEQ_ENC=<fine-tune checkpoint> its encoder weights replace EXP035's.
    VOCABSEQ_MASKNORM=1 swaps in MaskedInstanceNorm (padding-aware normalisation of holdout-geometry windows)."""
    import os
    ns = _exp035_namespace()
    state = torch.load(EXP035_CKPT, map_location="cpu", weights_only=True)
    # encoder size from the checkpoint (ENC_DIM / N_CONF / USE_SE training arms); defaults = EXP035
    kw = dict(dim=state["encoder.stem.0.weight"].shape[0],
              n_conformer=len({k.split(".")[2] for k in state if k.startswith("encoder.conformer.")}),
              use_se=any(k.startswith("encoder.se.") for k in state))
    enc = ns["BrainEncoder"](ns["XY"], n_classes=V, emb_dim=1024, phon_dim=68, **kw)
    model = ns["ContextTransformer"](enc, dim=768, n_layers=8, heads=8, n_classes=V,
                                     emb_dim=1024, phon_dim=68)
    model.load_state_dict(state, strict=True)
    if os.environ.get("VOCABSEQ_ENC"):
        ft = torch.load(os.environ["VOCABSEQ_ENC"], map_location="cpu")
        model.encoder.load_state_dict({k[8:]: v for k, v in ft.items() if k.startswith("encoder.")}, strict=True)
    if os.environ.get("VOCABSEQ_MASKNORM") == "1":
        model.encoder.inorm = MaskedInstanceNorm(model.encoder.inorm.clamp, model.encoder.inorm.eps)
    D = subject_adapter(EXP035_CKPT, SUBJECT)
    if D is not None:                                # EXP060 listener mixing x + D_s x, as in training
        D, latent = D.to(device), model.encoder.latent
        model.encoder.latent = lambda x: latent(x + torch.einsum("ij,bjt->bit", D, x))
    return model.to(device).eval()


SUBJECT = 0   # holdout listener (Broad track: final_brainonly.predict --subject); 0 = Deep, no adapter


@functools.lru_cache
def subject_adapter(ckpt, subject):
    """Listener matrix D_s from an EXP060 SUBJECT_ADAPTER run's resume.pt (next to best.pt), or None.
    Listener codes = 1 + rank of 'sub<N>' in sorted order (ctx_fold_exp035 factorize); unseen subjects 33-39 -> None.
    ponytail: D_s is from the last epoch while best.pt may be earlier; save D with best.pt if that gap matters."""
    rp = Path(ckpt).with_name("resume.pt")
    if not subject or subject > 32 or not rp.exists():
        return None
    sa = torch.load(rp, map_location="cpu", weights_only=False).get("subject_adapter")
    if sa is None:
        return None
    names = sorted(f"sub{i}" for i in range(1, 33))
    return sa["delta"][1 + names.index(f"sub{subject}")].float()


def suffix() -> str:
    """File-name suffix for latents from a swapped-in encoder (VOCABSEQ_SUFFIX)."""
    import os
    return os.environ.get("VOCABSEQ_SUFFIX", "")


@torch.inference_mode()
def encode(model, windows: np.ndarray, batch: int = 256) -> tuple[np.ndarray, np.ndarray]:
    """Per-word encoder latents (N, 768) and the encoder's own 50-way logits."""
    Z, L = [], []
    for s in range(0, len(windows), batch):
        x = torch.from_numpy(windows[s:s + batch]).to(next(model.parameters()).device)
        z = model.encoder.latent(x)
        Z.append(z.float().cpu().numpy())
        L.append(model.encoder.cls(z).float().cpu().numpy())
    return np.concatenate(Z), np.concatenate(L)


@torch.inference_mode()
def context_logits(model, latents: np.ndarray, groups: list[np.ndarray], batch: int = 512) -> np.ndarray:
    """EXP035's own context transformer over precomputed latents; groups = row lists (<=9)."""
    dev = next(model.parameters()).device
    out = np.zeros((len(latents), V), dtype=np.float32)
    for s in range(0, len(groups), batch):
        gs = groups[s:s + batch]
        L = max(len(g) for g in gs)
        h = np.zeros((len(gs), L, latents.shape[1]), dtype=np.float32)
        pm = np.zeros((len(gs), L), dtype=bool)
        for j, g in enumerate(gs):
            h[j, :len(g)] = latents[g]
            pm[j, :len(g)] = True
        x, m = torch.from_numpy(h).to(dev), torch.from_numpy(pm).to(dev)
        for b in model.blocks:
            x = b(x, m)
        lg = model.cls(model.norm(x)).float().cpu().numpy()
        for j, g in enumerate(gs):
            out[g] = lg[j, :len(g)]
    return out


def bacc(scores: np.ndarray, y: np.ndarray, k: int = 10) -> float:
    top = np.argpartition(-scores, k, axis=1)[:, :k]
    hit = (top == y[:, None]).any(1)
    return float(pd.Series(hit).groupby(y).mean().mean())
