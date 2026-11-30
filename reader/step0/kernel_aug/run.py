"""Shifted-MEG control for the August per-word model E_ce_sem_phon (Kaggle submission 55794563, EXP005).

Kaggle CPU kernel: runs reader/step0/step0.py in STEP0_HEAD=cls mode with the encoder swapped for the August
BrainEncoder. The model classes are taken from its own training script (brain/kaggle/mt/multitask.py), so the
architecture is the submitted one. Windows are cut as its inference script cut them: [-0.496, +2.496) s around the
onset at 125 Hz, zero outside the sentence epoch, block mean to 62.5 Hz. Output step0_scores_aug_e.npz (logits for
real MEG and MEG shifted by +30, -30, +60, +120 s) is scored by reader/clean_word/score.py.

    python run.py check <multitask.py> <E_ce_sem_phon.pt> <holdout dir> <submitted csv>

rebuilds the submitted probabilities from the checkpoint and fails unless they match the CSV.
"""
import glob
import os
import shutil
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def load(src, ckpt):
    s = open(src).read()
    ns = {"np": np, "torch": torch, "nn": nn, "F": F}
    exec(s[s.index("class InstanceNorm"):s.index("class DSigLIP")], ns)
    enc = ns["BrainEncoder"](np.zeros((306, 2), np.float32), n_classes=50, emb_dim=1024, phon_dim=68)
    enc.load_state_dict(torch.load(ckpt, map_location="cpu"))     # strict: also restores the sensor-geometry buffer
    return enc.eval()


@torch.inference_mode()
def logits(enc, W, batch=256):
    return np.concatenate([enc(torch.from_numpy(W[s:s + batch]))[1].float().numpy() for s in range(0, len(W), batch)])


def check(src, ckpt, holdout, csv):
    """brain/kaggle/infer/infer.py's holdout tensor, this loader's probabilities, the submitted CSV."""
    import pandas as pd
    from pnpl.competition import LibriBrainCompetitionHoldout
    h = LibriBrainCompetitionHoldout(track="deep", data_path=holdout, download=False)
    d = f"{holdout}/COMPETITION_HOLDOUT"
    dec125 = lambda a: a[..., :a.shape[-1] // 2 * 2].reshape(*a.shape[:-1], a.shape[-1] // 2, 2).mean(-1)
    S = dec125(np.load(f"{d}/subj00_holdout01_sentence.npz")["meg"].astype(np.float32)) * 1e12
    Wd = dec125(np.load(f"{d}/subj00_holdout2_word.npz")["meg"].astype(np.float32)) * 1e12
    PRE, POST = 62, 312
    X = np.zeros((len(h.metadata), 306, PRE + POST), np.float32)
    for r, m in enumerate(h.metadata):
        # onset index = start_sample // 2: the rule that reproduces the August CSV (round(onset_s * 125) does not)
        x, c = (S[m["epoch"]], int(m["start_sample"]) // 2) if m["source"] == "sentence" else (Wd[m["epoch"]], 0)
        a, b = max(c - PRE, 0), min(c + POST, x.shape[-1])
        X[r, :, a - c + PRE:b - c + PRE] = x[:, a:b]
    P = torch.softmax(torch.from_numpy(logits(load(src, ckpt), X.reshape(len(X), 306, -1, 2).mean(-1))), -1).numpy()
    sub = pd.read_csv(csv).set_index("index").loc[list(h.indices)].to_numpy()[:, :50]
    top = lambda A: np.sort(np.argsort(-A, 1)[:, :10], 1)
    same = (top(P) == top(sub)).all(1).mean()
    print(f"rows {len(P)} | max |dp| {np.abs(P - sub).max():.2e} | rows with identical top-10 {same:.4f}")
    assert same > 0.99 and np.abs(P - sub).max() < 2e-3    # CSV has 6 decimals and was computed in fp16 on a GPU


if __name__ == "__main__":
    if sys.argv[1:2] == ["check"]:
        check(*sys.argv[2:6])
        sys.exit(0)
    IN, WORK = os.environ.get("STEP0_IN", "/kaggle/input"), os.environ.get("STEP0_WORK", "/kaggle/working")
    find = lambda name: sorted(glob.glob(f"{IN}/**/{name}", recursive=True))
    enc = load(find("multitask.py")[0], find("E_ce_sem_phon.pt")[0])
    step0 = next(p for p in find("step0.py") if "STEP0_FILL" in open(p).read())   # a copy with the cls and fill modes
    src = open(step0).read()
    assert src.count("model = core.load_exp035()") == 1
    src = src.replace("model = core.load_exp035()", "model = None\ncore.encode = AUG_ENCODE")
    aug = lambda model, W: (np.zeros((len(W), 768), np.float32), logits(enc, W))
    # aug_e: zero outside the sentence epoch, as submitted. aug_e_fill: continuous MEG there, as in training; if the
    # padding carried usable timing, the padded run would score higher with real MEG and above chance with shifted MEG.
    for fill, tag in (("0", "aug_e"), ("1", "aug_e_fill")):
        os.environ.update(STEP0_HEAD="cls", STEP0_TAG=tag, STEP0_FILL=fill, STEP0_WIN="62,312", STEP0_SHIFTS="-30,60,120")
        try:
            exec(compile(src, step0, "exec"), {"__name__": "__main__", "__file__": step0, "AUG_ENCODE": aug})
        except SystemExit as e:
            assert not e.code, e.code
    shutil.rmtree(f"{WORK}/pnpl", ignore_errors=True)
    print(sorted(os.listdir(WORK)))
