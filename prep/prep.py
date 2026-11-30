"""PNPL 2026 -- prep shard: download subj0 MEG, decimate 250->125 Hz, store fp16.

Runs on a CPU kernel (no GPU quota burned). Writes:
  meg_<task>_<ses>_<run>.npy   (306, T)  float16, ALREADY SCALED by 1e12
  index.parquet                word-level event table with sample indices
"""
import os, gc, json, glob
import numpy as np, pandas as pd, h5py
from huggingface_hub import hf_hub_download

TASKS = ["Sherlock1", "Sherlock2", "Sherlock3", "Sherlock4", "Sherlock5", "MOCHATIMIT"]
OUT = "/kaggle/working"
SF_IN, SF_OUT = 250, 125
DEC = SF_IN // SF_OUT
CLIP = 30000.0    # fp16 max is 65504
SCALE = 1e12          # raw MEG ~1e-12 T; fp16's smallest subnormal is ~6e-8.
                      # Casting unscaled MEG to fp16 zeroes the entire array.
REPO_OF = {"Sherlock1":"pnpl/LibriBrain","Sherlock2":"pnpl/LibriBrain",
           "Sherlock3":"pnpl/LibriBrain","Sherlock4":"pnpl/LibriBrain",
           "Sherlock5":"pnpl/LibriBrain","Sherlock6":"pnpl/LibriBrain",
           "Sherlock7":"pnpl/LibriBrain","Sherlock8":"pnpl/LibriBrain2",
           "Sherlock9":"pnpl/LibriBrain2","TIMIT":"pnpl/LibriBrain2",
           "MOCHATIMIT":"pnpl/LibriBrain2","TheMoth":"pnpl/LibriBrain2"}
os.system("pip install -q pnpl 2>/dev/null")
from pnpl.competition.submission import PRIMARY_VOCAB
VOCAB = [w.replace("’","'") for w in PRIMARY_VOCAB]
W2I = {w:i for i,w in enumerate(VOCAB)}

import requests
def list_files(repo):
    url=f"https://huggingface.co/api/datasets/{repo}/tree/main?recursive=true"
    files=[];cur=None
    while True:
        r=requests.get(url+(f"&cursor={cur}" if cur else ""),timeout=120); r.raise_for_status()
        files+=r.json()
        link=r.headers.get("Link","")
        if 'rel="next"' not in link: break
        cur=link.split("cursor=")[1].split(">")[0].split("&")[0]
    return files

rows=[]
for task in TASKS:
    repo = REPO_OF[task]
    files = [f["path"] for f in list_files(repo)
             if f["type"]=="file" and f["path"].startswith(task+"/")
             and "sub-0_" in f["path"]]
    h5s = sorted(p for p in files if p.endswith(".h5") and "/serialised/" in p)
    evs = {os.path.basename(p): p for p in files
           if p.endswith("_events.tsv") and "derivatives/events" in p}
    print(f"[{task}] {len(h5s)} h5, {len(evs)} events", flush=True)
    for hp in h5s:
        base = os.path.basename(hp)
        stem = base.split("_proc-")[0]                 # sub-0_ses-N_task-X_run-R
        ev_name = stem + "_events.tsv"
        if ev_name not in evs:
            print("  no events for", base, flush=True); continue
        ses = int(stem.split("_ses-")[1].split("_")[0])
        run = int(stem.split("_run-")[1])
        try:
            lp = hf_hub_download(repo, hp, repo_type="dataset")
            ep = hf_hub_download(repo, evs[ev_name], repo_type="dataset")
        except Exception as e:
            print("  download failed", base, e, flush=True); continue
        with h5py.File(lp,"r") as h:
            n = h["data"].shape[1] // DEC * DEC
            # decimate by block-mean (data is already low-passed at 125 Hz)
            arr = h["data"][:, :n].astype(np.float32)
        arr = arr.reshape(306, n//DEC, DEC).mean(2) * SCALE
        # fp16 has a floor (~6e-8 subnormal) AND a ceiling (65504). Raw MEG at
        # ~1e-12 T underflows without SCALE; a few sessions carry artifact spikes
        # that overflow *with* it. Clip to +-30000 (~1000x a typical channel SD
        # of ~25) so only genuine artifacts are touched, then cast.
        n_big = int((np.abs(arr) > CLIP).sum())
        arr = np.clip(arr, -CLIP, CLIP).astype(np.float16)
        # NB: .std() on a large fp16 array overflows during accumulation --
        # always check in float32, on a subsample to keep it cheap.
        chk = float(arr[:, ::100].astype(np.float32).std())
        assert np.isfinite(chk) and chk > 0, f"{base}: bad array after fp16 cast"
        name = f"meg_{task}_{ses}_{run}.npy"
        np.save(os.path.join(OUT, name), arr)

        e = pd.read_csv(ep, sep="\t", dtype={"segment":str}, low_memory=False)
        e = e[e["kind"]=="word"].copy()
        e["word"] = e["segment"].astype(str).str.strip().str.lower()\
                     .str.replace("’","'", regex=False)
        e = e[e["word"].isin(W2I)]
        e["label"] = e["word"].map(W2I)
        e["onset"] = (e["timeds"].astype(float) * SF_OUT).round().astype(int)
        e["file"] = name; e["task"] = task; e["session"] = ses; e["run"] = run
        e["n_times"] = arr.shape[1]
        rows.append(e[["file","task","session","run","onset","label","word","n_times"]])
        print(f"  {name} {arr.shape} std={chk:.2f} words={len(e)} "
              f"clipped={n_big}", flush=True)
        os.remove(lp); del arr; gc.collect()

idx = pd.concat(rows, ignore_index=True)
idx.to_parquet(os.path.join(OUT,"index.parquet"), index=False)
print("\nTOTAL in-vocab words:", len(idx))
print("files:", idx.file.nunique())
print("disk MB:", sum(os.path.getsize(p) for p in glob.glob(OUT+"/*.npy"))/1e6)
