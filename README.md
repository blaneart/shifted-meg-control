# Shifted-MEG control for sentence-level word decoders

Code and per-row results for the PNPL 2026 workshop write-up *How much of a sentence-level MEG word decoder is
brain? A shifted-signal control applied to a PNPL 2026 entry*.

A sentence-level decoder that reads one window per word can recover the gaps between word onsets from the samples
that neighbouring windows share. The control here measures how much of a trained model's score depends on that. The
model is fixed and only the content of its windows changes:

| Condition | Windows contain | What it keeps |
|---|---|---|
| Real | MEG at the word onsets | everything |
| Shift | MEG from 30 s later, windows at the same relative positions | window overlap, no relation to the words |
| Shift-even | MEG from 30 s later, windows every 0.25 s | neither |
| Zero | zeros | word position and sentence length only |

Real minus Shift is the part that needs brain activity time-locked to the word. Shift minus Shift-even (or minus
Zero) is the part that comes from onset spacing.

## What is here

| Path | What it is |
|---|---|
| `reader/step0/step0.py` | The control for one model: cuts the windows, runs the four conditions and the single-window readout, scores them |
| `reader/step0/kernel/run.py` | Runs `step0.py` for several models and scores them and their mean on the same rows |
| `reader/step0/duration_probe.py` | Gap probe: predicts the gap to the next onset from a model's 50 output scores |
| `reader/step0/make_figure.py` | Builds the paper's figure from the result files |
| `reader/step0/kernel_aug/` | The same control for a per-word model with a different architecture (`multitask.py` is its training script) |
| `reader/clean_word/score.py` | Scores saved single-window outputs, with and without the text bigram |
| `reader/step0/results_*`, `results_v2.json`, `scores_v2.npz` | Result tables, logs and per-row scores for every condition |
| `reader/step0/review_recheck_2026-11-28/` | Post-decoder ensemble scores, frozen-weight and within-corpus gap probes, recording-level bootstrap, word-identity ceiling for the gap probe, recomputed from the saved per-row scores, with their outputs |
| `reader/clean_v2/` | Follow-up round: protocol written before the runs, results, analysis script, logs |
| `reader/clean_v2/corpus_fingerprint*.py` | Post-hoc corpus identification and within-corpus shuffle baseline (Table 3; need the model vectors, not included) |
| `vocabseq/`, `holdout_fusion/`, `final_brainonly/assets/` | The parts of the competition entry the control imports: window cutting, encoder and context-stage loading, bigram tables |
| `prep/prep.py` | Turns LibriBrain recordings into the 125 Hz arrays the control reads |

## Recompute the reported numbers

These need no MEG and no checkpoints, only the per-row scores in this folder. Python 3.12 with `numpy`, `pandas`,
`pyarrow` and `matplotlib`.

```sh
# Tables 1 and 2: rewrites reader/step0/results_step0b/step0b_results.json with identical content
STEP0_IN=. STEP0_WORK=reader/step0/results_step0b python reader/step0/kernel/run.py

# Per-word submission (last row of Table 1)
python reader/clean_word/score.py reader/step0/results_aug aug_e

# Figure
python reader/step0/make_figure.py
```

The gap probe and the 2026-11-28 rechecks also need the word-event table (see below):

```sh
python reader/step0/duration_probe.py <folder with data/vocabseq/events.parquet> reader/step0/results_step0b
EVENTS_ROOT=<same folder> python reader/step0/review_recheck_2026-11-28/recheck.py
```

## Run the control on MEG

Put these under one folder and point `STEP0_IN` at it:

- this code;
- `events.parquet`, the word-event table of subject 0. `vocabseq.core.load_events()` builds it from a local copy of
  LibriBrain;
- one array per recording, `meg_<task>_<session>_<run>.npy`, shape (306, T) at 125 Hz (`prep/prep.py`);
- an encoder checkpoint and its context-stage checkpoint.

```sh
STEP0_IN=<inputs> STEP0_WORK=<output folder> \
STEP0_TAG=w1 STEP0_ENC=w1_best.pt STEP0_CTX=w1_ctx_v1nt_refit.pt STEP0_WIN=0,124 STEP0_SHIFTS=-30,60,120 \
python reader/step0/step0.py
```

`STEP0_WIN` is the window in 125 Hz samples before and after the onset (`0,124` is 1 s, `62,312` is 3 s).
`STEP0_LIMIT=3` keeps three sentences per recording for a quick test. `STEP0_HEAD=cls` saves the encoder's own
per-word output and skips the context stage. `STEP0_FILL=1` keeps continuous MEG outside the sentence epoch in place
of the zero padding (`reader/step0/results_aug_fill/` compares the two for the per-word model). Extra requirements:
`torch`, `h5py`, `mne==1.12.1`.

The checkpoints are not in this folder.

## Using it on another model

The control itself is small: `windows()` and `encode()` in `step0.py` cut the same windows from shifted signal. The
rest of `step0.py` is written against this entry's encoder (`vocabseq.core.encode`) and context stage
(`vocabseq.ctx_train.predict`). `reader/step0/kernel_aug/run.py` shows the smallest change for a different model: it
replaces `core.encode` with another network's forward pass and leaves the rest untouched.

## Not included

- Model checkpoints and MEG recordings.
- Training code for the encoders and context stages.
- The model vectors that `reader/clean_v2/analyze.py` reads (1.3 GB); its logs and result files are included.
- Outputs of the first round of clean models (Appendix C of the write-up).

## Data and licence

- The per-row files hold the word strings of the validation sentences, which come from the LibriBrain dataset
  (Özdogan et al., 2025). The dataset's licence applies to them.
- `holdout_fusion/tables51.pkl` is a Python pickle with word-frequency and bigram tables estimated from subject-0
  training transcripts. Load a pickle only from a source you trust.
- Code: MIT licence (`LICENSE`). It does not cover the LibriBrain-derived data above.
