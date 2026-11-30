# Clean word decoder, second round: results

2026-11-11/12. Read against `PROTOCOL.md`, whose rules were fixed before the runs. All numbers are top-10
balanced accuracy of raw model outputs (no frequency correction, no bigram) unless stated; "shifted" is the same
model on MEG from 30 s later; intervals are 95% from a bootstrap over sentences.

**Sealed test:** 3,897 vocabulary words (Sherlock1 session 12: 1,354; MOCHA 3: 518; TheMoth 29/30: 2,025). It was
scored once, with settings chosen on the development set (5,368 words).

Sources: per-encoder logs `log_*`, per-encoder `latents/<name>/results.json`, training logs on the Modal volume
under `/exp035_runs/c2_*`.

## Q1. Was it trained enough, and is the chosen epoch right?

| Encoder | Dev real | Dev shifted | Test real | Test shifted | Test real − shifted |
|---|---|---|---|---|---|
| 25% of the data, 70 epochs | 0.322 | 0.210 | 0.296 | 0.199 | +0.096 [0.08, 0.12] |
| 50%, 70 epochs | 0.367 | 0.234 | 0.336 | 0.241 | +0.095 [0.07, 0.12] |
| 100%, 70 epochs (chosen epoch 59) | 0.423 | 0.226 | 0.384 | 0.220 | +0.164 [0.14, 0.19] |
| 100%, 70 epochs, last epoch | 0.429 | 0.222 | 0.394 | 0.221 | +0.173 [0.15, 0.20] |
| 100%, 133 epochs (chosen epoch 102) | 0.388 | 0.226 | 0.358 | 0.224 | +0.133 [0.10, 0.16] |

- **Data. Rule: +0.02 or more per doubling means data-limited. Met.** The test score rises by 0.040 from 25% to 50%
  and by 0.048 from 50% to 100%. The curve is not flattening. With less data the best epoch comes earlier (10, 26,
  59) and the model overfits sooner.
- **Schedule. Rule: a gain of at most +0.02 means 70 epochs are enough. Met.** The long schedule is 0.026 lower on
  the test, not higher. One seed each; round one put the seed spread at about 0.02.
- **Epoch. Rule: chosen checkpoint within 0.02 of the last epoch, and the independent curve peaks in the same
  region. Met.** Chosen 0.384, last epoch 0.394. From epoch 50 to 70 both curves are flat within noise (TIMIT/MOCHA
  0.34–0.38, Sherlock 0.39–0.43); the Sherlock curve, which plays no part in the choice, peaks at epoch 52.

By corpus (100% encoder, test): Sherlock 0.458 (shifted 0.226), MOCHA 0.393 (0.201), TheMoth 0.309 (0.193). The
podcast is the hardest: +0.117 [0.08, 0.15] over its shifted control.

**Post-hoc check (2026-11-24, `corpus_fingerprint.py`).** The shifted control is not at chance on pooled test data
because the encoder recognises the corpus even in shifted MEG: 2-fold nearest-centroid corpus accuracy on `Zs`
0.69 / 0.89 / 0.95 for 25 / 50 / 100% (majority 0.52). Shuffling shifted outputs within corpus (200 shuffles) gives
0.212 / 0.224 / 0.221 (±0.01), globally 0.200. So the 100% encoder's 0.220 is this corpus prior, and the 50% run's
0.241 is a high draw (+1.9 sd). Real minus the within-corpus baseline: +0.084 / +0.112 / +0.164, i.e. the flat
25%→50% step in the table is an artefact of the control. Per-corpus numbers have their own floor: `bacc` averages
over present classes, so a constant top-10 guess scores 10/44 = 0.227 on Sherlock (44 classes), 0.208 MOCHA, 0.204 TheMoth.

## Q2. Does a Transformer on top help?

Frozen 100% encoder; Transformer trained from scratch for 6,000 steps (scores flat from step 1,000).

| Model | Test real | Test shifted | Real − shifted | Change vs head | Gap probe r (real / shifted) |
|---|---|---|---|---|---|
| Per-word head | 0.384 | 0.220 | +0.164 | – | 0.29 / 0.17 |
| Transformer, no overlap, with position inputs | 0.427 | 0.245 | +0.182 | +0.018 [−0.01, 0.05] | 0.33 / 0.18 |
| Transformer, no overlap, no position inputs | 0.416 | 0.239 | +0.177 | +0.013 [−0.01, 0.04] | 0.32 / 0.19 |
| Transformer, ordinary training (leaky) | 0.458 | 0.318 | +0.140 | −0.024 [−0.06, 0.01] | 0.72 / 0.68 |

- **Rule: "helps" only if real − shifted grows with an interval that excludes zero. Not met.** The clean
  Transformers raise the real score by 0.03 to 0.04, of which about 0.02 is also there with shifted MEG. The
  brain-dependent gain is +0.01 to +0.02 with intervals that include zero. On dev it was −0.01 to −0.03.
- **The clean Transformers are clean.** Their gap probe equals the per-word head's; the ordinarily trained one
  reads the gaps at 0.72 (0.68 with shifted MEG).

## Q3. Does one second of MEG carry the context of the word?

### T1. Neighbouring words from the target word's vector

| Neighbour | True current word only | + MEG vector | + shifted MEG | MEG adds over the word | Real − shifted |
|---|---|---|---|---|---|
| Previous | 0.668 | 0.691 | 0.639 | +0.023 [−0.00, 0.05] | +0.052 [0.03, 0.08] |
| Next | 0.659 | 0.717 | 0.677 | +0.057 [0.04, 0.08] | +0.040 [0.02, 0.06] |
| Next but one | 0.412 | 0.462 | 0.410 | +0.050 [0.02, 0.08] | +0.052 [0.02, 0.08] |

MEG vector alone: 0.314, 0.285, 0.248 (shifted 0.218, 0.211, 0.218).

**Rule: beats shifted MEG and the word-only baseline. Met for the next two words; for the previous word it beats
shifted MEG and is borderline against the baseline.** The vector of one word carries time-locked information about
its neighbours that does not follow from the word's identity.

### T2. Sentence meaning from the averaged word vectors

Rank of the true sentence among test sentences of the same corpus and length (0.5 = chance).

| Target embedding | Vectors, real | Vectors, shifted | Difference | Word outputs, real | Vectors − outputs |
|---|---|---|---|---|---|
| All words (352 sentences) | 0.547 | 0.512 | +0.035 [0.01, 0.06] | 0.549 | −0.002 [−0.02, 0.02] |
| Content words only (274) | 0.533 | 0.514 | +0.019 [−0.01, 0.05] | 0.531 | +0.002 [−0.02, 0.02] |

**Rule: beats shifted MEG and the same test on the 50-way outputs. Partly met.** The sentence is identified above
the shifted control when all words count; for content words alone the effect seen on dev (+0.076) does not hold
on the test. In no case do the vectors beat the decoder's own word outputs.

### T3. How good would neighbour evidence have to be?

A text model predicts the word from the identities of its two neighbours, each correct with a set probability,
and is added to the MEG head (test head alone: 0.384).

| Neighbours correct | Text model alone | With the MEG head |
|---|---|---|
| 0% | 0.245 | 0.350 |
| 5% | 0.243 | 0.354 |
| 10% | 0.258 | 0.346 |
| 20% | 0.313 | 0.381 |
| 40% | 0.435 | 0.471 |
| 60% | 0.572 | 0.568 |
| 100% | 0.857 | 0.850 |

MEG names a vocabulary word exactly 14.5% of the time, and 39.7% of test words are in the vocabulary, so it gives
the exact identity of about 6% of neighbours. Context starts to pay between 20% and 40%.

**Added 2026-11-12, after the first reading (not in the protocol).** The table above adds the two log-probabilities
with weight 1, which is why the combination sits below the head when the neighbours are unknown. Rerun with a
weight on the text model, chosen on dev per accuracy level from 0, 0.1, 0.25, 0.5, 0.75, 1 and reused on the test
(`log_t3_dev_weighted.txt`, `log_t3_test_weighted.txt`; the weight-1 and text-only numbers reproduce exactly; the
earlier file is `latents/c2_d100/results_before_t3_weight.json`). This is a second look at the sealed test for T3.

| Neighbours correct | Weight (dev) | Dev, with the MEG head (head 0.423) | Test, with the MEG head (head 0.384) |
|---|---|---|---|
| 0% | 0.1 | 0.426 | 0.379 |
| 5% | 0.1 | 0.427 | 0.379 |
| 10% | 0.1 | 0.429 | 0.380 |
| 20% | 0.5 | 0.442 | 0.382 |
| 40% | 1 | 0.500 | 0.471 |
| 60% | 1 | 0.603 | 0.568 |
| 100% | 1 | 0.859 | 0.850 |

The reading does not change. On the test there is no gain up to 20% at any weight (best 0.384) and +0.09 at 40%.
On dev the gain is +0.02 at 20% and +0.08 at 40%. What the test cannot say: it gives the text model hard
identities, while MEG gives graded scores for every word, which carry more than its 6% exact hits.

## Post-hoc: words after a pause (2026-11-24)

Not in the protocol. It uses dev and sealed-test rows and made no choice. Question: do words after a pause decode
better, and is that the brain (release from adaptation) or the sound? Rows: mid-sentence vocabulary words. Hits are
top-10 hit rate of the raw 50-way output (not balanced accuracy). Gain = post-pause (≥150 ms silence before the
word) minus fluent (≤20 ms) hit rate for the same word, weighted by post-pause counts. Intervals: 95% bootstrap
over rows (optimistic; not over sentences).

- **Pooled corpora mislead.** 92–95% of words after a ≥0.3 s pause are Sherlock, and Sherlock decodes best. Any
  pooled post-pause versus fluent comparison is mostly a corpus comparison.
- **Inside Sherlock the gain is real for MEG:** +0.137 [0.06, 0.21] on dev (ses 11; 165 post-pause rows, 23 words)
  and +0.141 [0.07, 0.20] on test (ses 12; 212 rows, 21 words). On MEG shifted by 30 s it is +0.036 / −0.046.
  Post-pause tokens are 13–23% longer than the same word's median.
- **Audio-only control** (`pause_audio_control.py`, log `log_pause_audio_control.txt`). Decode the 50 words from the
  same 1 s window of sound: 32 log-mel bands + energy, averaged into time bins. Ridge on centred one-hot labels,
  trained on one session and tested on the other. The gain depends on how accurate the decoder is, so the audio
  is coarsened to MEG's accuracy (0.65 / 0.64):

| Audio time bins | Audio accuracy dev / test | Audio gain dev / test | MEG minus audio gain dev / test |
|---|---|---|---|
| 20 (near ceiling) | 0.86 / 0.88 | +0.04 / −0.06 | +0.10 / +0.20 |
| 4 | 0.73 / 0.75 | +0.05 / +0.05 | +0.08 / +0.09 |
| 2 (matches MEG) | 0.62 / 0.63 | +0.16 / +0.11 | −0.02 [−0.11, 0.07] / +0.04 [−0.05, 0.12] |
| 1 | 0.50 / 0.51 | +0.22 / +0.06 | −0.08 / +0.08 |

Reading: at matched accuracy, sound alone gains as much after a pause as MEG does. The post-pause advantage is
accounted for by the stimulus (clearer, longer tokens). This gives no evidence for release from adaptation in the
MEG. Limits: coarsening is one way to match accuracy and the audio gain moves with it (+0.06 to +0.22); only about
20 word types per session; one listener. A direct adaptation test would compare against the M100 size of each
word's own response, with this audio control alongside.

## Reading

- The per-word decoder is limited by the amount of data, not by training time or the choice of epoch.
- MEG does carry information about neighbouring words and, weakly, about the sentence. The earlier statement that
  it does not was wrong.
- That information is too imprecise to raise the word score: perfect knowledge of the neighbours would give 0.85,
  but the benefit needs neighbours identified about one time in three, and MEG manages about one in seventeen.
- A sequence model trained without overlap is clean and adds +0.01 to +0.02 of brain-dependent score, which this
  test cannot tell from zero.

## Limits

One listener, one encoder family, one seed per configuration. T1 and T2 are statements about these 768-d vectors.
The T1 step count and the T2 ridge strength were chosen on dev; the Transformer length was fixed in advance. The
T3 combination adds log-probabilities without tuning, which is why it sits below the head when the neighbours are
unknown.

2026-11-28 (paper review recheck): within-corpus shuffle for the last-epoch and 133-epoch encoders: 0.222 / 0.220 (corpus_fingerprint_extra.py; output in reader/step0/review_recheck_2026-11-28/output.txt).
