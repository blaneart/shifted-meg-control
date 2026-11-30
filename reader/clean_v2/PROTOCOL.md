# Clean word decoder, second round: protocol

Written 2026-11-11, before any run of this round. Each question has a test, a control and a rule for reading the
result, fixed here in advance. Results go in `RESULTS.md`.

## Data split (subject 0)

| Set | Recordings | Use |
|---|---|---|
| Train | 153 recordings, 754k words | fitting |
| Dev | TIMIT 12–14 (repeated texts removed), MOCHA 2, Sherlock1 session 11 | choosing the epoch and every setting |
| Sealed test | Sherlock1 session 12, MOCHA 3, TheMoth 29 and 30 | reported numbers only; never used for a choice |

The sealed test has 3,907 vocabulary words (2,025 from TheMoth, a podcast like the competition holdout). No model
of this round trains on it (`EXCLUDE_SEALED=1`). Earlier use: Sherlock1 session 12 was part of the first round's
validation; MOCHA 3 was scored once on 2026-09-30; TheMoth 29/30 was never scored.

Every score is top-10 balanced accuracy over the 50 words. Every score comes with the same model on MEG shifted by
+30 s at identical window positions, and with a 95% interval from a bootstrap over sentences.

## The model under test

One word, one window: 306 sensors, 1 s from the onset. Encoder as in round one (spatial stage, six dilated
convolution blocks, attention pooling, 768-d vector). Losses on the word's own vector only: 50-way word, contextual
T5 embedding, phonemes, 2,000-word head, frame-level phonemes. No operation across words.

## Q1. Was it trained enough, and is the chosen epoch right?

| Run | Data | Schedule |
|---|---|---|
| `c2_d25` | 25% of training recordings (42) | 70 epochs |
| `c2_d50` | 50% (78) | 70 epochs |
| `c2_d100` | 100% (153) | 70 epochs |
| `c2_long` | 100% | 90 epochs + 43 at a lower rate (133) |

Subsets keep every 4th / 2nd recording within each corpus. All runs: seed 61, same number of updates per epoch.

- **Schedule.** `c2_long` against `c2_d100` on the sealed test. If the gain is at most +0.02 (the seed spread seen in
  round one), 70 epochs are enough.
- **Data.** Sealed-test score at 25%, 50%, 100%. If each doubling still adds +0.02 or more, the model is limited by
  data, and more training on the same data will not help.
- **Epoch.** The checkpoint is chosen by the dev score on TIMIT/MOCHA. Checks: (a) the Sherlock dev curve, which
  plays no part in the choice, should peak in the same region; (b) on the sealed test, the chosen checkpoint should
  be within 0.02 of the last-epoch checkpoint or better.

## Q2. Does a Transformer on top help?

Same frozen encoder, sealed test, real and shifted MEG:

1. per-word head (no Transformer);
2. Transformer trained without overlap, from scratch, with word-position inputs;
3. the same without word-position inputs.

Variant 3 has nothing but the neighbours' vectors to add. "Helps" means: real-minus-shifted is larger than for the
per-word head, with an interval that excludes zero. A higher real score with an equally higher shifted score does
not count.

## Q3. Does one second of MEG carry the context of the word?

The claim to test: MEG reflects the surrounding words and the meaning of the sentence. Three direct tests, none of
them through the 50-word score.

- **T1, neighbouring words.** From the vector of word *i*, predict word *i−1*, *i+1* and *i+2* (when they are in
  the vocabulary). Controls: shifted MEG; and a text baseline that predicts the neighbour from the true identity of
  word *i* alone. MEG carries neighbour information if the probe beats both.
- **T2, sentence meaning.** From the word vectors of a sentence, averaged (an average cannot compare windows, so it
  cannot read overlap), predict a text embedding of the whole sentence. Score: rank of the true sentence among test
  sentences with the same number of words. Controls: shifted MEG; and the same prediction from the decoder's 50-way
  word outputs only. MEG carries sentence meaning beyond its word guesses if it beats both.
- **T3, how good would neighbour evidence have to be.** Give the sequence model the true neighbouring words,
  corrupted to a chosen accuracy, and plot the target-word gain against that accuracy. Mark the accuracy the MEG
  actually reaches (from T1).

Reading: if T1 and T2 are positive, the information is there and the sequence models fail to use it; T3 then says
how far the evidence is from useful. If T1 and T2 are at the control level, the information is not in these
vectors, which may be a limit of this encoder and not of MEG.

## What this round cannot show

One listener. One encoder family. A negative on T1 or T2 is a statement about these vectors, not about the brain.
