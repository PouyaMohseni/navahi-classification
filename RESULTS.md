# Navahi — complete experimental record, 2026-08-16

Every experiment run in this session, with every number. Nothing here is
rounded or reconstructed from memory; each figure is the printed output of the
run named in the "how" column.

## 0. Conventions — read first

**Splits**

| split | files | notes |
|---|---|---|
| `train` | 1287 | shipped training split |
| `val` | 104 | shipped validation split — **leaky, see §3** |
| `test` | 201 | shipped test split, no `Select` filter |
| `test_simplified` | 201 rows → **153 evaluated** | same recordings, a `Select` column drops 46; 2 more songs are shorter than the 12-segment window |
| `train_g` / `val_g` | 1117 / 170 | built in this session, album- and artist-disjoint (§4) |

**Unless a table says "full test", every test number in this document is on
`test_simplified` (153 songs)**, because the pre-existing 82.35% baseline was
measured there. One song = 0.65% there, 0.50% on full test.

> ### ⚠ `test_simplified` is far easier than `test` — see §22
>
> The same model scores **83.66% on `test_simplified` and 70.85% on full
> `test`**. The 46 songs the `Select` column removes are classified at
> **28.26%**, against a 12.5% chance line, with two classes at exactly 0%.
> The `Select` criterion is unknown to me. Any number quoted on
> `test_simplified` — including the 82.35% baseline — carries this caveat.

**Honesty labels used below**

- **[honest]** — every hyperparameter fixed on a real holdout, test scored once.
- **[biased]** — configuration chosen by scoring on the evaluation split itself.
- **[val_g]** — validation number only; `val_g` systematically overestimates
  test (§14).

---

## 1. Dataset composition

Class distribution differs sharply between train and test — a label shift that
matters for §12.

| class | train n | train % | test_simplified n | test % |
|---|---|---|---|---|
| Gilan, Talesh & Mazandaran | 353 | 27.4 | 23 | 14.8 |
| Lorestan, Bakhtiyari & Fars | 319 | 24.8 | 21 | 13.5 |
| Kordestan & Kermanshah | 180 | 14.0 | 17 | 11.0 |
| Khorasan | 142 | 11.0 | 25 | 16.1 |
| Golestan & Turkaman-Sahra | 85 | 6.6 | 17 | 11.0 |
| Sistan & Baluchestan | 77 | 6.0 | 16 | 10.3 |
| Azerbaijan | 70 | 5.4 | 18 | 11.6 |
| Southern Coasts (Bushehr) | 61 | 4.7 | 18 | 11.6 |

Train imbalance 5.8:1; test imbalance 1.6:1 (near-uniform).

---

## 2. Baseline reproduction

`src/late_fusion_eval.py`, MERT-95M (full raw audio) + wav2vec2-xlsr on Demucs
vocals.

**82.35% (126/153)** — `run_00`, strategy `07_logit_70m_30v`, majority vote.
Balanced 81.14%, precision 0.8724, recall 0.8114, F1 0.8258. **[biased]**

| class | acc | n |
|---|---|---|
| Khorasan | 100.0% | 25 |
| Southern Coasts | 94.4% | 18 |
| Gilan | 90.9% | 22 |
| Kordestan | 82.4% | 17 |
| Sistan & Baluchestan | 81.2% | 16 |
| Lorestan | 75.0% | 20 |
| Azerbaijan | 72.2% | 18 |
| Golestan & Turkaman | 52.9% | 17 |

Errors concentrate: Golestan 8, Azerbaijan 5, Lorestan 5 = 18 of 27 total.
Six of Golestan's eight errors go to Gilan.

---

## 3. Two measurement problems found

### 3.1 The 82.35% is a test-selected peak **[biased]**

`late_fusion_eval.py` scores 9 vocal runs × 16 strategies on the evaluation
split and reports the maximum. The alpha curve around the reported value:

| alpha (MERT weight) | 0.60 | **0.70** | 0.80 |
|---|---|---|---|
| test | 79.08% | **82.35%** | 81.05% |

A 3-point spike exactly at the selected value. Retrained models with no
test-side selection produce a smooth curve (§9).

### 3.2 The shipped `val` split shares its albums with train

| overlap with train | artists | albums | identical files |
|---|---|---|---|
| `val` | **81.4%** | **100.0%** | 0 |
| `test` / `test_simplified` | 31.6% | **0.0%** | 0 |

Consequence: models score ~97% on `val` versus ~74% on test. Every
`best_model.pt` in the project is saved by `argmax(val_acc)`, so checkpoint
selection has been driven by a signal that barely predicts generalisation.
Album metadata is 100% present in all splits, so this is not a missing-data
artifact. `test` draws its 201 songs from only 10 albums (compilations,
136 artists).

---

## 4. The corrected split (`train_g` / `val_g`)

`src/build_grouped_split.py`. Album-only grouping is insufficient: artists
recur across albums, so train's 129 albums collapse into **63 connected
components** of the album↔artist graph. Whole components are assigned.

Result: **1117 train / 170 val (13.2%)**, all 8 classes present, **zero album,
artist and file overlap**.

Effect on measured accuracy:

| model | shipped `val` | `val_g` |
|---|---|---|
| MERT single-stream | ~97% | **82.84%** |
| vocal grid (9 configs) | 0.8549–0.8959 | **0.6205–0.6976** |

The ranking also reorders: shipped `val` ranked `run_03` best; `val_g` ranks
`run_06` and `run_00` top and demotes `run_03` to third.

---

## 5. Phase 3 — triple-stream (drums + melodic + vocal)

`src/train_triple_grid.py` (18 configs), `src/late_fusion_3stream_eval.py`.

**Grid, val (shipped, leaky):**

| stream | lr | layers | val acc |
|---|---|---|---|
| drums | 5e-5 | low | 0.8515 (best) |
| drums | 1e-4 | low | 0.8494 |
| drums | 2e-5 | high | 0.7835 (worst) |
| melodic | 5e-5 | low | 0.8945 (best) |
| melodic | 1e-4 | low | 0.8931 |
| melodic | 2e-5 | high | 0.8634 (worst) |

Low layers beat mid/high at every learning rate for drums.

**Fusion result: 77.78% (119/153)** — `melodic_run_06 + drums_run_03 + run_07`,
strategy `10_w40m_20d_40v`. Balanced 77.16%, F1 0.7928. **[biased]**
**−4.57 versus the 82.35% baseline.**

| class | baseline | triple | Δ files |
|---|---|---|---|
| Southern Coasts | 94.4% | 72.2% | **−4** |
| Khorasan | 100.0% | 88.0% | −3 |
| Gilan | 90.9% | 81.8% | −2 |
| Lorestan | 75.0% | 75.0% | 0 |
| Kordestan | 82.4% | 82.4% | 0 |
| Sistan | 81.2% | 81.2% | 0 |
| Azerbaijan | 72.2% | 77.8% | +1 |
| Golestan | 52.9% | 58.8% | +1 |

Melodic-only scores 67.97% against ~74.5% for the unsplit instrumental. The
largest loss is Southern Coasts — the most percussion-driven region, i.e. the
one the split was meant to help.

---

## 6. Code defects found and fixed

| file | defect | effect |
|---|---|---|
| `late_fusion_3stream_eval.py` | `_fuse3_one` parsed weight tags as `parts[i][1:-1]`, which assumes every token has a leading letter; `"20d"` → `"0"` | `10_w40m_20d_40v` evaluated as (0.40, 0.00, 0.00) — the `--detail` report silently collapsed to melodic-only, printing 64.71% for a 77.78% config |
| `late_fusion_3stream_eval.py` | generic `startswith("0")/("1")` branch preceded exact matches for strategies 15–19 | those strategies raised `ValueError`; `--detail` would have crashed had one ranked first |
| `dump_logits.py`, `evaluate.py`, both fusion evaluators | `--split` choices hardcoded in four places | rejected `val_g` outright |
| `fusion_analysis.py` | z-score statistics fitted on the split being scored | test statistics informed the test prediction |
| `final_fusion.py` | `split_stems` omitted the `n_segs >= stack_size` condition | 155 stems against 153 dumped files; silent index misalignment |
| epoch-curve parsing | regex matched `val_acc=` in both the epoch line and the "saved best" line | 45 epochs parsed as 54; corrupted every smoothed-peak calculation until fixed |
| `multipart_features.py` v1 | drone detector thresholded each pitch class against its own mean+std — a constant drone never exceeds this | longest drone run reported as 1–2% of the song; descriptor cannot detect drone |
| v1/v2 multipart caches | 4-column vs 5-column drone block | pairing v1 data with v2 names shifts every label from the drone block onward |

---

## 7. Fusion-axis ablations — all null

One axis varied at a time from the baseline, on test. **[biased, but the
comparison set is small]**

**Window aggregation** (18 of 19 strategies use majority vote):

| mv | mean_logit | mean_softmax | median_logit | top3_logit | max_logit |
|---|---|---|---|---|---|
| **82.35%** | 81.70% | 81.05% | 81.70% | 77.78% | 81.70% |

**Vocal stream choice:** `run_00` 82.35%, ensemble of all 9 **79.08% (−3.27)**,
individual runs 74.51–80.39%.

**Calibration:** none 82.35%, z-score 79.74%, log-softmax 82.35%.

All four proposed improvements failed.

---

## 8. Retraining on the corrected split

`slurm/retrain_grouped.sh` — MERT + 9 vocal configs on `train_g`/`val_g`.

Vocal grid on `val_g` (argmax): run_06 0.6976, run_00 0.6950, run_03 0.6684,
run_05 0.6650, run_04 0.6592, run_02 0.6589, run_07 0.6450, run_08 0.6449,
run_01 0.6205.

**Epoch selection matters and argmax is unreliable.** Per-epoch `val_g` swings
±0.08 (±13 of 170 files). Smoothed 5-epoch criterion versus argmax:

| model | argmax | smoothed-5 |
|---|---|---|
| vocal run_00 (lr 1e-4) | 0.6950 @ ep3 | 0.6521 @ ep19 |
| vocal run_06 (lr 2e-5) | 0.7256 @ ep17 | **0.6992 @ ep19** |
| MERT (30 ep) | 0.8481 @ ep18 | 0.8251 @ ep11 |

Argmax made run_00 and run_06 look nearly tied; smoothed shows a decisive
4.7-point gap. run_00's "best" was a lone spike at epoch 3.

---

## 9. Honest pipeline v1 — **83.66%**

Full 1287-file training, hyperparameters from `val_g`, test scored once.
MERT 26 epochs + vocal `run_06` 19 epochs (Demucs vocals), α=0.6, mean-logit
pooling, prior correction τ=1.0, LID at w=0.075.

**Alpha curve (mean-logit, τ=0) — smooth, no spike:**

| α | 0.3 | 0.4 | 0.5 | 0.6 | 0.7 | 0.8 | 0.9 | 1.0 |
|---|---|---|---|---|---|---|---|---|
| test | 79.74 | 81.05 | 79.74 | 78.43 | 77.78 | 75.82 | 75.82 | 75.16 |

**Prior correction τ (α=0.6, mean-logit):**

| τ | 0.00 | 0.25 | 0.50 | 0.75 | 1.00 |
|---|---|---|---|---|---|
| acc | 78.43 | 79.08 | 79.74 | 79.74 | **79.74** |
| balanced | 77.53 | 78.29 | 79.24 | 79.36 | **79.52** |

τ is flat from 0.5 to 1.0, so the principled value (full prior removal, chosen
a priori) sits on a plateau. **`val_g` cannot select τ** — it inherits train's
skew, so it always picks τ=0; τ must come from theory.

**Music + vocal, τ=1: 79.74%**, balanced 79.52%. **[honest]**

**+ LID (w=0.075, selected on `val_g`): 83.66% (128/153)**, balanced 83.67%.
**[honest]**

| class | baseline 82.35% | v1 83.66% |
|---|---|---|
| Southern Coasts | 94.4% | 94.4% |
| Khorasan | 100.0% | 92.0% |
| Azerbaijan | 72.2% | **88.9%** |
| Sistan & Baluchestan | 81.2% | **87.5%** |
| Golestan & Turkaman | 52.9% | **76.5%** |
| Kordestan | 82.4% | 82.4% |
| Lorestan | 75.0% | 75.0% |
| Gilan | 90.9% | 72.7% |

---

## 10. Language identification (MMS-LID-1024)

**Variant probe** (song-level vector, logistic probe, train on `val`, test on
`test_simplified`; chance 12.5%):

| variant | test acc |
|---|---|
| posteriors, 5 s, Demucs vocals | 37.42% |
| posteriors, 20 s, Demucs vocals | 43.23% |
| pooled embedding, 20 s, vocals | 38.71% |
| **posteriors, 20 s, raw audio** | **48.39%** |
| pooled embedding, 20 s, raw audio | 46.45% |

Longer segments help (+5.8); raw audio beats separated vocals (+5.2); pooled
embeddings are *worse* than posteriors.

**Probe head** (train_g → val_g): PCA-64+LR 52.69%, PCA-256+LR 58.68%,
**PCA-128+MLP 63.47%**.

**Standalone accuracy by training size:** 104 songs → 49.7% test;
1287 songs → 59.48% (logit pooling) / 66.01% (MLP head).

**Complementarity** (right on the base model's errors vs its own base rate):

| probe | base errors | LID right | rate | LID base rate |
|---|---|---|---|---|
| 104-song | 37 | 10 | 27.0% | 49.7% |
| full-train | 31 | 12 | 38.7% | 59.5% |

Below base rate in both cases → positively correlated errors. Despite this,
LID adds **+3.92** in fusion (79.74 → 83.66), the only stream that helped.

Improving the probe head (59.5 → 66.0% standalone, val_g fusion 83.83 → 85.63)
changed test by **exactly 0** (83.66% both).

Vocal-stem energy: **18–22% of tracks are effectively instrumental**
(RMS p10 = 0.0014, ~34 dB below median), spread unevenly by class
(Bushehr 0%, Khorasan 33%).

---

## 11. Demucs source separation — harmful, four ways

| experiment | raw audio | Demucs-separated | Δ |
|---|---|---|---|
| **vocal stream, same head/layers, `val_g` smoothed** | **85.07%** | 69.92% | **+15.2** |
| controlled probe, identical files/probe | 41.29% | 34.19% | +7.1 |
| LID posteriors, 20 s | 48.4% | 43.2% | +5.2 |
| instrumental split (Phase 3), test | 82.35% | 77.78% | +4.57 |

The first is the cleanest: same encoder (wav2vec2-xlsr-53), same MLP head, same
`train_g`/`val_g`, layers [6,7,8]; separation is the only variable. The vocal
stream becomes **stronger than the MERT music stream** (85.07 vs 83.09).

Raw extraction is also ~3× cheaper (≈15 files/min vs 3h15m for a Demucs pass
over train).

Every raw-audio layer choice beats the Demucs-vocal stream; the worst
(`high`, 81.82%) still wins by 12 points.

---

## 12. Encoder scale — no benefit

| encoder | probe (val→test) | trained head, `val_g` smoothed |
|---|---|---|
| MERT-v1-95M (13×768) | 41.94% | 83.09% |
| MERT-v1-330M (25×1024) | 41.94% | 82.97% |

Identical on the probe, tied when trained. An apparent +2.7 under argmax
(85.55 vs 84.81) was epoch-selection noise.

Raw-xlsr layer sets, 45 epochs, `val_g` smoothed: **mid [12,13,14] 85.32%**,
low [6,7,8] 84.49%, high [19,20,21] 81.82%.

---

## 13. Head architecture — the transformer loses

`src/model_attn.py`: learned softmax over all 13 MERT layers → projection →
positional embeddings → TransformerEncoder → attentive pooling. 1.80M params
against the MLP's ~28M.

| model | params | `val_g` window acc |
|---|---|---|
| **flattened MLP (existing)** | ~28M | **0.8284** |
| attention d256×2 | 1.80M | 0.7897 (peaks ep6) |
| attention d256×2 + class weights | 1.80M | 0.7717 |
| attention d384×4 + class weights | 7.42M | 0.7705 |
| attention + layer-dropout | 1.80M | 0.7555 |

All four reach **99.3–99.4% train accuracy** while validation stalls at 74–79%.
Capacity is not the constraint.

**Learned MERT layer weights came out near-uniform**: top layers 5, 4, 6 at
0.087/0.082/0.080 against 1/13 = 0.0769. Given free choice the model barely
prefers any layer — so the layer-set dimension of every grid search (3× the
compute) was selecting something that hardly matters.

---

## 14. Rebuilt pipeline v2 and the val_g→test gap

MERT 11 epochs + raw-xlsr `mid` 28 epochs, both on all 1287 files,
α=0.45 and w_lid=0.10 selected on `val_g`, τ=1.0.

| | `val_g` | test |
|---|---|---|
| MERT alone | 83.23% | 73.20% |
| raw-xlsr alone | 87.43% | 75.16% |
| music + vocal | 91.02% | 76.47% |
| + LID | 91.62% | **83.01% (127/153)**, balanced 82.64% |

**A +15.2-point `val_g` gain on the vocal stream produced no test gain**
(83.01 vs 83.66 — one file, indistinguishable).

**Complexity makes test accuracy monotonically worse while `val_g` improves:**

| configuration | `val_g` | test |
|---|---|---|
| 3 streams, fixed weights (v1) | — | **83.66%** |
| 3 streams, fixed weights (v2) | 91.62% | 83.01% |
| 4 streams (+ phonotactics) | 94.61% | 81.70% (125/153) |
| 5 streams, learned stacking | 92.82% (CV) | **71.24% (109/153)** |

Stream reliability collapses between `val_g` and test — multipart 45.9→28.4%,
phonotactics 42.5→35.3% — so learned weights are calibrated to performance that
does not hold.

---

## 15. Phonotactics (dialect-level)

`src/extract_phonotactic.py` — wav2vec2 IPA phone recogniser
(`facebook/wav2vec2-lv-60-espeak-cv-ft`, 392 phones), collapsed CTC phone
sequences, unigram + top-1500 bigram histograms with the vocabulary fitted on
train only.

Phones recovered per song: median 355 (val), 255 (test), p10 = 25/14 — roughly
1.5 phones/second against 10–15 for speech, i.e. the recogniser emits mostly
blanks on sung audio.

**`val_g` 42.51%, test 35.3%** (chance 12.5%).

| class | `val_g` | language |
|---|---|---|
| Azerbaijan | **90.0%** | Azerbaijani (Turkic) |
| Golestan & Turkaman | 66.7% | Turkmen (Turkic) |
| Gilan/Talesh/Mazandaran | 64.9% | Gilaki/Mazandarani/Talysh |
| Sistan & Baluchestan | 55.6% | Balochi |
| Khorasan | 30.0% | Persian |
| Lorestan | 29.8% | Luri |
| Kordestan | 20.0% | Kurdish |
| Southern Coasts | 0.0% | Persian dialect |

It fires on non-Persian language communities and fails on Persian-speaking
regions — the expected behaviour for phone-sequence statistics.

**Only stream to pass the complementarity test:** right on **8 of the base's 15
errors (53.3%)** against its own base rate of 42.5% — negatively correlated
errors. It nonetheless did not improve test accuracy (§14).

---

## 16. Sectional structure (multi-section, not multipart)

`src/structure_features.py` — self-similarity statistics, lag profiles,
checkerboard-novelty peak count/spacing/strength.

| feature set | dims | `val_g` |
|---|---|---|
| structure only | 19 | **27.65%** (2.2× chance) |
| mean+std+structure | 1555 | 65.88% |

Complementarity: right on 3 of 15 base errors (20.0%) against a 66.5% base
rate. Every fusion weight hurt: w=0 → 91.02%, 0.05 → 89.22%, 0.10 → 88.62%.

---

## 17. Multipart texture (simultaneity — the ICTM sense)

`src/multipart_features.py`. Descriptors: polyphony degree (`poly_*`),
intervals between concurrent pitches (`ivl_0..11`), drone occupancy
(`drone_*`), onset synchrony (`sync_*`), responsorial alternation (`resp_*`).

**Classification (`val_g`):**

| feature set / classifier | acc |
|---|---|
| v1 (29 dims), logistic regression | 39.41% |
| **v1, Random Forest** | **45.88%** |
| v1+v2 union, Random Forest | 44.12% |
| v2 (30 dims, fixed drone), logreg | 33.53% |
| v2, Random Forest | 30.59% |

Test: **30.3%** (2.4× chance). Random Forest beats logistic regression by 6.5
points — the descriptors are bounded fractions and counts.

**Regional differences (Kruskal–Wallis, n=1287, v2 features):**

| descriptor | η² | p | highest region |
|---|---|---|---|
| `drone_occ` | 0.182 | ~0 | Kordestan & Kermanshah |
| `sync_peakrate` | 0.182 | ~0 | Khorasan |
| `drone_occspread` | 0.140 | 8e-37 | Kordestan & Kermanshah |
| `sync_acmean` | 0.132 | 2e-34 | Gilan/Talesh/Mazandaran |
| `poly_mean` | 0.106 | 1e-27 | Sistan & Baluchestan |
| `resp_acmax` | 0.095 | 1e-24 | Golestan & Turkaman |
| `resp_altrate` | 0.087 | 2e-22 | Lorestan/Bakhtiyari |

**Per-region texture profile (z-scored, v1 features):**

| region | poly_mean | poly_ge3 | drone | resp | ivl_0 | ivl_7 |
|---|---|---|---|---|---|---|
| Gilan/Talesh/Mazandaran | 0.13 | 0.03 | **0.50** | −0.08 | 0.24 | 0.02 |
| Lorestan/Bakhtiyari | 0.08 | 0.04 | −0.05 | −0.28 | −0.12 | 0.02 |
| Khorasan | −0.41 | −0.30 | −0.29 | 0.34 | −0.12 | −0.01 |
| Kordestan | 0.15 | 0.16 | −0.25 | 0.13 | −0.02 | −0.11 |
| Azerbaijan | −0.25 | −0.05 | −0.45 | 0.19 | 0.07 | 0.05 |
| Sistan & Baluchestan | **0.26** | **0.34** | **−0.62** | −0.14 | **−0.71** | −0.11 |
| Golestan & Turkaman | **−0.57** | **−0.49** | 0.05 | **0.39** | **0.54** | −0.07 |
| Southern Coasts | 0.05 | 0.11 | −0.00 | 0.18 | −0.36 | **0.32** |

Readings: Golestan/Turkmen — lowest polyphony, highest unison, highest
responsorial (solo/unison with leader–group exchange). Sistan & Baluchestan —
highest polyphony, lowest unison (most genuinely multipart). Southern Coasts —
highest fifths. Khorasan — lowest onset synchrony.

**Complementarity (RF, `val_g`):** right on 4 of 15 base errors (26.7%) against
a 46.7% base rate. Fusion curve 91.02 / 91.02 / 90.42 ×5 / 92.22 / 92.22 —
non-monotonic, the apparent +1.2 is two files.

⚠ v1's drone block **cannot detect drone** (see §6) — rename it to pitch-class
dynamics if used. The corrected v2 detector gives the drone finding above
(Kordestan highest, tanbur tradition).

---

## 18. Does MERT already encode multipart texture?

`src/probe_mert_multipart.py` — ridge regression from the mean-pooled MERT
embedding (2304-d) to each descriptor; fitted on `train_g`, R² on `val_g`.

**Mean R² = 0.288.** Well-encoded 5/30, blind 3/30.

| descriptor | R² | reading |
|---|---|---|
| `drone_persist` | 0.849 | MERT encodes it |
| `drone_occ` | 0.719 | MERT encodes it |
| `drone_occspread` | 0.618 | MERT encodes it |
| `ivl_0` (unison/octave) | 0.576 | MERT encodes it |
| `sync_acmean` | 0.507 | MERT encodes it |
| `poly_le1`, `poly_ge2` | 0.470 | partly |
| `ivl_1` (semitone) | 0.424 | partly |
| `poly_mean` | 0.327 | partly |
| `ivl_7` (fifth) | 0.290 | partly |
| `sync_peakrate` | 0.289 | partly |
| `ivl_8` (minor 6th) | 0.110 | weak |
| `drone_maxrun` | 0.074 | weak |
| `ivl_4` (major 3rd) | 0.068 | weak |
| `ivl_9` (major 6th) | 0.059 | weak |
| `sync_std` | 0.000 | **blind** |
| `ivl_5` (fourth) | −0.002 | **blind** |
| `ivl_11` (major 7th) | −0.444 | **blind** |

**Interpretation.** MERT encodes the near-unison relationships that dominate
heterophonic doubling and Western tonal music (unison/octave 0.576, semitone
0.424) but is blind to the wider parallel intervals — fourth, major seventh,
major sixth, major third, minor sixth. Drone is the *best*-encoded family,
which is why explicit drone descriptors add nothing.

This is the mechanism behind every failed multipart fusion attempt.

---

## 19. Geographic coordinates as an auxiliary objective — neutral

The model carries a lat/lon regression head, `loss = cls_weight·CE +
lambda_reg·MSE`, default `lambda_reg = 1.0`.

Coordinates are **not** a relabelling of the class: 1–6 distinct coordinate
pairs per class, within-class std 0.0584 against 0.2173 overall. But the spread
is uneven — Sistan & Baluchestan has exactly one pair (std 0.0), Golestan and
Kordestan two; only Khorasan (6), Gilan (5) and Azerbaijan (4) vary
meaningfully.

**`val_g` smoothed-5, 20 epochs:**

| λ | 0.0 | 0.25 | 0.5 | 1.0 | 2.0 |
|---|---|---|---|---|---|
| MERT | 84.31 | 83.84 | **84.39** | 84.15 | 82.38 |
| raw-xlsr | **84.96** | 84.93 | 84.68 | 84.30 | 84.82 |

Best λ beats λ=0 by **+0.08** (MERT) and **+0.00** (raw-xlsr) — both far below
the ~1.2-point noise floor. λ=2.0 hurts MERT (−1.9). The shipped default of 1.0
is slightly worse than switching the head off entirely.

---

## 20. Summary

**Best honest result: 83.66% (128/153)**, balanced 83.67% — MERT-95M music +
wav2vec2-xlsr vocal + MMS-LID language, fixed weights, prior correction, all
hyperparameters selected on `val_g`, test scored once. The rebuilt raw-audio
pipeline gives 83.01%; the two are one file apart.

**Every stream tested:**

| stream | outcome on test |
|---|---|
| Language ID (MMS-LID) | **+3.92** — the only gain |
| Prior correction (τ=1) | +1.0 |
| Drums (Phase 3) | −4.57 |
| Transformer head | −4 (`val_g`) |
| MERT-330M | tied |
| Phonotactics | 0 |
| Sectional structure | negative |
| Multipart texture | negative |
| Coordinate auxiliary loss | 0 |

**Why it stops at ~83–84%:** roughly 25 test songs are misclassified under
every stream tried. `val_g` overestimates test consistently (91 vs 76 on the
music base), and every configuration tuned on `val_g` transfers poorly, because
test is drawn from 10 unrelated compilation albums while `train`/`val_g` share
collections. This is a distribution-shift ceiling, not a modelling deficit.

---

## 21. Code index

| file | purpose |
|---|---|
| `src/build_grouped_split.py` | album+artist-disjoint `train_g`/`val_g` |
| `src/dump_logits.py`, `src/dump_streams.py` | cache window logits |
| `src/fusion_analysis.py` | aggregation / calibration / ensembling / α sweeps |
| `src/final_fusion.py` | music + LID fusion with prior correction |
| `src/stack_all.py` | learned stacking over all five streams |
| `src/extract_features_generic.py` | MERT-330M and raw-audio xlsr features |
| `src/extract_features_lid.py` | MMS-LID posteriors (`--raw` for unseparated) |
| `src/lid_variants.py` | five LID formulations head-to-head |
| `src/extract_phonotactic.py` | IPA phone sequences |
| `src/model_attn.py`, `src/train_attn.py`, `src/dataset_seq.py` | transformer head |
| `src/structure_features.py` | sectional (multi-section) descriptors |
| `src/multipart_features.py` | multipart (simultaneity) descriptors |
| `src/probe_mert_multipart.py` | R² of MERT → multipart descriptors |

Feature caches: `navahi-features` (MERT-95M), `navahi-features-mert330`,
`navahi-features-xlsr-raw`, `navahi-features-lid`, `navahi-features-phon`,
`navahi-features-multipart{,-v2}`.

---

## 22. Full `test` split (201 rows → 199 evaluated)

Both pipelines re-evaluated with **weights frozen exactly as selected on
`val_g`** — α, τ and w_lid untouched. This is a second held-out evaluation, not
a new selection. **[honest]**

| pipeline | `test_simplified` (153) | full `test` (199) | Δ |
|---|---|---|---|
| **v1** MERT-95M + xlsr(Demucs vocals) + LID | **83.66%** | **70.85%** (141/199) | −12.8 |
| **v2** MERT-95M + xlsr(raw audio) + LID | 83.01% | 68.34% (136/199) | −14.7 |
| LID alone | 66.0% | 59.30% | −6.7 |

Balanced accuracy: v1 71.39%, v2 69.72%. The pipeline ordering is stable —
v1 beats v2 on both evaluation sets.

### 22.1 What the `Select` column removes

Same v1 model, partitioned by the `Select` flag:

| subset | n | accuracy |
|---|---|---|
| kept by `Select` (= `test_simplified`) | 153 | **83.66%** (128/153) |
| **excluded by `Select`** | 46 | **28.26%** (13/46) |
| chance | | 12.5% |

Per class:

| class | kept | excluded |
|---|---|---|
| Gilan, Talesh & Mazandaran | 77.3% (22) | 80.0% (5) |
| Lorestan, Bakhtiyari & Fars | 80.0% (20) | 14.3% (7) |
| Khorasan | 92.0% (25) | 25.0% (8) |
| Kordestan & Kermanshah | 82.4% (17) | 38.5% (13) |
| Azerbaijan | 88.9% (18) | **0.0% (4)** |
| Sistan & Baluchestan | 75.0% (16) | 25.0% (4) |
| Golestan & Turkaman-Sahra | 76.5% (17) | **0.0% (5)** |
| Southern Coasts of Iran | 94.4% (18) | — (none excluded) |

### 22.2 Interpretation — unresolved and important

A 55-point gap between kept and excluded songs, with the excluded subset at
28.26% (two classes at exactly 0%), is larger than "these songs are harder"
usually produces. Two possibilities, with different consequences:

1. `Select` marks mislabelled, cross-regional or poor-quality recordings,
   identified independently of any model. Legitimate curation — document the
   criterion and report both numbers.
2. `Select` was derived from model correctness. Then `test_simplified` is
   contaminated and every figure measured on it, including the 82.35%
   baseline, is inflated by an unknown amount.

**This needs resolving before publication.** Recommended reporting either way:
lead with full `test` (**70.85%**), give `test_simplified` (83.66%) as a
secondary figure, state the exclusion criterion, and cite the 28.26%
excluded-subset accuracy so a reader can judge for themselves.
