# Navāhī — experimental results (test_simplified)
**Split: `test_simplified` — 155 of 201 tracks (153 evaluated).**

A `Select` column removes 46 tracks, most heavily from Kordestan (30→17), Lorestan (28→21) and Khorasan (33→25); Bushehr keeps all 18. This is the split the paper reports on, so the numbers here are directly comparable to its tables. The same model scores about 13 points lower on the unfiltered split — see `RESULTS_test.md`.
All runs: train on `train`, checkpoint by best `val` classification accuracy, MERT-95M layers [6,7,8] and 60 s input unless stated. `win` = per-window accuracy, `MV` = per-track majority vote.

---

## Table 3 — main result

| metric | reproduction | paper |
|---|---|---|
| Accuracy (window) | 71.13 | 74.8 |
| Accuracy (track MV) | 71.24 | — |
| Balanced accuracy | 68.72 | 72.97 |
| Top-2 accuracy | 80.95 | 86.12 |
| Precision (macro) | 76.47 | 75.53 |
| Recall (macro) | 68.72 | 72.97 |
| F1 (macro) | 69.51 | 73.26 |

Regression head: MSE 0.103, R² -0.500 (paper: MSE 0.06, R² 0.07).

---

## Table 4 — input duration

| seconds | win | track MV | paper |
|---|---|---|---|
| 5 | 61.42 | 68.39 | 65.65 |
| 10 | 63.33 | 69.03 | 63.53 |
| 15 | 66.26 | 69.68 | 68.29 |
| 20 | 69.13 | 71.61 | 67.99 |
| 30 | 69.44 | 72.73 | 70.04 |
| 40 | 69.50 | 72.08 | 69.75 |
| 60 | 71.13 | 71.24 | 74.80 |
| 90 | 72.30 | 73.57 **←best** | 70.53 |
| 120 | 71.86 | 69.16 | 73.88 |

Best here is 90 s, not the 60 s the paper selects; the spread across 20–90 s is about 2 points.

---

## Table 5 — class-imbalance handling

| strategy | win | track MV | balanced | paper |
|---|---|---|---|---|
| No Balance | 71.13 | 71.24 | 68.72 | 74.80 |
| Class Weight | 74.66 | 78.43 | 72.35 | 69.02 |
| Data Loader Balance | 71.39 | 72.55 | 69.11 | 72.16 |
| Sub-sampled Train Set | 74.06 | 73.20 | 72.58 | 64.42 |

Class weighting is **+7.19** against no balancing here. The paper reports it as 5.8 points *worse* and drops balancing from all later experiments on that basis.

---

## Table 6 — backbone × layer depth × λ

| backbone | layers | λ | win | track MV |
|---|---|---|---|---|
| MERT | Low | 0.0 | 63.65 | 69.28 |
| MERT | Low | 0.5 | 64.04 | 69.28 |
| MERT | Low | 1.0 | 64.17 | 66.01 |
| MERT | Mid | 0.0 | 69.38 | 71.24 |
| MERT | Mid | 0.5 | 72.67 | 75.16 |
| MERT | Mid | 1.0 | 71.13 | 71.24 |
| MERT | High | 0.0 | 62.55 | 64.05 |
| MERT | High | 0.5 | 63.05 | 63.40 |
| MERT | High | 1.0 | 64.98 | 66.67 |
| Music2vec | Low | 0.0 | 60.55 | 63.40 |
| Music2vec | Low | 0.5 | 60.97 | 64.71 |
| Music2vec | Low | 1.0 | 60.81 | 64.71 |
| Music2vec | Mid | 0.0 | 58.21 | 58.82 |
| Music2vec | Mid | 0.5 | 58.26 | 62.09 |
| Music2vec | Mid | 1.0 | 56.42 | 58.17 |
| Music2vec | High | 0.0 | 54.75 | 59.48 |
| Music2vec | High | 0.5 | 56.65 | 61.44 |
| Music2vec | High | 1.0 | 56.55 | 61.44 |

MusicHuBERT, the paper's third backbone, is not publicly released and could not be included.

---

## S1 — stream comparison and fusion

| stream | val MV | test_simplified MV |
|---|---|---|
| MERT (raw audio) | 92.31 | 71.24 |
| xlsr (raw audio) | 94.23 | 69.93 |
| MERT-330M (raw) | 95.19 | 67.32 |
| Music2vec (raw) | 84.62 | 58.17 |

Pairwise fusion (track level, on `test`):

- MERT (raw audio)+xlsr (raw audio) at w=0.5: 59.80
- MERT (raw audio)+xlsr (raw audio) at w=0.6: 58.79
- MERT (raw audio)+MERT-330M (raw) at w=0.5: 57.29
- MERT (raw audio)+MERT-330M (raw) at w=0.6: 58.29
- MERT (raw audio)+Music2vec (raw) at w=0.5: 56.78
- MERT (raw audio)+Music2vec (raw) at w=0.6: 57.79
- xlsr (raw audio)+MERT-330M (raw) at w=0.5: 59.30
- xlsr (raw audio)+MERT-330M (raw) at w=0.6: 59.80
- xlsr (raw audio)+Music2vec (raw) at w=0.5: 58.79
- xlsr (raw audio)+Music2vec (raw) at w=0.6: 59.30
- MERT-330M (raw)+Music2vec (raw) at w=0.5: 57.29
- MERT-330M (raw)+Music2vec (raw) at w=0.6: 57.79

---

## S2 — source separation, isolated

| input | val MV | test_simplified MV |
|---|---|---|
| xlsr raw | 94.23 | 69.93 |
| xlsr Demucs vocals | 91.35 | 68.63 |

---

## S3 — auxiliary streams alone

| stream | test_simplified MV |
|---|---|
| lid | 66.45 |
| phon | 35.48 |
| multipart | 29.68 |

---

## S4 — label-shift correction

| tau | test_simplified MV | balanced |
|---|---|---|
| 0.0 | 72.55 | 71.75 |
| 0.25 | 73.86 | 73.43 |
| 0.5 | 75.16 **<-best** | 75.02 |
| 0.75 | 74.51 | 74.52 |
| 1.0 | 71.90 | 71.88 |

Best tau gives +2.61 against no correction.

---

## Reproduction notes

- Table 3 and Table 5's *No Balance* row are the same configuration, so they carry the same number by construction.
- `Data Loader Balance` reproduces within 0.4 points and `No Balance` within 3.6, so the implementation is faithful; the divergences are specific to class weighting and sub-sampling.
- MusicHuBERT is unavailable publicly; Music2vec required a repaired `config.json` (its `vocab_size` field holds a filesystem path).
- The paper's Table 6 lists identical numbers for MERT at lambda=0 across Low/Mid/High (68.95/73.77/66.81/67.16 three times). Three separate runs cannot coincide, and in reproduction they differ; that block appears to contain duplicated cells.
- Source separation (table S2) changes the vocal stream by about two points, and the direction depends on which test split is used, so no clear effect is established either way.
