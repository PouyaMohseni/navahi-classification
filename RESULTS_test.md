# Navāhī — experimental results (test)
**Split: `test` — all 201 tracks (199 evaluated; 2 are shorter than the 12-segment window).**

This is the complete test split with no filtering. The paper's own numbers are on `test_simplified`, so figures here are systematically lower and are *not* directly comparable to the published table values; the companion document `RESULTS_test_simplified.md` gives the comparable ones.
All runs: train on `train`, checkpoint by best `val` classification accuracy, MERT-95M layers [6,7,8] and 60 s input unless stated. `win` = per-window accuracy, `MV` = per-track majority vote.

---

## Table 3 — main result

| metric | reproduction | paper |
|---|---|---|
| Accuracy (window) | 58.56 | 74.8 |
| Accuracy (track MV) | 58.29 | — |
| Balanced accuracy | 57.00 | 72.97 |
| Top-2 accuracy | 70.90 | 86.12 |
| Precision (macro) | 64.97 | 75.53 |
| Recall (macro) | 57.00 | 72.97 |
| F1 (macro) | 57.95 | 73.26 |

Regression head: MSE 0.112, R² -0.672 (paper: MSE 0.06, R² 0.07).

---

## Table 4 — input duration

| seconds | win | track MV | paper |
|---|---|---|---|
| 5 | 51.23 | 56.22 | 65.65 |
| 10 | 52.29 | 56.22 | 63.53 |
| 15 | 54.63 | 57.71 | 68.29 |
| 20 | 56.82 | 58.71 | 67.99 |
| 30 | 58.25 | 60.50 | 70.04 |
| 40 | 57.66 | 60.50 | 69.75 |
| 60 | 58.56 | 58.29 | 74.80 |
| 90 | 60.36 | 60.87 **←best** | 70.53 |
| 120 | 60.22 | 55.63 | 73.88 |

Best here is 90 s, not the 60 s the paper selects; the spread across 20–90 s is about 2 points.

---

## Table 5 — class-imbalance handling

| strategy | win | track MV | balanced | paper |
|---|---|---|---|---|
| No Balance | 58.56 | 58.29 | 57.00 | 74.80 |
| Class Weight | 61.77 | 63.82 | 60.76 | 69.02 |
| Data Loader Balance | 58.44 | 59.30 | 57.73 | 72.16 |
| Sub-sampled Train Set | 59.75 | 58.79 | 59.92 | 64.42 |

Class weighting is **+5.53** against no balancing here. The paper reports it as 5.8 points *worse* and drops balancing from all later experiments on that basis.

---

## Table 6 — backbone × layer depth × λ

| backbone | layers | λ | win | track MV |
|---|---|---|---|---|
| MERT | Low | 0.0 | 53.44 | 57.79 |
| MERT | Low | 0.5 | 53.80 | 57.79 |
| MERT | Low | 1.0 | 54.22 | 54.77 |
| MERT | Mid | 0.0 | 57.07 | 58.79 |
| MERT | Mid | 0.5 | 59.38 | 61.31 |
| MERT | Mid | 1.0 | 58.56 | 58.29 |
| MERT | High | 0.0 | 51.60 | 52.76 |
| MERT | High | 0.5 | 51.48 | 50.75 |
| MERT | High | 1.0 | 53.37 | 54.27 |
| Music2vec | Low | 0.0 | 51.37 | 52.76 |
| Music2vec | Low | 0.5 | 51.87 | 54.27 |
| Music2vec | Low | 1.0 | 51.12 | 53.27 |
| Music2vec | Mid | 0.0 | 48.44 | 47.24 |
| Music2vec | Mid | 0.5 | 49.34 | 51.26 |
| Music2vec | Mid | 1.0 | 47.65 | 49.25 |
| Music2vec | High | 0.0 | 46.92 | 50.75 |
| Music2vec | High | 0.5 | 48.52 | 52.26 |
| Music2vec | High | 1.0 | 48.13 | 51.76 |

MusicHuBERT, the paper's third backbone, is not publicly released and could not be included.

---

## S1 — stream comparison and fusion

| stream | val MV | test MV |
|---|---|---|
| MERT (raw audio) | 92.31 | 58.29 |
| xlsr (raw audio) | 94.23 | 57.29 |
| MERT-330M (raw) | 95.19 | 54.27 |
| Music2vec (raw) | 84.62 | 49.25 |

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

| input | val MV | test MV |
|---|---|---|
| xlsr raw | 94.23 | 57.29 |
| xlsr Demucs vocals | 91.35 | 59.30 |

---

## S3 — auxiliary streams alone

| stream | test MV |
|---|---|
| lid | 59.70 |
| phon | 30.85 |
| multipart | 25.37 |

---

## S4 — label-shift correction

| tau | test MV | balanced |
|---|---|---|
| 0.0 | 59.80 | 60.02 |
| 0.25 | 60.80 | 61.38 |
| 0.5 | 60.30 | 61.28 |
| 0.75 | 61.31 **<-best** | 62.32 |
| 1.0 | 59.30 | 60.48 |

Best tau gives +1.51 against no correction.

---

## Reproduction notes

- Table 3 and Table 5's *No Balance* row are the same configuration, so they carry the same number by construction.
- `Data Loader Balance` reproduces within 0.4 points and `No Balance` within 3.6, so the implementation is faithful; the divergences are specific to class weighting and sub-sampling.
- MusicHuBERT is unavailable publicly; Music2vec required a repaired `config.json` (its `vocab_size` field holds a filesystem path).
- The paper's Table 6 lists identical numbers for MERT at lambda=0 across Low/Mid/High (68.95/73.77/66.81/67.16 three times). Three separate runs cannot coincide, and in reproduction they differ; that block appears to contain duplicated cells.
- Source separation (table S2) changes the vocal stream by about two points, and the direction depends on which test split is used, so no clear effect is established either way.
