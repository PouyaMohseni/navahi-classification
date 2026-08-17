"""
Multipart / sectional-structure features for regional music.

Every stream in this project destroys song structure: window logits are
mean-pooled, so a Bushehr piece moving through contrasting rhythmic sections
and a through-composed Khorasani dotar piece both collapse to one average.
Regional traditions differ in exactly this — how many sections a piece has,
how strongly they contrast, whether material repeats, how long sections run.

This computes song-level descriptors of that organisation from the cached MERT
features (N_segs, 13, 768), so no new extraction is needed:

  mean          segment-embedding mean          — the usual content summary
  std           segment-embedding std           — how much the song varies
  ssm_*         self-similarity matrix stats    — homogeneity vs contrast
  lag_*         similarity as a function of lag — repetition structure
  nov_*         checkerboard novelty curve      — section boundaries, count,
                                                  spacing and strength

Unlike logit-statistics, these are plain features, so a classifier can be
trained on train_g and validated on val_g with no stacking/out-of-fold issue.

Usage:
    python src/structure_features.py --probe          # train_g -> val_g
    python src/structure_features.py --dump OUTDIR    # save per-song vectors
"""

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import CLASS_NAMES, NUM_CLASSES, FEATURES_DIR, feature_split, MERT_LAYERS
from dataset import _load_split_metadata


def _checkerboard(n):
    k = np.ones((2 * n, 2 * n), dtype=np.float32)
    k[:n, n:] = -1
    k[n:, :n] = -1
    return k


def structure_vector(feats, layers=None, kernel=8):
    """
    feats: (N_segs, L, D) MERT hidden states for one song.
    Returns a 1-D descriptor of its sectional organisation.
    """
    layers = layers if layers is not None else MERT_LAYERS
    X = feats[:, layers, :].mean(1)                       # (N, D)
    n = len(X)
    mu = X.mean(0)
    sd = X.std(0)

    Xn = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-8)
    S = Xn @ Xn.T                                          # cosine SSM

    iu = np.triu_indices(n, k=1)
    off = S[iu] if len(iu[0]) else np.zeros(1, dtype=np.float32)
    ssm = [off.mean(), off.std(), np.percentile(off, 10), np.percentile(off, 90),
           float((off > 0.9).mean()), float((off < 0.5).mean())]

    # Similarity as a function of lag: high sustained values = repetition.
    lags = []
    for L in (1, 2, 3, 5, 8, 12, 20):
        lags.append(float(np.mean(np.diagonal(S, offset=L))) if L < n else 0.0)

    # Novelty curve: checkerboard kernel along the diagonal. Peaks are section
    # boundaries, so peak count/spacing/height describe multipart structure.
    kk = min(kernel, max(1, n // 4))
    K = _checkerboard(kk)
    nov = np.zeros(n, dtype=np.float32)
    for i in range(kk, n - kk):
        nov[i] = float((S[i - kk:i + kk, i - kk:i + kk] * K).sum())
    nov = nov[kk:max(kk + 1, n - kk)]
    if len(nov) > 2:
        nv = (nov - nov.mean()) / (nov.std() + 1e-8)
        peaks = [i for i in range(1, len(nv) - 1)
                 if nv[i] > nv[i - 1] and nv[i] > nv[i + 1] and nv[i] > 1.0]
        gaps = np.diff(peaks) if len(peaks) > 1 else np.array([0.0])
        novf = [len(peaks) / max(1, len(nv)), float(nv.max()), float(nv.std()),
                float(gaps.mean()), float(gaps.std())]
    else:
        novf = [0.0] * 5

    return np.concatenate([mu, sd,
                           np.asarray(ssm, dtype=np.float32),
                           np.asarray(lags, dtype=np.float32),
                           np.asarray(novf, dtype=np.float32),
                           np.asarray([n], dtype=np.float32)]).astype(np.float32)


def build(split, layers=None, structure_only=False):
    d = os.path.join(FEATURES_DIR, feature_split(split))
    X, y, stems = [], [], []
    for stem, label, _ in _load_split_metadata(split):
        p = os.path.join(d, stem + ".npy")
        if not os.path.exists(p):
            continue
        f = np.load(p)
        if f.shape[0] < 4:
            continue
        v = structure_vector(f, layers)
        if structure_only:                 # drop mean/std, keep structure only
            v = v[2 * f.shape[2]:]
        X.append(v)
        y.append(label)
        stems.append(stem)
    return np.stack(X), np.array(y), stems


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe", action="store_true")
    ap.add_argument("--dump", default=None)
    ap.add_argument("--train_split", default="train_g")
    ap.add_argument("--val_split", default="val_g")
    args = ap.parse_args()

    if args.dump:
        os.makedirs(args.dump, exist_ok=True)
        for sp in ["train_g", "val_g", "train", "test_simplified"]:
            X, y, stems = build(sp)
            np.savez_compressed(os.path.join(args.dump, f"{sp}.npz"),
                                X=X, y=y, stems=np.array(stems))
            print(f"{sp}: {X.shape}")
        return

    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import make_pipeline
    from sklearn.decomposition import PCA

    for tag, so in [("mean+std+structure", False), ("structure only", True)]:
        Xtr, ytr, _ = build(args.train_split, structure_only=so)
        Xv, yv, _ = build(args.val_split, structure_only=so)
        clf = make_pipeline(StandardScaler(),
                            PCA(n_components=min(64, Xtr.shape[1], len(ytr) - 1),
                                random_state=0),
                            LogisticRegression(max_iter=5000, class_weight="balanced"))
        clf.fit(Xtr, ytr)
        pred = clf.predict(Xv)
        acc = (pred == yv).mean()
        print(f"\n{tag}: dim={Xtr.shape[1]}  val_g {acc*100:.2f}%  "
              f"(chance {100/NUM_CLASSES:.1f}%)")
        for c in range(NUM_CLASSES):
            m = yv == c
            if m.sum():
                print(f"   {CLASS_NAMES[c][:30]:<32} {(pred[m]==c).mean()*100:5.1f}%")


if __name__ == "__main__":
    main()
