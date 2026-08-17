"""
Does MERT already encode multipart texture?

Explicit multipart descriptors classify region at 3.7x chance on their own, yet
add nothing to a fusion that includes MERT. Two explanations are possible:
the descriptors are too weak to matter, or MERT's representation already
carries the same information. This distinguishes them by regressing each
multipart descriptor from the MERT embedding.

  high R^2  -> MERT already encodes that texture property, so an explicit
               descriptor is redundant by construction
  low  R^2  -> MERT is blind to it; the descriptor carries information the
               pretrained model does not, and is worth keeping regardless of
               whether late fusion happens to exploit it

Ridge regression, fitted on train_g and scored on val_g, one model per
descriptor. R^2 is computed against the val_g mean, so 0 means "no better than
predicting the average song" and negative means worse.

Usage:
    python src/probe_mert_multipart.py
"""

import os
import sys
import warnings

import numpy as np

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import FEATURES_DIR, MERT_LAYERS, feature_split
from dataset import _load_split_metadata
from multipart_features import FEATURE_NAMES
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.decomposition import PCA
from sklearn.metrics import r2_score

# v2 cache: its column order matches FEATURE_NAMES. The v1 cache has a
# 4-column drone block against v2's 5, so pairing v1 data with v2 names
# silently shifts every label from the drone block onward.
MPART = "/lustre07/scratch/pmohseni/navahi-features-multipart-v2"


def mert_song_vectors(split, layers=None):
    """Mean-pooled MERT embedding per song, keyed by stem."""
    layers = layers if layers is not None else MERT_LAYERS
    d = os.path.join(FEATURES_DIR, feature_split(split))
    out = {}
    for stem, _, _ in _load_split_metadata(split):
        p = os.path.join(d, stem + ".npy")
        if not os.path.exists(p):
            continue
        f = np.load(p)                       # (N_segs, 13, 768)
        out[stem] = f[:, layers, :].mean(0).reshape(-1)
    return out


def paired(split, mert):
    name = "val_g" if split == "val_g" else ("train" if split in ("train", "train_g") else split)
    z = np.load(f"{MPART}/{name}.npz", allow_pickle=True)
    stems = list(z["stems"])
    if split == "train_g":
        keep = {s for s, _, _ in _load_split_metadata("train_g")}
    else:
        keep = None
    X, Y = [], []
    for i, s in enumerate(stems):
        if s not in mert:
            continue
        if keep is not None and s not in keep:
            continue
        X.append(mert[s])
        Y.append(z["X"][i])
    return np.stack(X), np.stack(Y)


def main():
    print("loading MERT song vectors...", flush=True)
    m_tr = mert_song_vectors("train_g")
    m_va = mert_song_vectors("val_g")
    Xtr, Ytr = paired("train_g", m_tr)
    Xv, Yv = paired("val_g", m_va)
    print(f"train_g {Xtr.shape} -> {Ytr.shape}   val_g {Xv.shape} -> {Yv.shape}\n")

    # Shared dimensionality reduction, then one ridge per descriptor.
    pre = make_pipeline(StandardScaler(), PCA(n_components=128, random_state=0)).fit(Xtr)
    Ztr, Zv = pre.transform(Xtr), pre.transform(Xv)

    rows = []
    for j, name in enumerate(FEATURE_NAMES[:Ytr.shape[1]]):
        ytr, yv = Ytr[:, j], Yv[:, j]
        if ytr.std() < 1e-8:
            continue
        r = RidgeCV(alphas=np.logspace(-1, 4, 12)).fit(Ztr, ytr)
        rows.append((r2_score(yv, r.predict(Zv)), name))
    rows.sort(reverse=True)

    print("HOW WELL MERT PREDICTS EACH MULTIPART DESCRIPTOR (val_g R^2)")
    print(f"{'descriptor':<18} {'R^2':>7}   reading")
    for r2, name in rows:
        tag = ("MERT encodes it" if r2 > 0.5 else
               "partly encoded" if r2 > 0.25 else
               "weakly encoded" if r2 > 0.05 else
               "MERT is blind to it")
        print(f"{name:<18} {r2:7.3f}   {tag}")

    vals = np.array([r for r, _ in rows])
    print(f"\nmean R^2 {vals.mean():.3f} | >0.5: {(vals>0.5).sum()}/{len(vals)}"
          f" | <0.05: {(vals<0.05).sum()}/{len(vals)}")
    print("\nLeast predictable (candidate complementary descriptors):")
    for r2, name in rows[-6:]:
        print(f"   {name:<18} {r2:7.3f}")


if __name__ == "__main__":
    main()
