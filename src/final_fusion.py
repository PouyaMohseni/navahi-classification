"""
Final fusion: music streams (MERT + vocal wav2vec2) + a song-level language-ID
stream, with optional label-shift correction.

Protocol — every choice is made on --val and test is scored once:
  * fusion weight and prior-correction strength are selected on val_g
  * the LID probe is fitted on the training split only
  * test is evaluated a single time with the selected settings

Why a language stream: train and test have very different class priors
(Gilan 27.4% -> 14.8%, Bushehr 4.7% -> 11.6%), and the dominant confusion is
Golestan -> Gilan, two Caspian regions that are acoustically similar but
linguistically unrelated (Turkmen vs Gilaki/Mazandarani/Talysh). MMS-LID
posteriors on raw 20 s audio probe at 48.4% against 12.5% chance.

LID is fused at song level, not window level: language is a property of the
song, and the 20 s segments that work best for LID do not align with the 5 s
segmentation of the music streams.

Usage:
    python src/final_fusion.py \
        --val_logits  $SCRATCH/navahi-logits-grouped/val_g.npz \
        --test_logits $SCRATCH/navahi-logits-grouped/test_simplified.npz \
        --lid_train_split train_g --val_split val_g
"""

import argparse
import os
import sys

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.decomposition import PCA

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import (CLASS_NAMES, NUM_CLASSES, FEATURES_DIR, feature_split,
                    EVAL_WINDOW_SIZE)
from dataset import _load_split_metadata

LID_DIR = os.environ.get("NAVAHI_FEATURES_LID_DIR",
                         "/lustre07/scratch/pmohseni/navahi-features-lid")


def softmax(x, axis=-1):
    e = np.exp(x - x.max(axis=axis, keepdims=True))
    return e / e.sum(axis=axis, keepdims=True)


def split_stems(split, stack_size=EVAL_WINDOW_SIZE):
    """
    Stems in the order the datasets assign file_idx.

    Must match NavahiDataset exactly, which skips an entry when its features
    are missing AND when the song is too short to yield a single window
    (n_segs < stack_size). Ignoring the second condition over-counts — 155
    stems against the 153 files actually present in the dumped logits — and
    silently misaligns every downstream index.
    """
    feat_dir = os.path.join(FEATURES_DIR, feature_split(split))
    out = []
    for stem, label, _ in _load_split_metadata(split):
        path = os.path.join(feat_dir, stem + ".npy")
        if not os.path.exists(path):
            continue
        if np.load(path, mmap_mode="r").shape[0] < stack_size:
            continue
        out.append((stem, label))
    return out


def lid_matrix(split, suffix="_lidraw"):
    """Song-level LID vector (mean posterior over segments) + labels."""
    lid_split = feature_split(split)
    X, y, keep = [], [], []
    for i, (stem, label) in enumerate(split_stems(split)):
        p = os.path.join(LID_DIR, lid_split, stem + suffix + ".npy")
        if not os.path.exists(p):
            continue
        X.append(softmax(np.load(p), axis=-1).mean(0))
        y.append(label)
        keep.append(i)
    return np.stack(X) if X else None, np.array(y), np.array(keep)


def file_logits(npz_path, stream_weights):
    """Aggregate window logits to one vector per file (mean over windows)."""
    d = np.load(npz_path, allow_pickle=True)
    labels, fidx = d["labels"], d["fidx"]
    fused = sum(w * d[name] for name, w in stream_weights.items())
    ids = np.unique(fidx)
    out = np.stack([fused[fidx == f].mean(0) for f in ids])
    y = np.array([labels[fidx == f][0] for f in ids])
    return out, y


def train_prior(split="train"):
    lab = [l for _, l, _ in _load_split_metadata(split)]
    p = np.bincount(lab, minlength=NUM_CLASSES).astype(float)
    return np.log(p / p.sum())


def report(preds, truth, title):
    acc = (preds == truth).mean()
    print(f"\n{title}: {acc*100:.2f}%  ({(preds==truth).sum()}/{len(truth)})")
    for c in range(NUM_CLASSES):
        m = truth == c
        if m.sum():
            print(f"   {CLASS_NAMES[c][:30]:<32} {(preds[m]==c).mean()*100:5.1f}%  (n={m.sum()})")
    return acc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--val_logits", required=True)
    ap.add_argument("--test_logits", required=True)
    ap.add_argument("--val_split", default="val_g")
    ap.add_argument("--test_split", default="test_simplified")
    ap.add_argument("--lid_train_split", default="train_g")
    ap.add_argument("--vocal_stream", default="vocal_run_00")
    ap.add_argument("--alpha", type=float, default=0.7,
                    help="MERT weight within the music fusion")
    ap.add_argument("--suffix", default="_lidraw")
    args = ap.parse_args()

    sw = {"mert": args.alpha, args.vocal_stream: 1 - args.alpha}
    music_val, y_val = file_logits(args.val_logits, sw)
    music_test, y_test = file_logits(args.test_logits, sw)
    print(f"music: val {music_val.shape}  test {music_test.shape}")

    # ── LID stream: probe fitted on the training split only ──────────────────
    Xtr, ytr, _ = lid_matrix(args.lid_train_split, args.suffix)
    Xva, yva, keep_va = lid_matrix(args.val_split, args.suffix)
    Xte, yte, keep_te = lid_matrix(args.test_split, args.suffix)
    if Xtr is None or Xte is None:
        print("LID features missing — run slurm/extract_lid_raw.sh first.")
        return
    print(f"LID: train {Xtr.shape}  val {Xva.shape}  test {Xte.shape}")

    probe = make_pipeline(
        StandardScaler(),
        PCA(n_components=min(64, Xtr.shape[0] - 1, Xtr.shape[1]), random_state=0),
        LogisticRegression(max_iter=5000, class_weight="balanced"))
    probe.fit(Xtr, ytr)
    print(f"LID probe alone — val {probe.score(Xva, yva)*100:.2f}%  "
          f"test {probe.score(Xte, yte)*100:.2f}%  (chance {100/NUM_CLASSES:.1f}%)")

    lid_val = np.log(probe.predict_proba(Xva) + 1e-12)
    lid_test = np.log(probe.predict_proba(Xte) + 1e-12)

    # Align: keep only files that have both music logits and LID features.
    mv_, yv_ = music_val[keep_va], y_val[keep_va]
    mt_, yt_ = music_test[keep_te], y_test[keep_te]
    assert (yv_ == yva).all() and (yt_ == yte).all(), "label mismatch after align"

    logp = train_prior("train")

    # ── Select (w_lid, tau) on val, score test once ──────────────────────────
    def acc(music, lid, y, w, tau):
        z = softmax(music) * 0 + music  # keep raw logits
        f = (1 - w) * z + w * lid - tau * logp
        return float((f.argmax(1) == y).mean())

    best, grid = None, []
    for w in np.arange(0.0, 0.65, 0.05):
        for tau in [0.0, 0.25, 0.5, 0.75, 1.0]:
            a = acc(mv_, lid_val, yva, w, tau)
            grid.append((a, w, tau))
            if best is None or a > best[0]:
                best = (a, w, tau)
    _, w_sel, tau_sel = best

    print(f"\n{'='*64}\nSELECTED ON {args.val_split}: w_lid={w_sel:.2f}  tau={tau_sel:.2f}"
          f"  (val {best[0]*100:.2f}%)\n{'='*64}")

    base_pred = (mv_ * 1.0).argmax(1)
    report(base_pred, yva, f"music only ({args.val_split})")

    m_only = mt_.argmax(1)
    report(m_only, yte, "TEST — music only")
    f_test = ((1 - w_sel) * mt_ + w_sel * lid_test - tau_sel * logp).argmax(1)
    a_fused = report(f_test, yte, f"TEST — + LID (w={w_sel:.2f}, tau={tau_sel:.2f})")
    print(f"\ndelta vs music-only: {(a_fused - (m_only==yte).mean())*100:+.2f} points")

    # Complementarity: does LID get right what the music streams get wrong?
    mus_wrong = m_only != yte
    lid_pred = lid_test.argmax(1)
    if mus_wrong.sum():
        print(f"\nOn the {mus_wrong.sum()} files music gets wrong, "
              f"LID alone is right on {(lid_pred[mus_wrong]==yte[mus_wrong]).sum()} "
              f"({(lid_pred[mus_wrong]==yte[mus_wrong]).mean()*100:.1f}%)")


if __name__ == "__main__":
    main()
