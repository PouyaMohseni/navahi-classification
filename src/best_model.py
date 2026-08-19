"""
The combined best model: every component that measurably helped, together.

Each ingredient was validated separately on the paper's structure
(train / val / test). None of them had been measured jointly, and some may be
redundant — class weighting and prior correction both address the same
train-to-test label shift, so their gains are unlikely to add.

Architecture — three parallel encoders on raw audio, fused late:

  music     MERT-v1-95M            layers [6,7,8]     60 s = 12 x 5 s segments
  vocal     wav2vec2-xlsr-53       layers [12,13,14]  Demucs vocals
  language  MMS-LID-1024           song-level posteriors -> PCA + MLP probe

The two audio streams use the paper's multi-task head (8-way region softmax
plus 2-d geographic regression, L_cls + lambda*L_reg). Their window logits are
pooled per track by mean logit, combined by weighted sum, corrected for label
shift by subtracting tau*log P_train, then combined with the language stream.

Ingredients and their individually measured effect on test_simplified:
  class weighting          +7.2
  mean-logit pooling       +3.3
  language stream          +3.9
  prior correction (tau)   +2.6

Every weight is chosen on `val`; both test splits are scored once at the end.

Usage:
    python src/best_model.py --out results/best_model.json
"""

import argparse
import json
import os
import sys
import warnings

import numpy as np

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import NUM_CLASSES, CLASS_NAMES
from dataset import _load_split_metadata
from session_tables import train_stream, train_vocal_stream, FEATS
from session_tables2 import (_aux_logits, _align, prior_logp, aggregate, truth)

SPLITS = ("test", "test_simplified")


def track_pool(L, Y, F, method="mean_logit"):
    """Per-track logits (for fusion) and labels, pooled by `method`."""
    ids = np.unique(F)
    if method == "mean_logit":
        T = np.stack([L[F == f].mean(0) for f in ids])
    elif method == "mean_softmax":
        e = np.exp(L - L.max(1, keepdims=True))
        P = e / e.sum(1, keepdims=True)
        T = np.log(np.stack([P[F == f].mean(0) for f in ids]) + 1e-12)
    else:
        raise ValueError(method)
    return T, np.array([Y[F == f][0] for f in ids])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None)
    ap.add_argument("--balance", default="class_weight",
                    choices=["none", "class_weight"])
    args = ap.parse_args()
    lp = prior_logp()

    print("training music stream (MERT-95M, class-weighted)...", flush=True)
    mert = train_stream(FEATS["MERT"], [6, 7, 8], balance=args.balance)
    print("training vocal stream (wav2vec2-xlsr)...", flush=True)
    voc = train_vocal_stream([12, 13, 14])

    pooled = {}
    for sp in ("val",) + SPLITS:
        Lm, Ym, Fm = mert[f"{sp}_logits"]
        Lv, _, _ = voc[f"{sp}_logits"]
        n = min(len(Lm), len(Lv))
        tm, y = track_pool(Lm[:n], Ym[:n], Fm[:n])
        tv, _ = track_pool(Lv[:n], Ym[:n], Fm[:n])
        pooled[sp] = (tm, tv, y)

    # ---- alpha (music/vocal balance) and tau, both chosen on val -------------
    tm, tv, yv = pooled["val"]
    best = None
    for a in np.arange(0.0, 1.01, 0.05):
        for tau in [0.0, 0.25, 0.5, 0.75, 1.0]:
            acc = float((((a * tm + (1 - a) * tv) - tau * lp).argmax(1) == yv).mean())
            if best is None or acc > best[0]:
                best = (acc, round(float(a), 2), tau)
    _, alpha, tau = best
    print(f"\nselected on val: alpha={alpha}  tau={tau}  (val {best[0]*100:.2f}%)",
          flush=True)

    # ---- language stream weight, also chosen on val --------------------------
    Pv, sv, yv2, av = _aux_logits("lid", "val")
    bi, ai = _align("val", sv)
    basev = (alpha * tm + (1 - alpha) * tv - tau * lp)[bi]
    yb = yv[bi]
    Pv = Pv[ai]
    grid = [(float((((1 - w) * basev + w * Pv).argmax(1) == yb).mean()), round(float(w), 3))
            for w in np.arange(0.0, 0.45, 0.025)]
    w_lid = max(grid)[1]
    print(f"selected on val: w_lid={w_lid}  (val {max(grid)[0]*100:.2f}%, "
          f"LID alone {av*100:.2f}%)\n", flush=True)

    # ---- score both test splits once ----------------------------------------
    out = {"alpha": alpha, "tau": tau, "w_lid": w_lid, "balance": args.balance}
    for sp in SPLITS:
        tm, tv, y = pooled[sp]
        music = alpha * tm + (1 - alpha) * tv
        stages = {"music only (mean-logit)": music,
                  "+ prior correction": music - tau * lp}
        P, st, _, aacc = _aux_logits("lid", sp)
        bi, ai = _align(sp, st)
        full = (1 - w_lid) * (music - tau * lp)[bi] + w_lid * P[ai]
        yy = y[bi]
        print(f"=== {sp} ===", flush=True)
        for nm, z in stages.items():
            print(f"   {nm:<26} {(z.argmax(1)==y).mean()*100:6.2f}%", flush=True)
        acc = float((full.argmax(1) == yy).mean())
        bal = float(np.mean([(full.argmax(1)[yy == c] == c).mean()
                             for c in range(NUM_CLASSES) if (yy == c).sum()]))
        print(f"   {'+ language stream':<26} {acc*100:6.2f}%   "
              f"balanced {bal*100:.2f}%   ({(full.argmax(1)==yy).sum()}/{len(yy)})",
              flush=True)
        out[sp] = {"final": acc, "balanced": bal,
                   "music_only": float((music.argmax(1) == y).mean()),
                   "with_prior": float(((music - tau * lp).argmax(1) == y).mean()),
                   "lid_alone": float(aacc), "n": int(len(yy))}
        for c in range(NUM_CLASSES):
            m = yy == c
            if m.sum():
                print(f"      {CLASS_NAMES[c][:30]:<32} "
                      f"{(full.argmax(1)[m]==c).mean()*100:5.1f}%  (n={m.sum()})", flush=True)
        print(flush=True)

    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        json.dump(out, open(args.out, "w"), indent=2)
        print(f"wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
