"""
Full metrics and confusion matrix for the selected best model, plus the two
class-imbalance strategies the grid search did not cover.

`src/best_and_ablations.py` scored 576 configurations but recorded only
accuracy and balanced accuracy. The report needs macro precision/recall/F1,
top-2 accuracy and a confusion matrix for the winner, all at track level on the
fused logits — that is the object the model actually predicts with, not the
individual streams. This retrains the winner and writes them out.

It also runs `loader` and `subsample` balancing so the class-imbalance table
covers the same four strategies the paper compares, rather than the two the
grid happened to search.

Usage:
    python src/final_model_report.py --out results/final_model.json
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
import best_and_ablations as B
from session_tables2 import _aux_logits, _align


def fused_logits(cfgd, cache):
    """Track-level fused logits and labels for a configuration, tuned on val."""
    mkey = (cfgd["stack"], tuple(cfgd["layers"]), cfgd["lam"], cfgd["balance"])
    vkey = ("vocal", cfgd["stack"], cfgd["lam"])
    if mkey not in cache:
        cache[mkey] = B.train_one("mert", cfgd["layers"], cfgd["stack"],
                                  cfgd["lam"], cfgd["balance"])
    if cfgd["vocal"] and vkey not in cache:
        cache[vkey] = B.train_one("vocal", B.VOCAL_LAYERS, cfgd["stack"],
                                  cfgd["lam"], "none")
    mert, voc = cache[mkey], cache.get(vkey)

    def base(sp):
        tm, y = B.pool(*mert[f"{sp}_logits"])
        if not cfgd["vocal"]:
            return tm, y, None
        tv, _ = B.pool(*voc[f"{sp}_logits"])
        n = min(len(tm), len(tv))
        return tm[:n], y[:n], tv[:n]

    score = lambda z, y: (float((z.argmax(1) == y).mean()), -B.xent(z, y))
    if cfgd["vocal"]:
        tm, yv, tv = base("val")
        alpha = max(((score(a * tm + (1 - a) * tv, yv), a)
                     for a in np.arange(0, 1.01, 0.05)))[1]
    else:
        alpha = 1.0

    outs = {}
    for sp in ("val", B.TEST):
        tm, y, tv = base(sp)
        outs[sp] = ((tm if tv is None else alpha * tm + (1 - alpha) * tv), y)
    for kind in cfgd["aux"]:
        Pv, sv, _, _ = _aux_logits(kind, "val")
        bi, ai = _align("val", sv)
        zv, yv2 = outs["val"][0][bi], outs["val"][1][bi]
        w = max(((score((1 - w) * zv + w * Pv[ai], yv2), w)
                 for w in np.arange(0, 0.45, 0.025)))[1]
        for sp in ("val", B.TEST):
            P, st, _, _ = _aux_logits(kind, sp)
            bi, ai = _align(sp, st)
            outs[sp] = ((1 - w) * outs[sp][0][bi] + w * P[ai], outs[sp][1][bi])
    return outs[B.TEST][0], outs[B.TEST][1], alpha


def metrics(z, y):
    from sklearn.metrics import (precision_score, recall_score, f1_score,
                                 balanced_accuracy_score, confusion_matrix)
    p = z.argmax(1)
    top2 = np.argsort(z, axis=1)[:, -2:]
    return {
        "acc": float((p == y).mean()),
        "balanced_acc": float(balanced_accuracy_score(y, p)),
        "top2_acc": float(np.mean([y[i] in top2[i] for i in range(len(y))])),
        "precision": float(precision_score(y, p, average="macro", zero_division=0)),
        "recall": float(recall_score(y, p, average="macro", zero_division=0)),
        "f1": float(f1_score(y, p, average="macro", zero_division=0)),
        "per_class": [
            {"name": CLASS_NAMES[c],
             "n": int((y == c).sum()),
             "recall": float((p[y == c] == c).mean()) if (y == c).sum() else None,
             "precision": float((y[p == c] == c).mean()) if (p == c).sum() else None,
             "f1": float(f1_score(y == c, p == c, zero_division=0))}
            for c in range(NUM_CLASSES)],
        "confusion": confusion_matrix(y, p, labels=list(range(NUM_CLASSES))).tolist(),
        "n": int(len(y)),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--search", default="results/ablations_valacc.json")
    ap.add_argument("--out", default="results/final_model.json")
    args = ap.parse_args()

    best = json.load(open(args.search))["best"]
    cfgd = {"stack": best["stack"], "layers": B.LAYERS[best["layers"]],
            "lam": best["lam"], "balance": best["balance"],
            "vocal": best["vocal"], "prior": best["prior"],
            "aux": list(best["aux"])}
    print(f"best config: {cfgd}", flush=True)

    cache = {}
    z, y, alpha = fused_logits(cfgd, cache)
    m = metrics(z, y)
    m["alpha"] = alpha
    print(f"\nacc {m['acc']*100:.2f}  balanced {m['balanced_acc']*100:.2f}  "
          f"top2 {m['top2_acc']*100:.2f}  F1 {m['f1']*100:.2f}  "
          f"P {m['precision']*100:.2f}  R {m['recall']*100:.2f}  (n={m['n']})", flush=True)

    # the two strategies the grid did not search
    extra = {}
    for bal in ("loader", "subsample"):
        c = dict(cfgd); c["balance"] = bal
        try:
            zz, yy, _ = fused_logits(c, cache)
            mm = metrics(zz, yy)
            extra[bal] = {k: mm[k] for k in ("acc", "balanced_acc", "f1")}
            print(f"balance={bal:<10} acc {mm['acc']*100:.2f}  "
                  f"balanced {mm['balanced_acc']*100:.2f}  F1 {mm['f1']*100:.2f}", flush=True)
        except Exception as e:
            print(f"balance={bal} failed: {type(e).__name__}: {e}", flush=True)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    json.dump({"config": best, "metrics": m, "extra_balance": extra},
              open(args.out, "w"), indent=2, default=float)
    print(f"\nwrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
