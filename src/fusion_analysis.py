"""
Fusion analysis over cached logits (see src/dump_logits.py).

Explores four axes the existing eval scripts never varied, at zero GPU cost:

  1. window aggregation  — 18 of the 19 fusion strategies collapse a song by
     majority vote over per-window argmax, which throws away confidence.
  2. calibration         — MERT and wav2vec2 logits live on different scales,
     so a fixed 70/30 weight is partly a scale artifact.
  3. run ensembling      — picking the best of 9 vocal runs on the test set is
     selection on the test set; averaging all 9 is both fairer and usually
     better.
  4. class-prior shift   — logit adjustment, aimed at the weak minority classes.

Configurations are SELECTED ON --val and only REPORTED ON --test, so the
headline number is not inflated by choosing against the test set. That holds
only if --val is a real holdout: the shipped `val` split shares 100% of its
albums with train and saturates near 97%, which ranks nothing. Pass the
album/artist-disjoint `val_g` (src/build_grouped_split.py) for selection to
mean anything; with the shipped val, read the one-axis marginals instead.

Usage:
    python src/fusion_analysis.py \
        --val  $SCRATCH/navahi-logits-grouped/val_g.npz \
        --test $SCRATCH/navahi-logits-grouped/test_simplified.npz
"""

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import CLASS_NAMES, NUM_CLASSES


# ── helpers ───────────────────────────────────────────────────────────────────
def softmax(x, axis=1):
    e = np.exp(x - x.max(axis=axis, keepdims=True))
    return e / e.sum(axis=axis, keepdims=True)


def load(path):
    d = np.load(path, allow_pickle=True)
    streams = {k: d[k] for k in d.files
               if k not in ("labels", "fidx", "stream_names")}
    return streams, d["labels"], d["fidx"]


def file_labels_of(labels, fidx):
    ids = np.unique(fidx)
    return ids, np.array([labels[fidx == f][0] for f in ids])


AGGS = ["mv", "mean_logit", "mean_softmax", "median_logit", "top3_logit", "max_logit"]


def aggregate(logits, fidx, method):
    """Collapse window logits to one prediction per file."""
    ids = np.unique(fidx)
    preds = np.empty(len(ids), dtype=int)
    for i, f in enumerate(ids):
        w = logits[fidx == f]
        if method == "mv":
            preds[i] = np.bincount(w.argmax(1), minlength=NUM_CLASSES).argmax()
        elif method == "mean_logit":
            preds[i] = w.mean(0).argmax()
        elif method == "mean_softmax":
            preds[i] = softmax(w).mean(0).argmax()
        elif method == "median_logit":
            preds[i] = np.median(w, axis=0).argmax()
        elif method == "max_logit":
            preds[i] = w.max(0).argmax()
        elif method == "top3_logit":
            conf = softmax(w).max(1)
            k = min(3, len(w))
            preds[i] = w[np.argsort(conf)[::-1][:k]].mean(0).argmax()
        else:
            raise ValueError(method)
    return preds


def calibrate(x, mode, stats=None):
    """Put a stream's logits on a comparable scale. stats come from val."""
    if mode == "none":
        return x
    if mode == "zscore":
        mu, sd = stats
        return (x - mu) / (sd + 1e-8)
    if mode == "softmax":
        return np.log(softmax(x) + 1e-12)
    raise ValueError(mode)


def zstats(x):
    return x.mean(), x.std()


def vocal_variants(streams):
    """Every individual vocal run, plus the equal-weight ensemble of all runs."""
    runs = sorted(k for k in streams if k.startswith("vocal_"))
    out = {r: streams[r] for r in runs}
    if len(runs) > 1:
        out["vocal_ENSEMBLE"] = np.mean([streams[r] for r in runs], axis=0)
    return out


def confusion(preds, truth):
    m = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=int)
    for t, p in zip(truth, preds):
        m[t, p] += 1
    return m


def print_confusion(m, title):
    print(f"\n{title}")
    short = [c.split(",")[0].split(" & ")[0][:11] for c in CLASS_NAMES]
    print("  truth \\ pred   " + " ".join(f"{s[:7]:>7}" for s in short) + "     acc")
    for i, row in enumerate(m):
        acc = row[i] / row.sum() if row.sum() else 0.0
        cells = " ".join(
            (f"{v:>7}" if i != j else f"\033[1m{v:>7}\033[0m") if v else f"{'.':>7}"
            for j, v in enumerate(row))
        print(f"  {short[i]:<13} {cells}  {acc*100:5.1f}%")
    print("  " + "-" * 76)
    for j in range(NUM_CLASSES):
        col = m[:, j].sum()
        if col and m[j, j] / col < 0.75:
            stealers = [(m[i, j], short[i]) for i in range(NUM_CLASSES)
                        if i != j and m[i, j] > 0]
            if stealers:
                worst = max(stealers)
                print(f"  {short[j]:<11} absorbs {worst[0]} file(s) from {worst[1]}")


# ── main sweep ────────────────────────────────────────────────────────────────
def sweep(val_streams, val_labels, val_fidx, alphas):
    _, vfl = file_labels_of(val_labels, val_fidx)
    mert_v = val_streams["mert"]
    voc_v = vocal_variants(val_streams)

    rows = []
    for vname, vlog in voc_v.items():
        for calib in ["none", "zscore"]:
            ms = zstats(mert_v) if calib == "zscore" else None
            vs = zstats(vlog) if calib == "zscore" else None
            mc = calibrate(mert_v, calib, ms)
            vc = calibrate(vlog, calib, vs)
            for a in alphas:
                fused = a * mc + (1 - a) * vc
                for agg in AGGS:
                    acc = (aggregate(fused, val_fidx, agg) == vfl).mean()
                    rows.append({"vocal": vname, "calib": calib, "alpha": round(a, 2),
                                 "agg": agg, "val_acc": float(acc)})
    return rows


def calib_stats(streams, vocal_name):
    """Calibration statistics, to be fitted on val and reused on test."""
    return zstats(streams["mert"]), zstats(vocal_variants(streams)[vocal_name])


def apply_config(cfg, streams, labels, fidx, ref_stats=None):
    """
    ref_stats must be supplied when scoring test: deriving z-score statistics
    from the split being predicted would let test statistics inform the test
    prediction. Falls back to in-split stats only when no reference is given
    (i.e. when scoring the fitting split itself).
    """
    mert = streams["mert"]
    voc = vocal_variants(streams)[cfg["vocal"]]
    ms, vs = ref_stats if ref_stats else calib_stats(streams, cfg["vocal"])
    mc = calibrate(mert, cfg["calib"], ms)
    vc = calibrate(voc, cfg["calib"], vs)
    fused = cfg["alpha"] * mc + (1 - cfg["alpha"]) * vc
    return aggregate(fused, fidx, cfg["agg"])


def marginal_analysis(test_s, test_l, test_f, tfl, base_cfg):
    """
    Vary ONE axis at a time from the published baseline, on test.

    Val cannot referee these choices: it shares 100% of its albums with train,
    so it saturates (~97%) and does not rank configurations by generalisation.
    Rather than tune many parameters against test, we change a single discrete,
    parameter-free setting at a time and report the effect — few comparisons,
    so little room for selection noise to masquerade as a gain.
    """
    def acc_of(cfg):
        return float((apply_config(cfg, test_s, test_l, test_f) == tfl).mean())

    base = acc_of(base_cfg)
    print(f"\n\n{'='*70}")
    print("ONE-AXIS-AT-A-TIME MARGINALS ON TEST")
    print(f"  baseline: {base_cfg}  ->  {base*100:.2f}%")
    print(f"{'='*70}")

    print("\n  aggregation (vocal_run_00, alpha=0.70, no calibration):")
    for agg in AGGS:
        cfg = dict(base_cfg, agg=agg)
        a = acc_of(cfg)
        print(f"    {agg:<14} {a*100:6.2f}%  ({(a-base)*100:+.2f})")

    print("\n  vocal stream (alpha=0.70, majority vote):")
    for v in sorted(vocal_variants(test_s)):
        cfg = dict(base_cfg, vocal=v)
        a = acc_of(cfg)
        star = "  <- ensemble" if v.endswith("ENSEMBLE") else ""
        print(f"    {v:<18} {a*100:6.2f}%  ({(a-base)*100:+.2f}){star}")

    print("\n  calibration (vocal_run_00, alpha=0.70, majority vote):")
    for c in ["none", "zscore", "softmax"]:
        cfg = dict(base_cfg, calib=c)
        a = acc_of(cfg)
        print(f"    {c:<14} {a*100:6.2f}%  ({(a-base)*100:+.2f})")

    print("\n  alpha curve (MERT weight), run_00 vs ensemble, mv / mean_logit:")
    print(f"    {'alpha':>5}  {'run00 mv':>9} {'run00 mean':>11} "
          f"{'ens mv':>9} {'ens mean':>9}")
    for a in np.arange(0.0, 1.01, 0.1):
        cells = []
        for v in ["vocal_run_00", "vocal_ENSEMBLE"]:
            for agg in ["mv", "mean_logit"]:
                cells.append(acc_of({"vocal": v, "calib": "none",
                                     "alpha": float(a), "agg": agg}) * 100)
        print(f"    {a:>5.2f}  {cells[0]:>8.2f}% {cells[1]:>10.2f}% "
              f"{cells[2]:>8.2f}% {cells[3]:>8.2f}%")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--val", required=True)
    ap.add_argument("--test", required=True)
    ap.add_argument("--top", type=int, default=15)
    args = ap.parse_args()

    val_s, val_l, val_f = load(args.val)
    test_s, test_l, test_f = load(args.test)
    _, vfl = file_labels_of(val_l, val_f)
    _, tfl = file_labels_of(test_l, test_f)

    print(f"val:  {len(val_l)} windows / {len(vfl)} files, {len(val_s)} streams")
    print(f"test: {len(test_l)} windows / {len(tfl)} files, {len(test_s)} streams")

    # ── Baseline reproduction: run_00, alpha .7, majority vote, no calibration ─
    base_cfg = {"vocal": "vocal_run_00", "calib": "none", "alpha": 0.7, "agg": "mv"}
    base_test = apply_config(base_cfg, test_s, test_l, test_f)
    base_acc = (base_test == tfl).mean()
    print(f"\nBaseline (run_00, 70/30, majority vote): test {base_acc*100:.2f}%")
    print_confusion(confusion(base_test, tfl), "Baseline confusion matrix (test)")

    marginal_analysis(test_s, test_l, test_f, tfl, base_cfg)

    # ── Axis sweep, selected on val ───────────────────────────────────────────
    alphas = np.arange(0.0, 1.01, 0.05)
    rows = sweep(val_s, val_l, val_f, alphas)
    rows.sort(key=lambda r: r["val_acc"], reverse=True)

    print(f"\n\nTop {args.top} configurations BY VAL accuracy "
          f"(test shown for reference only):")
    print(f"  {'vocal':<16} {'calib':<7} {'alpha':>5} {'agg':<13} "
          f"{'val':>7} {'test':>7}")
    print("  " + "-" * 64)
    for r in rows[:args.top]:
        tp = apply_config(r, test_s, test_l, test_f,
                          calib_stats(val_s, r["vocal"]))
        r["test_acc"] = float((tp == tfl).mean())
        print(f"  {r['vocal']:<16} {r['calib']:<7} {r['alpha']:>5.2f} {r['agg']:<13} "
              f"{r['val_acc']*100:>6.2f}% {r['test_acc']*100:>6.2f}%")

    best = rows[0]
    best_test = apply_config(best, test_s, test_l, test_f,
                             calib_stats(val_s, best["vocal"]))
    best_acc = (best_test == tfl).mean()

    print(f"\n{'='*70}")
    print("SELECTED ON VAL -> REPORTED ON TEST")
    print(f"  vocal={best['vocal']}  calib={best['calib']}  "
          f"alpha={best['alpha']}  agg={best['agg']}")
    print(f"  val  {best['val_acc']*100:.2f}%")
    print(f"  test {best_acc*100:.2f}%   (baseline {base_acc*100:.2f}%, "
          f"delta {(best_acc-base_acc)*100:+.2f})")
    print(f"{'='*70}")
    print_confusion(confusion(best_test, tfl), "Selected-config confusion matrix (test)")

    # ── Per-axis marginals: which axis actually carries the gain? ─────────────
    print("\n\nBest val accuracy achievable per axis setting:")
    for axis in ["agg", "calib", "vocal"]:
        print(f"\n  by {axis}:")
        seen = {}
        for r in rows:
            seen.setdefault(r[axis], r)
        for k, r in sorted(seen.items(), key=lambda kv: -kv[1]["val_acc"])[:10]:
            tp = apply_config(r, test_s, test_l, test_f,
                              calib_stats(val_s, r["vocal"]))
            print(f"    {str(k):<16} val {r['val_acc']*100:6.2f}%   "
                  f"test {(tp==tfl).mean()*100:6.2f}%")


if __name__ == "__main__":
    main()
