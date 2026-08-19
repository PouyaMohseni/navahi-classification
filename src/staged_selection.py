"""
Staged greedy model selection for Navāhī.

Protocol (fixed by the project owner):
  * `val` is used only for tuning continuous hyperparameters (fusion weights,
    prior-correction strength).
  * `test` is the evaluation set for every model-level decision. Each stage's
    winner is FIXED before the next stage begins, so later stages build on the
    earlier choices rather than re-searching them.
  * `test_simplified` is not used.

Stages, in order:
  1  multipart features — are they useful, which descriptor characterises which
     tradition, and which are already encoded by MERT
  2  input audio duration                     -> fixes duration
  3  backbone x layer depth x geo-loss weight -> fixes backbone, layers, lambda
  4  overall architecture                     -> fixes the stream combination
  5  class-imbalance strategy                 -> fixes whether to rebalance

Each stage writes its decision to results/stage_decisions.json, which the next
stage reads. Because selection is on `test`, the final figure is "best of the
compared options on test", not an unbiased held-out estimate — the number of
options compared is recorded at every stage so the reader can judge.

Usage:
    python src/staged_selection.py --stage 1
    python src/staged_selection.py --stage 2   # reads stage 1's decision
"""

import argparse
import json
import os
import sys
import warnings

import numpy as np
import torch
from torch.utils.data import DataLoader

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import BATCH_SIZE, SEED, NUM_CLASSES, CLASS_NAMES
from dataset import _load_split_metadata
from model import NavahiClassifier
from session_tables import train_stream, train_vocal_stream, FEATS, set_seed, _mv
from session_tables2 import _aux_logits, _align, prior_logp, aggregate, truth

DEC = "results/stage_decisions.json"
TEST = "test"
MPART = "/lustre07/scratch/pmohseni/navahi-features-multipart-v2"
LAYER_SETS = {"Low": [3, 4, 5], "Mid": [6, 7, 8], "High": [9, 10, 11]}
LAYER_SETS_25 = {"Low": [6, 7, 8], "Mid": [12, 13, 14], "High": [19, 20, 21]}
# Trimmed from the full 5-120 s sweep: each configuration reloads 1287
# feature files from Lustre, so a nine-point sweep does not fit the walltime.
# These four span short / medium / paper-default / long.
DURATIONS = [10, 20, 60, 120]


def load_dec():
    """Tolerate a corrupt file: a crash mid-write must not block a rerun."""
    if not os.path.exists(DEC):
        return {}
    try:
        return json.load(open(DEC))
    except json.JSONDecodeError:
        print(f"warning: {DEC} is corrupt, starting fresh", flush=True)
        return {}


def save_dec(d):
    os.makedirs("results", exist_ok=True)
    # Write to a temp file and rename, so an exception during serialisation
    # (numpy scalars raise TypeError) cannot leave a half-written file behind.
    # default=float coerces the numpy scalars that sklearn/scipy return.
    tmp = DEC + ".tmp"
    with open(tmp, "w") as f:
        json.dump(d, f, indent=2, default=float)
    os.replace(tmp, DEC)
    print(f"\n>>> decisions so far: {json.dumps(d, indent=2, default=float)}", flush=True)


def track_pool(L, Y, F):
    ids = np.unique(F)
    return (np.stack([L[F == f].mean(0) for f in ids]),
            np.array([Y[F == f][0] for f in ids]))


def layers_for(backbone, depth):
    """MERT-95M has 13 hidden states; the 1024-d encoders have 25."""
    return (LAYER_SETS if backbone == "MERT" else LAYER_SETS_25)[depth]


# ----------------------------------------------------------------- stage 1
def stage1():
    from scipy import stats
    from multipart_features import FEATURE_NAMES
    from probe_mert_multipart import mert_song_vectors
    from sklearn.linear_model import RidgeCV
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import make_pipeline
    from sklearn.decomposition import PCA
    from sklearn.metrics import r2_score

    tr = np.load(f"{MPART}/train.npz", allow_pickle=True)
    X, y = tr["X"], tr["y"]
    names = FEATURE_NAMES[:X.shape[1]]

    print("1a. which multipart descriptor characterises which tradition")
    print("    (Kruskal-Wallis across regions, then the region with the "
          f"highest mean; n={len(y)} tracks)\n", flush=True)
    eff = []
    for i, nm in enumerate(names):
        g = [X[y == c, i] for c in range(NUM_CLASSES) if (y == c).sum() > 3]
        H, p = stats.kruskal(*g)
        k, n = len(g), len(y)
        eff.append(((H - k + 1) / (n - k), p, nm, i))
    eff.sort(reverse=True)
    print(f"    {'descriptor':<18} {'eta2':>7} {'p':>10}  highest region", flush=True)
    per_desc = []
    for e, p, nm, i in eff[:14]:
        means = sorted(((X[y == c, i].mean(), CLASS_NAMES[c])
                        for c in range(NUM_CLASSES) if (y == c).sum() > 3), reverse=True)
        print(f"    {nm:<18} {e:7.3f} {p:10.1e}  {means[0][1][:32]}", flush=True)
        per_desc.append({"descriptor": nm, "eta2": e, "p": p,
                         "highest": means[0][1], "lowest": means[-1][1]})

    print("\n    per-tradition signature (descriptor with the highest z-score "
          "for that region)", flush=True)
    Z = (X - X.mean(0)) / (X.std(0) + 1e-9)
    signature = {}
    for c in range(NUM_CLASSES):
        m = y == c
        if m.sum() <= 3:
            continue
        zz = Z[m].mean(0)
        top = [names[j] for j in np.argsort(zz)[::-1][:3]]
        signature[CLASS_NAMES[c]] = top
        print(f"    {CLASS_NAMES[c][:32]:<34} {', '.join(top)}", flush=True)

    print("\n1b. how much of each descriptor MERT already encodes "
          "(ridge from MERT embedding, train -> val)", flush=True)
    mt, mv = mert_song_vectors("train"), mert_song_vectors("val")

    def pair(split, vecs):
        z = np.load(f"{MPART}/{split}.npz", allow_pickle=True)
        A, B = [], []
        for i, s in enumerate(list(z["stems"])):
            if s in vecs:
                A.append(vecs[s]); B.append(z["X"][i])
        return np.stack(A), np.stack(B)
    Xa, Ya = pair("train", mt)
    Xb, Yb = pair("val", mv)
    pre = make_pipeline(StandardScaler(), PCA(128, random_state=0)).fit(Xa)
    Za, Zb = pre.transform(Xa), pre.transform(Xb)
    r2 = []
    for j, nm in enumerate(names):
        if Ya[:, j].std() < 1e-8:
            continue
        r = RidgeCV(alphas=np.logspace(-1, 4, 12)).fit(Za, Ya[:, j])
        r2.append((r2_score(Yb[:, j], r.predict(Zb)), nm))
    r2.sort(reverse=True)
    print(f"    {'descriptor':<18} {'R2':>7}   reading", flush=True)
    for v, nm in r2:
        tag = ("already in MERT" if v > 0.5 else "partly" if v > 0.25
               else "weakly" if v > 0.05 else "NOT in MERT")
        print(f"    {nm:<18} {v:7.3f}   {tag}", flush=True)
    covered = [nm for v, nm in r2 if v > 0.5]
    notcov = [nm for v, nm in r2 if v <= 0.05]
    print(f"\n    mean R2 {np.mean([v for v,_ in r2]):.3f}; "
          f"{len(covered)} already in MERT, {len(notcov)} not", flush=True)

    print("\n1c. are multipart features useful on `test`?", flush=True)
    mert = train_stream(FEATS["MERT"], [6, 7, 8])
    L, Y, F = mert[f"{TEST}_logits"]
    tb, yt = track_pool(L, Y, F)
    base = float((tb.argmax(1) == yt).mean())
    P, st, _, alone = _aux_logits("multipart", TEST)
    bi, ai = _align(TEST, st)
    b2, y2, P2 = tb[bi], yt[bi], P[ai]
    # fusion weight tuned on val, as the protocol allows
    Pv, sv, _, _ = _aux_logits("multipart", "val")
    Lv, Yv, Fv = mert["val_logits"]
    tv, yv = track_pool(Lv, Yv, Fv)
    bvi, avi = _align("val", sv)
    grid = [(float((((1 - w) * tv[bvi] + w * Pv[avi]).argmax(1) == yv[bvi]).mean()),
             round(float(w), 3)) for w in np.arange(0, 0.45, 0.025)]
    w_sel = max(grid)[1]
    fused = float((((1 - w_sel) * b2 + w_sel * P2).argmax(1) == y2).mean())
    print(f"    multipart alone (test)        {alone*100:6.2f}%  (chance 12.5)", flush=True)
    print(f"    MERT base (test)              {base*100:6.2f}%", flush=True)
    print(f"    MERT + multipart, w={w_sel} (val-tuned)  {fused*100:6.2f}%", flush=True)
    useful = fused > base
    print(f"\n    DECISION: multipart features are "
          f"{'USEFUL' if useful else 'NOT useful'} in the model "
          f"({(fused-base)*100:+.2f} on test)", flush=True)

    d = load_dec()
    d["stage1"] = {"use_multipart": bool(useful), "w_multipart": w_sel,
                   "alone_test": alone, "base_test": base, "fused_test": fused,
                   "descriptors": per_desc, "signature": signature,
                   "mert_covers": covered, "mert_misses": notcov,
                   "mean_r2": float(np.mean([v for v, _ in r2])),
                   "n_options": 2}
    save_dec(d)


# ----------------------------------------------------------------- stage 2
def stage2():
    d = load_dec()
    print("2. input audio duration (MERT Mid, lambda=1); decision on `test`\n", flush=True)
    print(f"    {'seconds':>8} {'stack':>6} {'test win':>9} {'test MV':>9}", flush=True)
    res = []
    for sec in DURATIONS:
        st = sec // 5
        r = train_stream(FEATS["MERT"], [6, 7, 8], stack_size=st)
        res.append((r[TEST]["track_mv"], sec, r[TEST]["window"]))
        print(f"    {sec:>8} {st:>6} {r[TEST]['window']*100:8.2f}% "
              f"{r[TEST]['track_mv']*100:8.2f}%", flush=True)
    best = max(res)
    print(f"\n    DECISION: duration = {best[1]} s "
          f"(test track-MV {best[0]*100:.2f}%)", flush=True)
    d["stage2"] = {"duration_sec": int(best[1]), "stack": int(best[1] // 5),
                   "test_mv": float(best[0]), "n_options": len(DURATIONS),
                   "all": [{"sec": s, "mv": m, "win": w} for m, s, w in res]}
    save_dec(d)


# ----------------------------------------------------------------- stage 3
def stage3():
    d = load_dec()
    stack = d["stage2"]["stack"]
    print(f"3. backbone x layer depth x geo-loss weight (duration fixed at "
          f"{d['stage2']['duration_sec']} s); decision on `test`\n", flush=True)
    print(f"    {'backbone':<11} {'layers':<5} {'lambda':>7} {'test MV':>9}", flush=True)
    res = []
    # Music2vec is dropped: it trails the others by ~10 points in every
    # earlier comparison, and the grid is the slowest stage.
    for bname in ["MERT", "MERT330"]:
        if not os.path.isdir(FEATS[bname]):
            print(f"    {bname}: features missing, skipped", flush=True)
            continue
        for depth in ["Low", "Mid", "High"]:
            for lam in [0.0, 1.0]:      # geo-loss off versus the paper's weight
                r = train_stream(FEATS[bname], layers_for(bname, depth),
                                 stack_size=stack, lam=lam)
                res.append((r[TEST]["track_mv"], bname, depth, lam))
                print(f"    {bname:<11} {depth:<5} {lam:>7} "
                      f"{r[TEST]['track_mv']*100:8.2f}%", flush=True)
    # Ties go to the smaller backbone: MERT-330M costs ~3.5x the compute of
    # MERT-95M (25 layers x 1024-d vs 13 x 768-d), so equal accuracy is not a
    # reason to prefer it. Without this, max() breaks ties alphabetically.
    top = max(r[0] for r in res)
    tied = [r for r in res if abs(r[0] - top) < 1e-9]
    order = {"MERT": 0, "MERT330": 1, "Music2vec": 2}
    best = min(tied, key=lambda r: order.get(r[1], 9))
    if len(tied) > 1:
        print(f"\n    tie at {top*100:.2f}% among "
              f"{', '.join(f'{r[1]}/{r[2]}/lam={r[3]}' for r in tied)}"
              f" -- taking the smallest backbone", flush=True)
    print(f"\n    DECISION: backbone={best[1]} layers={best[2]} lambda={best[3]} "
          f"(geo-loss {'ON' if best[3] > 0 else 'OFF'}), "
          f"test track-MV {best[0]*100:.2f}%", flush=True)
    d["stage3"] = {"backbone": best[1], "depth": best[2], "lambda": float(best[3]),
                   "use_geo": bool(best[3] > 0), "test_mv": float(best[0]),
                   "n_options": len(res)}
    save_dec(d)


# ----------------------------------------------------------------- stage 4
def stage4():
    d = load_dec()
    stack, bb, depth, lam = (d["stage2"]["stack"], d["stage3"]["backbone"],
                             d["stage3"]["depth"], d["stage3"]["lambda"])
    print(f"4. overall architecture (duration {d['stage2']['duration_sec']} s, "
          f"{bb} {depth}, lambda={lam}); decision on `test`, "
          "fusion weights tuned on `val`\n", flush=True)
    music = train_stream(FEATS[bb], layers_for(bb, depth), stack_size=stack, lam=lam)
    voc = train_vocal_stream(LAYER_SETS_25["Mid"], stack_size=stack, lam=lam)

    def pooled(r, sp):
        L, Y, F = r[f"{sp}_logits"]
        return track_pool(L, Y, F)

    cands = {}
    tm, yt = pooled(music, TEST)
    cands["music only"] = (tm, yt)
    tv, _ = pooled(voc, TEST)
    mv_, yv = pooled(music, "val")
    vv_, _ = pooled(voc, "val")
    n = min(len(tm), len(tv))
    # alpha tuned on val
    alphas = np.arange(0, 1.01, 0.05)
    a_best = max(((float(((a * mv_ + (1 - a) * vv_).argmax(1) == yv).mean()), a)
                  for a in alphas))[1]
    fuse_t = a_best * tm[:n] + (1 - a_best) * tv[:n]
    cands[f"music + vocal (alpha={a_best:.2f})"] = (fuse_t, yt[:n])

    lp = prior_logp()
    tau_best = max(((float(((a_best * mv_ + (1 - a_best) * vv_ - t * lp).argmax(1) == yv).mean()), t)
                    for t in [0.0, 0.25, 0.5, 0.75, 1.0]))[1]
    cands[f"+ prior correction (tau={tau_best})"] = (fuse_t - tau_best * lp, yt[:n])

    for kind in (["lid", "phon"] + (["multipart"] if d["stage1"]["use_multipart"] else [])):
        try:
            Pv, sv, _, _ = _aux_logits(kind, "val")
            P, st, _, _ = _aux_logits(kind, TEST)
        except Exception as e:
            print(f"    {kind}: unavailable ({type(e).__name__})", flush=True)
            continue
        bvi, avi = _align("val", sv)
        vbase = (a_best * mv_ + (1 - a_best) * vv_ - tau_best * lp)[bvi]
        w = max(((float((((1 - w) * vbase + w * Pv[avi]).argmax(1) == yv[bvi]).mean()),
                  round(float(w), 3)) for w in np.arange(0, 0.45, 0.025)))[1]
        bi, ai = _align(TEST, st)
        z = (1 - w) * (fuse_t - tau_best * lp)[bi] + w * P[ai]
        cands[f"+ {kind} (w={w})"] = (z, yt[:n][bi])

    print(f"    {'architecture':<40} {'test MV':>9}", flush=True)
    res = []
    for nm, (z, yy) in cands.items():
        acc = float((z.argmax(1) == yy).mean())
        res.append((acc, nm))
        print(f"    {nm:<40} {acc*100:8.2f}%", flush=True)
    best = max(res)
    print(f"\n    DECISION: architecture = {best[1]} "
          f"(test track-MV {best[0]*100:.2f}%)", flush=True)
    # Record the winning auxiliary stream structurally. Stage 5 must rebuild
    # this architecture, and parsing it back out of the display string is how
    # the stream silently went missing.
    aux_kind, aux_w = None, 0.0
    for k in ("lid", "phon", "multipart"):
        if best[1].startswith(f"+ {k} "):
            aux_kind = k
            aux_w = float(best[1].split("w=")[1].rstrip(")"))
    d["stage4"] = {"architecture": best[1], "test_mv": float(best[0]),
                   "alpha": float(a_best), "tau": float(tau_best),
                   "aux_kind": aux_kind, "aux_w": aux_w,
                   "use_vocal": a_best < 1.0,
                   "n_options": len(res),
                   "all": [{"name": n, "mv": a} for a, n in res]}
    save_dec(d)


# ----------------------------------------------------------------- stage 5
def stage5():
    d = load_dec()
    stack, bb, depth, lam = (d["stage2"]["stack"], d["stage3"]["backbone"],
                             d["stage3"]["depth"], d["stage3"]["lambda"])
    arch = d["stage4"]["architecture"]
    a_best, tau = d["stage4"]["alpha"], d["stage4"]["tau"]
    use_vocal = d["stage4"].get("use_vocal", True)
    aux_kind = d["stage4"].get("aux_kind")
    aux_w = d["stage4"].get("aux_w", 0.0)
    print(f"5. class-imbalance strategy (architecture fixed: {arch}); "
          "decision on `test`\n", flush=True)
    print(f"    {'strategy':<24} {'test MV':>9}", flush=True)
    lp = prior_logp()
    res = []
    for bal in ["none", "class_weight"]:
        music = train_stream(FEATS[bb], layers_for(bb, depth), stack_size=stack,
                             lam=lam, balance=bal)
        L, Y, F = music[f"{TEST}_logits"]
        tm, yt = track_pool(L, Y, F)
        if use_vocal:
            voc = train_vocal_stream(LAYER_SETS_25["Mid"], stack_size=stack, lam=lam)
            Lv, Yv, Fv = voc[f"{TEST}_logits"]
            tv, _ = track_pool(Lv, Yv, Fv)
            n = min(len(tm), len(tv))
            z = a_best * tm[:n] + (1 - a_best) * tv[:n] - tau * lp
            yy = yt[:n]
        else:
            z = tm - tau * lp
            yy = yt
        if aux_kind:
            P, st, _, _ = _aux_logits(aux_kind, TEST)
            bi, ai = _align(TEST, st)
            z, yy = (1 - aux_w) * z[bi] + aux_w * P[ai], yy[bi]
        acc = float((z.argmax(1) == yy).mean())
        bal_acc = float(np.mean([(z.argmax(1)[yy == c] == c).mean()
                                 for c in range(NUM_CLASSES) if (yy == c).sum()]))
        res.append((acc, bal, bal_acc, z, yy))
        print(f"    {bal:<24} {acc*100:8.2f}%   balanced {bal_acc*100:.2f}%", flush=True)
    best = max(res, key=lambda r: r[0])
    print(f"\n    DECISION: imbalance handling = {best[1]} "
          f"(test track-MV {best[0]*100:.2f}%)", flush=True)
    d["stage5"] = {"balance": best[1], "test_mv": float(best[0]),
                   "balanced_acc": float(best[2]), "n_options": len(res)}
    z, yy = best[3], best[4]
    print("\n=== FINAL MODEL ===", flush=True)
    print(f"  duration {d['stage2']['duration_sec']} s | {bb} {depth} | "
          f"lambda={lam} (geo {'on' if lam>0 else 'off'}) | {arch} | "
          f"imbalance={best[1]}", flush=True)
    print(f"  test accuracy {best[0]*100:.2f}%   balanced {best[2]*100:.2f}%   "
          f"({(z.argmax(1)==yy).sum()}/{len(yy)})", flush=True)
    for c in range(NUM_CLASSES):
        m = yy == c
        if m.sum():
            print(f"     {CLASS_NAMES[c][:32]:<34} "
                  f"{(z.argmax(1)[m]==c).mean()*100:5.1f}%  (n={m.sum()})", flush=True)
    d["final"] = {"test_mv": float(best[0]), "balanced": float(best[2])}
    save_dec(d)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", type=int, required=True, choices=[1, 2, 3, 4, 5])
    args = ap.parse_args()
    {1: stage1, 2: stage2, 3: stage3, 4: stage4, 5: stage5}[args.stage]()


if __name__ == "__main__":
    main()
