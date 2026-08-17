"""
Learned stacking over every stream, instead of fixed scalar fusion weights.

Late fusion so far has been `sum(w_i * logits_i)` with each w_i tuned on val_g.
That forces one global trade-off per stream, when the streams are good at
different classes: phonotactics separates the non-Persian languages
(Azerbaijani 90%, Turkmen 67%) and is useless on Persian-speaking regions;
multipart texture is strong on Golestan and Sistan; LID is broadly mid.
A meta-classifier over the concatenated per-class logits can learn
class-specific trust instead of one number per stream.

Streams stacked (each contributes 8 log-probabilities per song):
  base        MERT-95M + wav2vec2-xlsr, both on raw audio, prior-corrected
  lid         MMS-LID-1024 posteriors
  phon        phone-sequence n-grams (dialect)
  multipart   multipart texture descriptors (RF)
  structure   sectional-structure descriptors

Protocol: every stream's probe is fitted on the training split only; the
meta-classifier is fitted on val_g (a genuine album/artist-disjoint holdout);
test is scored once. val_g is small (167 songs) so the meta-learner is
regularised hard and its strength chosen by internal cross-validation.
"""

import os
import sys
import warnings
from collections import Counter

import numpy as np

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import CLASS_NAMES, NUM_CLASSES, feature_split
from dataset import _load_split_metadata
from final_fusion import split_stems
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.decomposition import PCA
from sklearn.neural_network import MLPClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score

LID = "/lustre07/scratch/pmohseni/navahi-features-lid"
PHON = "/lustre07/scratch/pmohseni/navahi-features-phon"
MPART = "/lustre07/scratch/pmohseni/navahi-features-multipart"
STRUCT_OK = True


def _logp(p):
    return np.log(p + 1e-12)


def train_prior():
    lab = [l for _, l, _ in _load_split_metadata("train")]
    c = np.bincount(lab, minlength=NUM_CLASSES).astype(float)
    return np.log(c / c.sum())


def _seq(split, base, suf, fn):
    X, y, st = [], [], []
    for s, l in split_stems(split):
        p = os.path.join(base, feature_split(split), s + suf)
        if os.path.exists(p):
            X.append(fn(np.load(p)))
            y.append(l)
            st.append(s)
    return X, np.array(y), st


def lid_stream(tr, ev):
    A, ytr, _ = _seq(tr, LID, "_lidraw.npy", lambda a: a.mean(0))
    B, yev, sev = _seq(ev, LID, "_lidraw.npy", lambda a: a.mean(0))
    c = make_pipeline(StandardScaler(), PCA(128, random_state=0),
                      MLPClassifier((256,), max_iter=800, random_state=0)).fit(np.stack(A), ytr)
    return _logp(c.predict_proba(np.stack(B))), sev, c.score(np.stack(B), yev)


def phon_stream(tr, ev):
    Str, ytr, _ = _seq(tr, PHON, "_phon.npy", lambda a: a)
    Sev, yev, sev = _seq(ev, PHON, "_phon.npy", lambda a: a)
    cnt = Counter()
    for s in Str:
        cnt.update(zip(s[:-1].tolist(), s[1:].tolist()))
    TOP = [b for b, _ in cnt.most_common(1500)]
    bi = {b: i for i, b in enumerate(TOP)}

    def v(s):
        u = np.bincount(s, minlength=392).astype(np.float32)
        b = np.zeros(len(TOP), np.float32)
        for g in zip(s[:-1].tolist(), s[1:].tolist()):
            j = bi.get(g)
            if j is not None:
                b[j] += 1
        for a in (u, b):
            n = np.linalg.norm(a)
            if n > 0:
                a /= n
        return np.concatenate([u, b])

    Xtr = np.stack([v(s) for s in Str])
    Xev = np.stack([v(s) for s in Sev])
    c = make_pipeline(StandardScaler(),
                      LogisticRegression(max_iter=5000, C=0.1,
                                         class_weight="balanced")).fit(Xtr, ytr)
    return _logp(c.predict_proba(Xev)), sev, c.score(Xev, yev)


def mpart_stream(tr, ev):
    a = np.load(f"{MPART}/train.npz", allow_pickle=True)
    ename = "val_g" if ev == "val_g" else "test_simplified"
    b = np.load(f"{MPART}/{ename}.npz", allow_pickle=True)
    if tr == "train_g":
        keep = {s for s, _, _ in _load_split_metadata("train_g")}
        st = list(a["stems"])
        k = [i for i, s in enumerate(st) if s in keep]
        X, y = a["X"][k], a["y"][k]
    else:
        X, y = a["X"], a["y"]
    c = RandomForestClassifier(n_estimators=600, min_samples_leaf=2,
                               class_weight="balanced", random_state=0,
                               n_jobs=4).fit(X, y)
    return _logp(c.predict_proba(b["X"])), list(b["stems"]), c.score(b["X"], b["y"])


def struct_stream(tr, ev):
    from structure_features import build as sbuild
    Xtr, ytr, _ = sbuild(tr)
    Xev, yev, sev = sbuild(ev)
    c = make_pipeline(StandardScaler(), PCA(64, random_state=0),
                      LogisticRegression(max_iter=5000,
                                         class_weight="balanced")).fit(Xtr, ytr)
    return _logp(c.predict_proba(Xev)), sev, c.score(Xev, yev)


def base_stream(npz, split, lp):
    d = np.load(npz, allow_pickle=True)
    lab, fx = d["labels"], d["fidx"]
    ids = np.unique(fx)
    B = np.stack([(0.45 * d["mert"] + 0.55 * d["xlsrraw"])[fx == f].mean(0) for f in ids])
    y = np.array([lab[fx == f][0] for f in ids])
    return B - lp, y, [s for s, _ in split_stems(split)]


def assemble(npz, split, trsplit, lp):
    B, Y, bst = base_stream(npz, split, lp)
    idx = {s: i for i, s in enumerate(bst)}
    parts, names, solo = {}, [], {}
    for nm, fn in [("lid", lid_stream), ("phon", phon_stream),
                   ("multipart", mpart_stream)] + ([("structure", struct_stream)] if STRUCT_OK else []):
        L, st, acc = fn(trsplit, split)
        parts[nm] = (L, st)
        solo[nm] = acc
    common = [s for s in bst if s in idx and all(s in set(v[1]) for v in parts.values())]
    cols = [B[[idx[s] for s in common]]]
    names.append("base")
    for nm, (L, st) in parts.items():
        pos = {x: i for i, x in enumerate(st)}
        cols.append(L[[pos[s] for s in common]])
        names.append(nm)
    return np.hstack(cols), Y[[idx[s] for s in common]], names, solo


def main():
    lp = train_prior()
    Xv, yv, names, solo_v = assemble(
        "/lustre07/scratch/pmohseni/navahi-logits-v2sel/val_g.npz", "val_g", "train_g", lp)
    print(f"val_g: {Xv.shape[0]} songs, {Xv.shape[1]} stacked dims from {names}")
    print("   solo: " + "  ".join(f"{k} {v*100:.1f}%" for k, v in solo_v.items()))
    base_v = Xv[:, :NUM_CLASSES]
    print(f"   base alone val_g {(base_v.argmax(1)==yv).mean()*100:.2f}%")

    cv = StratifiedKFold(5, shuffle=True, random_state=0)
    best = None
    for C in [0.003, 0.01, 0.03, 0.1, 0.3, 1.0]:
        m = make_pipeline(StandardScaler(),
                          LogisticRegression(max_iter=5000, C=C, class_weight="balanced"))
        s = cross_val_score(m, Xv, yv, cv=cv).mean()
        print(f"   meta C={C:<6} val_g CV {s*100:.2f}%")
        if best is None or s > best[0]:
            best = (s, C)
    C = best[1]
    print(f"==> meta C={C} (val_g CV {best[0]*100:.2f}%)")
    meta = make_pipeline(StandardScaler(),
                         LogisticRegression(max_iter=5000, C=C,
                                            class_weight="balanced")).fit(Xv, yv)

    Xt, yt, _, solo_t = assemble(
        "/lustre07/scratch/pmohseni/navahi-logits-v2final/test_simplified.npz",
        "test_simplified", "train", lp)
    base_t = Xt[:, :NUM_CLASSES]
    b = (base_t.argmax(1) == yt).mean()
    pred = meta.predict(Xt)
    acc = (pred == yt).mean()
    bal = np.mean([(pred[yt == c] == c).mean() for c in range(NUM_CLASSES) if (yt == c).sum()])
    print(f"\nTEST {len(yt)} songs")
    print("   solo: " + "  ".join(f"{k} {v*100:.1f}%" for k, v in solo_t.items()))
    print(f"   base alone            {b*100:.2f}%")
    print(f"   *** STACKED (all):    {acc*100:.2f}%  ({(pred==yt).sum()}/{len(yt)})  balanced {bal*100:.2f}%")
    for c in range(NUM_CLASSES):
        m = yt == c
        if m.sum():
            print(f"      {CLASS_NAMES[c][:30]:<32} {(pred[m]==c).mean()*100:5.1f}%  (n={m.sum()})")


if __name__ == "__main__":
    main()
