"""
The remaining experiments from this session, on the paper's structure.

session_tables.py covers S1-S4 (streams, separation, auxiliary streams alone,
label-shift correction). This file covers everything else we ran, under the same
protocol: train on `train`, select any hyperparameter on `val`, report on both
`test` and `test_simplified`, track-level majority vote alongside window-level.

  S5   window-aggregation and calibration strategies for fusion
  S6   vocal grid: 3 learning rates x 3 layer depths (Demucs vocals)
  S7   triple-stream: drums + melodic + vocal, versus unsplit instrumental
  S8   head architecture: flattened MLP versus transformer over segments
  S9   language-ID formulations: separated/raw, 5 s/20 s, posteriors/embeddings
  S10  auxiliary streams fused into the music base, weight chosen on `val`
  S11  multipart texture: regional effect sizes, and how much MERT encodes
  S12  learned stacking over every stream

Usage:
    python src/session_tables2.py --table S7 --out results/session_S7.json
"""

import argparse
import json
import os
import sys
import warnings
from collections import Counter

import numpy as np
import torch
from torch.utils.data import DataLoader

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as cfg
from config import BATCH_SIZE, SEED, NUM_CLASSES, CLASS_NAMES, feature_split
from model import NavahiClassifier
from dataset import _load_split_metadata
from session_tables import (train_stream, train_vocal_stream, _mv, set_seed,
                            track_logits, FEATS, LID, PHON, MPART)
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.decomposition import PCA
from sklearn.neural_network import MLPClassifier
from sklearn.ensemble import RandomForestClassifier

SPLITS = ("test", "test_simplified")
S = "/lustre07/scratch/pmohseni"


def softmax(x, axis=1):
    e = np.exp(x - x.max(axis=axis, keepdims=True))
    return e / e.sum(axis=axis, keepdims=True)


def aggregate(L, F, method):
    """Collapse a track's window logits to one prediction."""
    ids = np.unique(F)
    out = np.empty(len(ids), dtype=int)
    for i, f in enumerate(ids):
        w = L[F == f]
        if method == "mv":
            out[i] = np.bincount(w.argmax(1), minlength=NUM_CLASSES).argmax()
        elif method == "mean_logit":
            out[i] = w.mean(0).argmax()
        elif method == "mean_softmax":
            out[i] = softmax(w).mean(0).argmax()
        elif method == "median_logit":
            out[i] = np.median(w, axis=0).argmax()
        elif method == "max_logit":
            out[i] = w.max(0).argmax()
        elif method == "top3_logit":
            k = min(3, len(w))
            idx = np.argsort(softmax(w).max(1))[::-1][:k]
            out[i] = w[idx].mean(0).argmax()
        else:
            raise ValueError(method)
    return out


def truth(Y, F):
    return np.array([Y[F == f][0] for f in np.unique(F)])


def prior_logp():
    lab = [l for _, l, _ in _load_split_metadata("train")]
    p = np.bincount(lab, minlength=NUM_CLASSES).astype(float)
    return np.log(p / p.sum())


def _aux_logits(kind, split_ev, split_tr="train"):
    """Song-level auxiliary stream. Returns (logprobs, stems, labels, accuracy)."""
    if kind == "multipart":
        a = np.load(f"{MPART}/train.npz", allow_pickle=True)
        b = np.load(f"{MPART}/{split_ev}.npz", allow_pickle=True)
        clf = RandomForestClassifier(n_estimators=600, min_samples_leaf=2,
                                     class_weight="balanced", random_state=0,
                                     n_jobs=4).fit(a["X"], a["y"])
        return (np.log(clf.predict_proba(b["X"]) + 1e-12), list(b["stems"]),
                b["y"], clf.score(b["X"], b["y"]))
    if kind == "structure":
        from structure_features import build as sbuild
        Xtr, ytr, _ = sbuild(split_tr)
        Xev, yev, sev = sbuild(split_ev)
        clf = make_pipeline(StandardScaler(), PCA(64, random_state=0),
                            LogisticRegression(max_iter=5000,
                                               class_weight="balanced")).fit(Xtr, ytr)
        return np.log(clf.predict_proba(Xev) + 1e-12), sev, yev, clf.score(Xev, yev)

    base, suf = (LID, "_lidraw.npy") if kind == "lid" else (PHON, "_phon.npy")

    def load(sp):
        X, y, st = [], [], []
        for stem, lab, _ in _load_split_metadata(sp):
            p = os.path.join(base, feature_split(sp), stem + suf)
            if not os.path.exists(p):
                continue
            a = np.load(p)
            X.append(a.mean(0) if kind == "lid" else a)
            y.append(lab); st.append(stem)
        return X, np.array(y), st

    Xtr, ytr, _ = load(split_tr)
    Xev, yev, sev = load(split_ev)
    if kind == "lid":
        clf = make_pipeline(StandardScaler(), PCA(128, random_state=0),
                            MLPClassifier((256,), max_iter=800,
                                          random_state=0)).fit(np.stack(Xtr), ytr)
        Xev = np.stack(Xev)
    else:
        cnt = Counter()
        for s in Xtr:
            cnt.update(zip(s[:-1].tolist(), s[1:].tolist()))
        TOP = [g for g, _ in cnt.most_common(1500)]
        bi = {g: i for i, g in enumerate(TOP)}

        def vec(s):
            u = np.bincount(s, minlength=392).astype(np.float32)
            bb = np.zeros(len(TOP), np.float32)
            for g in zip(s[:-1].tolist(), s[1:].tolist()):
                j = bi.get(g)
                if j is not None:
                    bb[j] += 1
            for arr in (u, bb):
                n = np.linalg.norm(arr)
                if n > 0:
                    arr /= n
            return np.concatenate([u, bb])
        Xtr = np.stack([vec(s) for s in Xtr]); Xev = np.stack([vec(s) for s in Xev])
        clf = make_pipeline(StandardScaler(),
                            LogisticRegression(max_iter=5000, C=0.1,
                                               class_weight="balanced")).fit(Xtr, ytr)
    return np.log(clf.predict_proba(Xev) + 1e-12), sev, yev, clf.score(Xev, yev)


def _align(base_split, aux_stems):
    """
    Map auxiliary-stream stems onto base track positions.

    The base arrays are indexed the way NavahiDataset assigns file_idx, which
    skips tracks whose features are missing AND tracks too short to yield one
    window. Indexing off raw metadata instead over-counts (201 vs 199 on
    `test`) and runs off the end of the base array.
    """
    from final_fusion import split_stems
    order = [s for s, _ in split_stems(base_split)]
    idx = {s: i for i, s in enumerate(order)}
    common = [s for s in aux_stems if s in idx]
    return [idx[s] for s in common], [aux_stems.index(s) for s in common]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--table", required=True,
                    choices=["S5", "S6", "S7", "S8", "S9", "S10", "S11", "S12"])
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    rows = []
    lp = prior_logp()

    # ---------------- S5: aggregation and calibration ----------------
    if args.table == "S5":
        mert = train_stream(FEATS["MERT"], [6, 7, 8])
        voc = train_vocal_stream([12, 13, 14])
        print(f"{'aggregation':<15} " + "  ".join(f"{s:>16}" for s in SPLITS), flush=True)
        for meth in ["mv", "mean_logit", "mean_softmax", "median_logit",
                     "top3_logit", "max_logit"]:
            row = {"aggregation": meth}
            cells = []
            for sp in SPLITS:
                Lm, Ym, Fm = mert[f"{sp}_logits"]
                Lv, _, Fv = voc[f"{sp}_logits"]
                n = min(len(Lm), len(Lv))
                fused = 0.6 * Lm[:n] + 0.4 * Lv[:n]
                p = aggregate(fused, Fm[:n], meth)
                y = truth(Ym[:n], Fm[:n])
                acc = float((p == y).mean()); row[f"{sp}:mv"] = acc; cells.append(acc * 100)
            print(f"{meth:<15} " + "  ".join(f"{c:15.2f}%" for c in cells), flush=True)
            rows.append(row)
        print(flush=True)
        print(f"{'calibration':<15} " + "  ".join(f"{s:>16}" for s in SPLITS), flush=True)
        for cal in ["none", "zscore", "log_softmax"]:
            row = {"calibration": cal}
            cells = []
            for sp in SPLITS:
                Lm, Ym, Fm = mert[f"{sp}_logits"]
                Lv, _, Fv = voc[f"{sp}_logits"]
                n = min(len(Lm), len(Lv))
                a, b = Lm[:n], Lv[:n]
                if cal == "zscore":
                    a = (a - a.mean()) / (a.std() + 1e-8)
                    b = (b - b.mean()) / (b.std() + 1e-8)
                elif cal == "log_softmax":
                    a = np.log(softmax(a) + 1e-12); b = np.log(softmax(b) + 1e-12)
                p = aggregate(0.6 * a + 0.4 * b, Fm[:n], "mv")
                y = truth(Ym[:n], Fm[:n])
                acc = float((p == y).mean()); row[f"{sp}:mv"] = acc; cells.append(acc * 100)
            print(f"{cal:<15} " + "  ".join(f"{c:15.2f}%" for c in cells), flush=True)
            rows.append(row)

    # ---------------- S6: vocal grid ----------------
    elif args.table == "S6":
        LAY = {"low": [6, 7, 8], "mid": [12, 13, 14], "high": [19, 20, 21]}
        print(f"{'lr':>8} {'layers':<6} {'val MV':>8} " +
              "  ".join(f"{s:>16}" for s in SPLITS), flush=True)
        for lr in [1e-4, 5e-5, 2e-5]:
            for lname, ly in LAY.items():
                r = train_vocal_stream(ly, lr=lr)
                print(f"{lr:>8.0e} {lname:<6} {r['val']['track_mv']*100:7.2f}% " +
                      "  ".join(f"{r[s]['track_mv']*100:15.2f}%" for s in SPLITS), flush=True)
                rows.append({"lr": lr, "layers": lname, "val": r["val"],
                             **{s: r[s] for s in SPLITS}})

    # ---------------- S7: triple-stream ----------------
    elif args.table == "S7":
        from dataset_triple import NavahiDrumsDataset, NavahiMelodicDataset
        import dataset_triple as dt

        def train_triple(ds_class, layers):
            set_seed()
            dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            tr = ds_class("train", stack_size=12, overlap=False, mert_indices=layers)
            va = ds_class("val", stack_size=12, overlap=True, mert_indices=layers)
            tes = {s: ds_class(s, stack_size=12, overlap=True, mert_indices=layers)
                   for s in SPLITS}
            tl = DataLoader(tr, batch_size=BATCH_SIZE, shuffle=True)
            vl = DataLoader(va, batch_size=BATCH_SIZE, shuffle=False)
            tls = {k: DataLoader(v, batch_size=BATCH_SIZE, shuffle=False)
                   for k, v in tes.items()}
            m = NavahiClassifier(input_dim=int(tr[0][0].shape[0]),
                                 lambda_reg=1.0, cls_weight=2.5).to(dev)
            opt = torch.optim.Adam(m.parameters(), lr=2e-5)

            def infer(dl):
                m.eval(); L, Y, F = [], [], []
                with torch.no_grad():
                    for x, y, c, fi in dl:
                        lo, _ = m(x.to(dev))
                        L.append(lo.cpu().numpy()); Y.append(y.numpy()); F.append(fi.numpy())
                return np.concatenate(L), np.concatenate(Y), np.concatenate(F)
            best, st = -1, None
            for _ in range(10):
                m.train()
                for x, y, c, _ in tl:
                    x, y, c = x.to(dev), y.to(dev), c.to(dev)
                    opt.zero_grad(); lo, cp = m(x)
                    loss, _, _ = m.compute_loss(lo, cp, y, c); loss.backward(); opt.step()
                L, Y, _ = infer(vl); a = float((L.argmax(1) == Y).mean())
                if a > best:
                    best, st = a, {k: v.detach().clone() for k, v in m.state_dict().items()}
            m.load_state_dict(st)
            out = {"val_sel": best}
            for k, dl in tls.items():
                L, Y, F = infer(dl)
                p, t = _mv(L, Y, F)
                out[k] = {"track_mv": float((p == t).mean())}
                out[f"{k}_logits"] = (L, Y, F)
            return out

        mert = train_stream(FEATS["MERT"], [6, 7, 8])
        drums = train_triple(NavahiDrumsDataset, [3, 4, 5])
        mel = train_triple(NavahiMelodicDataset, [3, 4, 5])
        voc = train_vocal_stream([12, 13, 14])
        for nm, r in [("MERT unsplit instrumental", mert), ("drums only", drums),
                      ("melodic only", mel), ("vocal only", voc)]:
            print(f"{nm:<28} " + "  ".join(f"{r[s]['track_mv']*100:8.2f}%" for s in SPLITS),
                  flush=True)
            rows.append({"stream": nm, **{s: r[s] for s in SPLITS}})
        for nm, combo in [("melodic+drums+vocal (40/20/40)", [(mel, .4), (drums, .2), (voc, .4)]),
                          ("MERT+vocal (60/40)", [(mert, .6), (voc, .4)]),
                          ("MERT+drums+vocal (50/10/40)", [(mert, .5), (drums, .1), (voc, .4)])]:
            row = {"fusion": nm}
            cells = []
            for sp in SPLITS:
                n = min(len(r[f"{sp}_logits"][0]) for r, _ in combo)
                fused = sum(w * r[f"{sp}_logits"][0][:n] for r, w in combo)
                _, Y, F = combo[0][0][f"{sp}_logits"]
                p = aggregate(fused, F[:n], "mv"); y = truth(Y[:n], F[:n])
                acc = float((p == y).mean()); row[f"{sp}:mv"] = acc; cells.append(acc * 100)
            print(f"{nm:<28} " + "  ".join(f"{c:8.2f}%" for c in cells), flush=True)
            rows.append(row)

    # ---------------- S8: head architecture ----------------
    elif args.table == "S8":
        from dataset_seq import NavahiSeqDataset, class_weights_from
        from model_attn import NavahiAttentiveClassifier
        mert = train_stream(FEATS["MERT"], [6, 7, 8])
        print(f"{'head':<26} {'params':>9} {'val MV':>8} " +
              "  ".join(f"{s:>16}" for s in SPLITS), flush=True)
        n_mlp = sum(p.numel() for p in
                    NavahiClassifier(input_dim=3 * 768 * 12).parameters())
        print(f"{'flattened MLP (paper)':<26} {n_mlp/1e6:8.2f}M "
              f"{mert['val']['track_mv']*100:7.2f}% " +
              "  ".join(f"{mert[s]['track_mv']*100:15.2f}%" for s in SPLITS), flush=True)
        rows.append({"head": "MLP", "params": n_mlp, "val": mert["val"],
                     **{s: mert[s] for s in SPLITS}})
        for tag, kw in [("transformer d256x2", dict(d_model=256, n_layers=2)),
                        ("transformer d256x2 +bal", dict(d_model=256, n_layers=2, bal=True)),
                        ("transformer d384x4", dict(d_model=384, n_layers=4, n_heads=6))]:
            set_seed()
            dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            bal = kw.pop("bal", False)
            tr = NavahiSeqDataset("train", stack_size=12, overlap=False)
            va = NavahiSeqDataset("val", stack_size=12, overlap=True)
            tes = {s: NavahiSeqDataset(s, stack_size=12, overlap=True) for s in SPLITS}
            cw = class_weights_from("train").to(dev) if bal else None
            m = NavahiAttentiveClassifier(class_weights=cw, **kw).to(dev)
            npar = sum(p.numel() for p in m.parameters())
            opt = torch.optim.AdamW(m.parameters(), lr=3e-4, weight_decay=0.01)
            tl = DataLoader(tr, batch_size=BATCH_SIZE, shuffle=True, num_workers=2)
            sched = torch.optim.lr_scheduler.OneCycleLR(
                opt, max_lr=3e-4, total_steps=30 * max(1, len(tl)), pct_start=0.2)

            def infer(ds):
                dl = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=False)
                m.eval(); L, Y, F = [], [], []
                with torch.no_grad():
                    for x, y, c, fi in dl:
                        lo, _ = m(x.to(dev))
                        L.append(lo.cpu().numpy()); Y.append(y.numpy()); F.append(fi.numpy())
                return np.concatenate(L), np.concatenate(Y), np.concatenate(F)
            best, st = -1, None
            for _ in range(30):
                m.train()
                for x, y, c, _ in tl:
                    x, y, c = x.to(dev), y.to(dev), c.to(dev)
                    opt.zero_grad(); lo, cp = m(x)
                    loss, _, _ = m.compute_loss(lo, cp, y, c)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
                    opt.step(); sched.step()
                L, Y, F = infer(va)
                p, t = _mv(L, Y, F); a = float((p == t).mean())
                if a > best:
                    best, st = a, {k: v.detach().clone() for k, v in m.state_dict().items()}
            m.load_state_dict(st)
            row = {"head": tag, "params": npar, "val_mv": best}
            cells = []
            for sp in SPLITS:
                L, Y, F = infer(tes[sp]); p, t = _mv(L, Y, F)
                acc = float((p == t).mean()); row[f"{sp}:mv"] = acc; cells.append(acc * 100)
            print(f"{tag:<26} {npar/1e6:8.2f}M {best*100:7.2f}% " +
                  "  ".join(f"{c:15.2f}%" for c in cells), flush=True)
            rows.append(row)

    # ---------------- S9: LID formulations ----------------
    elif args.table == "S9":
        print("all use a logistic/MLP probe on song-level vectors; chance 12.5%",
              flush=True)
        print(f"{'formulation':<24} " + "  ".join(f"{s:>16}" for s in SPLITS), flush=True)
        for tag, suf, pool in [("separated vocals 5 s", "_lid.npy", "logit"),
                               ("raw audio 20 s", "_lidraw.npy", "logit"),
                               ("raw audio 20 s, softmax", "_lidraw.npy", "softmax")]:
            row = {"formulation": tag}
            cells = []
            for sp in SPLITS:
                def load(s):
                    X, y = [], []
                    for stem, lab, _ in _load_split_metadata(s):
                        p = os.path.join(LID, feature_split(s), stem + suf)
                        if not os.path.exists(p):
                            continue
                        a = np.load(p)
                        X.append(a.mean(0) if pool == "logit"
                                 else softmax(a, axis=-1).mean(0))
                        y.append(lab)
                    return np.stack(X), np.array(y)
                try:
                    Xtr, ytr = load("train"); Xev, yev = load(sp)
                except ValueError:
                    # `_lid.npy` (Demucs vocals) was only extracted for val and
                    # test, never train, so that formulation cannot be trained
                    # under this protocol.
                    row[f"{sp}:alone"] = None; cells.append(float("nan")); continue
                clf = make_pipeline(StandardScaler(), PCA(128, random_state=0),
                                    MLPClassifier((256,), max_iter=800,
                                                  random_state=0)).fit(Xtr, ytr)
                acc = float(clf.score(Xev, yev)); row[f"{sp}:alone"] = acc
                cells.append(acc * 100)
            print(f"{tag:<24} " + "  ".join(f"{c:15.2f}%" for c in cells), flush=True)
            rows.append(row)

    # ---------------- S10: auxiliary fusion ----------------
    elif args.table == "S10":
        mert = train_stream(FEATS["MERT"], [6, 7, 8])
        voc = train_vocal_stream([12, 13, 14])
        # music base, weight fixed at the paper-style 0.6/0.4
        base = {}
        for sp in ("val",) + SPLITS:
            Lm, Ym, Fm = mert[f"{sp}_logits"]
            Lv, _, Fv = voc[f"{sp}_logits"]
            n = min(len(Lm), len(Lv))
            tb, y = track_logits(0.6 * Lm[:n] + 0.4 * Lv[:n], Ym[:n], Fm[:n])
            base[sp] = (tb - lp, y)
        for sp in SPLITS:
            print(f"music base {sp}: {(base[sp][0].argmax(1)==base[sp][1]).mean()*100:.2f}%",
                  flush=True)
        for kind in ["lid", "phon", "multipart", "structure"]:
            row = {"aux": kind}
            try:
                Pv, sv, yv, av = _aux_logits(kind, "val")
            except Exception as e:
                print(f"{kind}: unavailable ({type(e).__name__})", flush=True); continue
            bi, ai = _align("val", sv)
            bv, yb = base["val"][0][bi], base["val"][1][bi]
            Pv = Pv[ai]
            grid = [(float((((1 - w) * bv + w * Pv).argmax(1) == yb).mean()), round(w, 3))
                    for w in np.arange(0, 0.45, 0.025)]
            w_sel = max(grid)[1]
            row["w_val"] = w_sel
            cells = []
            for sp in SPLITS:
                P, s2, y2, a2 = _aux_logits(kind, sp)
                bi2, ai2 = _align(sp, s2)
                b2, yy = base[sp][0][bi2], base[sp][1][bi2]
                p0 = float((b2.argmax(1) == yy).mean())
                p1 = float((((1 - w_sel) * b2 + w_sel * P[ai2]).argmax(1) == yy).mean())
                row[f"{sp}:alone"] = a2; row[f"{sp}:base"] = p0; row[f"{sp}:fused"] = p1
                cells += [a2 * 100, p0 * 100, p1 * 100, (p1 - p0) * 100]
            print(f"{kind:<11} w={w_sel:<5} " +
                  "  ".join(f"{c:6.2f}" for c in cells), flush=True)
            rows.append(row)
        print("\ncolumns per split: aux alone, base, fused, delta", flush=True)

    # ---------------- S11: multipart profiling and MERT overlap ----------------
    elif args.table == "S11":
        from scipy import stats
        from multipart_features import FEATURE_NAMES
        tr = np.load(f"{MPART}/train.npz", allow_pickle=True)
        X, y = tr["X"], tr["y"]
        names = FEATURE_NAMES[:X.shape[1]]
        eff = []
        for i, nm in enumerate(names):
            g = [X[y == c, i] for c in range(NUM_CLASSES) if (y == c).sum() > 3]
            H, p = stats.kruskal(*g)
            k, n = len(g), len(y)
            eff.append(((H - k + 1) / (n - k), p, nm, i))
        eff.sort(reverse=True)
        print("regional differences in multipart texture (Kruskal-Wallis, "
              f"n={len(y)} tracks)", flush=True)
        print(f"{'descriptor':<18} {'eta2':>7} {'p':>10}  highest region", flush=True)
        for e, p, nm, i in eff[:12]:
            hi = max((X[y == c, i].mean(), CLASS_NAMES[c])
                     for c in range(NUM_CLASSES) if (y == c).sum() > 3)[1]
            print(f"{nm:<18} {e:7.3f} {p:10.1e}  {hi[:34]}", flush=True)
            rows.append({"descriptor": nm, "eta2": e, "p": p, "highest": hi})
        # how much of each descriptor MERT already predicts
        from probe_mert_multipart import mert_song_vectors
        from sklearn.linear_model import RidgeCV
        from sklearn.metrics import r2_score
        mt, mv = mert_song_vectors("train"), mert_song_vectors("val")
        def pair(split, mert_vecs):
            z = np.load(f"{MPART}/{split}.npz", allow_pickle=True)
            A, B = [], []
            for i, s in enumerate(list(z["stems"])):
                if s in mert_vecs:
                    A.append(mert_vecs[s]); B.append(z["X"][i])
            return np.stack(A), np.stack(B)
        Xa, Ya = pair("train", mt)
        Xb, Yb = pair("val", mv)
        pre = make_pipeline(StandardScaler(), PCA(128, random_state=0)).fit(Xa)
        Za, Zb = pre.transform(Xa), pre.transform(Xb)
        r2s = []
        for j, nm in enumerate(names):
            if Ya[:, j].std() < 1e-8:
                continue
            r = RidgeCV(alphas=np.logspace(-1, 4, 12)).fit(Za, Ya[:, j])
            r2s.append((r2_score(Yb[:, j], r.predict(Zb)), nm))
        r2s.sort(reverse=True)
        print(f"\nhow much MERT already predicts each descriptor (R^2 on val)", flush=True)
        for v, nm in r2s[:5] + r2s[-5:]:
            print(f"   {nm:<18} {v:7.3f}", flush=True)
            rows.append({"descriptor": nm, "mert_r2": v})
        print(f"   mean R^2 {np.mean([v for v,_ in r2s]):.3f}", flush=True)

    # ---------------- S12: learned stacking ----------------
    elif args.table == "S12":
        from sklearn.model_selection import StratifiedKFold, cross_val_score
        mert = train_stream(FEATS["MERT"], [6, 7, 8])
        voc = train_vocal_stream([12, 13, 14])
        def base_of(sp):
            Lm, Ym, Fm = mert[f"{sp}_logits"]
            Lv, _, _ = voc[f"{sp}_logits"]
            n = min(len(Lm), len(Lv))
            return track_logits(0.6 * Lm[:n] + 0.4 * Lv[:n], Ym[:n], Fm[:n])
        cols = {}
        for sp in ("val",) + SPLITS:
            tb, y = base_of(sp)
            parts, order = [tb - lp], None
            keep_idx = None
            for kind in ["lid", "phon", "multipart"]:
                P, st, yy, _ = _aux_logits(kind, sp)
                bi, ai = _align(sp, st)
                if keep_idx is None:
                    keep_idx = bi; parts[0] = parts[0][bi]; y = y[bi]
                parts.append(P[ai])
            cols[sp] = (np.hstack(parts), y)
        Xv, yv = cols["val"]
        cv = StratifiedKFold(5, shuffle=True, random_state=0)
        best = None
        for C in [0.003, 0.01, 0.03, 0.1, 0.3, 1.0]:
            m = make_pipeline(StandardScaler(),
                              LogisticRegression(max_iter=5000, C=C,
                                                 class_weight="balanced"))
            s = cross_val_score(m, Xv, yv, cv=cv).mean()
            if best is None or s > best[0]:
                best = (s, C)
        meta = make_pipeline(StandardScaler(),
                             LogisticRegression(max_iter=5000, C=best[1],
                                                class_weight="balanced")).fit(Xv, yv)
        print(f"meta C={best[1]} (val CV {best[0]*100:.2f}%)", flush=True)
        for sp in SPLITS:
            Xt, yt = cols[sp]
            b = float((Xt[:, :NUM_CLASSES].argmax(1) == yt).mean())
            a = float((meta.predict(Xt) == yt).mean())
            print(f"{sp:<18} base {b*100:6.2f}%   stacked {a*100:6.2f}%   "
                  f"delta {(a-b)*100:+.2f}", flush=True)
            rows.append({"split": sp, "base": b, "stacked": a})

    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w") as f:
            json.dump({"table": args.table, "rows": rows}, f, indent=2, default=str)
        print(f"\nwrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
