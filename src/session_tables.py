"""
This session's experiments, re-run on the paper's own structure:
train / val / test, no val_g and no test_simplified.

Everything trains on `train`, selects the checkpoint on `val` by classification
accuracy (the paper's rule), and reports on `test` (201 tracks). Both
window-level and track-level majority-vote accuracy are given, since the two
differ substantially and the paper does not state which it reports.

Tables produced:
  S1  stream comparison        MERT / xlsr(Demucs vocals) / xlsr(raw audio),
                               each alone and pairwise-fused
  S2  source separation        the same encoder with and without Demucs
  S3  auxiliary streams        language ID, phonotactics, multipart texture,
                               sectional structure — alone, and fused
  S4  label-shift correction   prior adjustment strength tau

Usage:
    python src/session_tables.py --table S1 --out results/s1.json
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
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.decomposition import PCA
from sklearn.neural_network import MLPClassifier
from sklearn.ensemble import RandomForestClassifier

S = "/lustre07/scratch/pmohseni"
FEATS = {
    "MERT":        f"{S}/navahi-features",
    "xlsr_raw":    f"{S}/navahi-features-xlsr-raw",
    "MERT330":     f"{S}/navahi-features-mert330",
    "Music2vec":   f"{S}/navahi-features-music2vec",
}
LID = f"{S}/navahi-features-lid"
PHON = f"{S}/navahi-features-phon"
MPART = f"{S}/navahi-features-multipart-v2"  # v1/v2 differ by one drone column


def set_seed(s=SEED):
    import random
    random.seed(s); np.random.seed(s)
    torch.manual_seed(s); torch.cuda.manual_seed_all(s)


def _mv(logits, y, fidx):
    ids = np.unique(fidx)
    p = np.array([np.bincount(logits[fidx == f].argmax(1),
                              minlength=NUM_CLASSES).argmax() for f in ids])
    t = np.array([y[fidx == f][0] for f in ids])
    return p, t


def train_stream(features_dir, layers, stack_size=12, lam=1.0, epochs=10,
                 lr=2e-5, cls_weight=2.5, balance="none", device=None):
    """Paper recipe: train on `train`, keep the best-`val`-accuracy checkpoint."""
    cfg.FEATURES_DIR = features_dir
    import dataset as ds_mod
    ds_mod.FEATURES_DIR = features_dir
    set_seed()
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tr = ds_mod.NavahiDataset("train", stack_size=stack_size, overlap=False,
                              time_indices=layers)
    va = ds_mod.NavahiDataset("val", stack_size=stack_size, overlap=True,
                              time_indices=layers)
    tes = {ts: ds_mod.NavahiDataset(ts, stack_size=stack_size, overlap=True,
                                    time_indices=layers)
           for ts in ("test", "test_simplified")}

    class_w = None
    if balance == "class_weight":
        lab = np.array([s[2] for s in tr.samples])
        cnt = np.bincount(lab, minlength=NUM_CLASSES).astype(float)
        w = cnt.sum() / (NUM_CLASSES * np.maximum(cnt, 1))
        class_w = torch.tensor(w / w.mean(), dtype=torch.float32, device=device)

    tl = DataLoader(tr, batch_size=BATCH_SIZE, shuffle=True)
    vl = DataLoader(va, batch_size=BATCH_SIZE, shuffle=False)
    tels = {k: DataLoader(v, batch_size=BATCH_SIZE, shuffle=False)
            for k, v in tes.items()}

    model = NavahiClassifier(input_dim=int(tr[0][0].shape[0]),
                             lambda_reg=lam, cls_weight=cls_weight).to(device)
    if class_w is not None:
        model.cls_loss_fn = torch.nn.CrossEntropyLoss(weight=class_w)
    opt = torch.optim.Adam(model.parameters(), lr=lr)

    def infer(loader):
        model.eval()
        L, Y, F = [], [], []
        with torch.no_grad():
            for x, y, c, fi in loader:
                lo, _ = model(x.to(device))
                L.append(lo.cpu().numpy()); Y.append(y.numpy()); F.append(fi.numpy())
        return np.concatenate(L), np.concatenate(Y), np.concatenate(F)

    best, best_state = -1, None
    for _ in range(epochs):
        model.train()
        for x, y, c, _ in tl:
            x, y, c = x.to(device), y.to(device), c.to(device)
            opt.zero_grad()
            lo, cp = model(x)
            loss, _, _ = model.compute_loss(lo, cp, y, c)
            loss.backward(); opt.step()
        L, Y, _ = infer(vl)
        a = float((L.argmax(1) == Y).mean())
        if a > best:
            best = a
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)

    out = {}
    for name, loader in [("val", vl)] + list(tels.items()):
        L, Y, F = infer(loader)
        p, t = _mv(L, Y, F)
        out[name] = {"window": float((L.argmax(1) == Y).mean()),
                     "track_mv": float((p == t).mean()),
                     "n_files": int(len(t))}
        out[f"{name}_logits"] = (L, Y, F)
    out["val_sel"] = best
    return out


def train_vocal_stream(layers, stack_size=12, lam=1.0, epochs=10, lr=2e-5,
                       cls_weight=2.5, device=None):
    """
    Same recipe as train_stream but over Demucs-separated vocals, which live as
    <stem>_vocal.npy under FEATURES_DUAL_DIR and therefore need
    NavahiVocalDataset. Used by table S2b to isolate source separation as the
    only variable against the raw-audio xlsr stream.
    """
    from dataset_vocal import NavahiVocalDataset
    set_seed()
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tr = NavahiVocalDataset("train", stack_size=stack_size, overlap=False,
                            vocal_indices=layers)
    va = NavahiVocalDataset("val", stack_size=stack_size, overlap=True,
                            vocal_indices=layers)
    tes = {ts: NavahiVocalDataset(ts, stack_size=stack_size, overlap=True,
                                  vocal_indices=layers)
           for ts in ("test", "test_simplified")}
    tl = DataLoader(tr, batch_size=BATCH_SIZE, shuffle=True)
    vl = DataLoader(va, batch_size=BATCH_SIZE, shuffle=False)
    tels = {k: DataLoader(v, batch_size=BATCH_SIZE, shuffle=False) for k, v in tes.items()}
    model = NavahiClassifier(input_dim=int(tr[0][0].shape[0]),
                             lambda_reg=lam, cls_weight=cls_weight).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)

    def infer(loader):
        model.eval()
        L, Y, F = [], [], []
        with torch.no_grad():
            for x, y, c, fi in loader:
                lo, _ = model(x.to(device))
                L.append(lo.cpu().numpy()); Y.append(y.numpy()); F.append(fi.numpy())
        return np.concatenate(L), np.concatenate(Y), np.concatenate(F)

    best, best_state = -1, None
    for _ in range(epochs):
        model.train()
        for x, y, c, _ in tl:
            x, y, c = x.to(device), y.to(device), c.to(device)
            opt.zero_grad()
            lo, cp = model(x)
            loss, _, _ = model.compute_loss(lo, cp, y, c)
            loss.backward(); opt.step()
        L, Y, _ = infer(vl)
        a = float((L.argmax(1) == Y).mean())
        if a > best:
            best = a
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    out = {}
    for name, loader in [("val", vl)] + list(tels.items()):
        L, Y, F = infer(loader)
        p, tt = _mv(L, Y, F)
        out[name] = {"window": float((L.argmax(1) == Y).mean()),
                     "track_mv": float((p == tt).mean()), "n_files": int(len(tt))}
        out[f"{name}_logits"] = (L, Y, F)
    out["val_sel"] = best
    return out


def _song_probe(split_tr, split_ev, kind):
    """Song-level auxiliary streams. Returns (log-probs, stems, labels, acc)."""
    def load(sp):
        X, y, st = [], [], []
        for stem, lab, _ in _load_split_metadata(sp):
            if kind == "lid":
                p = os.path.join(LID, feature_split(sp), stem + "_lidraw.npy")
                fn = lambda a: a.mean(0)
            elif kind == "phon":
                p = os.path.join(PHON, feature_split(sp), stem + "_phon.npy")
                fn = lambda a: a
            else:
                p = None
            if p is None or not os.path.exists(p):
                continue
            X.append(fn(np.load(p))); y.append(lab); st.append(stem)
        return X, np.array(y), st

    if kind == "multipart":
        a = np.load(f"{MPART}/train.npz", allow_pickle=True)
        b = np.load(f"{MPART}/{split_ev}.npz", allow_pickle=True)
        clf = RandomForestClassifier(n_estimators=600, min_samples_leaf=2,
                                     class_weight="balanced", random_state=0,
                                     n_jobs=4).fit(a["X"], a["y"])
        return (np.log(clf.predict_proba(b["X"]) + 1e-12), list(b["stems"]),
                b["y"], clf.score(b["X"], b["y"]))

    Xtr, ytr, _ = load(split_tr)
    Xev, yev, sev = load(split_ev)
    if kind == "lid":
        Xtr, Xev = np.stack(Xtr), np.stack(Xev)
        clf = make_pipeline(StandardScaler(), PCA(128, random_state=0),
                            MLPClassifier((256,), max_iter=800, random_state=0)).fit(Xtr, ytr)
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


def track_logits(L, Y, F):
    ids = np.unique(F)
    return (np.stack([L[F == f].mean(0) for f in ids]),
            np.array([Y[F == f][0] for f in ids]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--table", required=True,
                    choices=["S1", "S2", "S2b", "S3", "S4"])
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    rows = []

    if args.table in ("S1", "S2"):
        specs = [("MERT (raw audio)", FEATS["MERT"], [6, 7, 8]),
                 ("xlsr (raw audio)", FEATS["xlsr_raw"], [12, 13, 14]),
                 ("MERT-330M (raw)", FEATS["MERT330"], [12, 13, 14]),
                 ("Music2vec (raw)", FEATS["Music2vec"], [6, 7, 8])]
        got = {}
        print(f"{'stream':<22} {'val MV':>8} {'test MV':>9} {'testsimp MV':>12}", flush=True)
        for name, d, ly in specs:
            if not os.path.isdir(d):
                print(f"{name:<22} features missing", flush=True); continue
            r = train_stream(d, ly)
            got[name] = r
            print(f"{name:<22} {r['val']['track_mv']*100:7.2f}% "
                  f"{r['test']['track_mv']*100:8.2f}% "
                  f"{r['test_simplified']['track_mv']*100:11.2f}%", flush=True)
            rows.append({"stream": name, "val": r["val"], "test": r["test"],
                         "test_simplified": r["test_simplified"]})
        if args.table == "S1" and len(got) >= 2:
            print("\npairwise fusion on test (track-level, equal then 0.6/0.4):", flush=True)
            names = list(got)
            for i in range(len(names)):
                for j in range(i + 1, len(names)):
                    A, ya, fa = got[names[i]]["test_logits"]
                    B, yb, fb = got[names[j]]["test_logits"]
                    if len(A) != len(B):
                        continue
                    ta, y = track_logits(A, ya, fa)
                    tb, _ = track_logits(B, yb, fb)
                    for a in (0.5, 0.6):
                        acc = float(((a * ta + (1 - a) * tb).argmax(1) == y).mean())
                        print(f"  {names[i]} + {names[j]}  w={a}: {acc*100:.2f}%", flush=True)
                        rows.append({"fusion": f"{names[i]}+{names[j]}", "w": a, "test_mv": acc})

    elif args.table == "S2b":
        # xlsr on raw audio vs the SAME encoder on Demucs vocals. The separated
        # features live as <stem>_vocal.npy under FEATURES_DUAL_DIR, which needs
        # NavahiVocalDataset rather than NavahiDataset.
        from dataset_vocal import NavahiVocalDataset
        raw = train_stream(FEATS["xlsr_raw"], [12, 13, 14])
        print(f"{'input':<26} {'val MV':>8} {'test MV':>9} {'testsimp MV':>12}", flush=True)
        print(f"{'xlsr, raw audio':<26} {raw['val']['track_mv']*100:7.2f}% "
              f"{raw['test']['track_mv']*100:8.2f}% "
              f"{raw['test_simplified']['track_mv']*100:11.2f}%", flush=True)
        rows.append({"input": "xlsr raw", "val": raw["val"], "test": raw["test"],
                     "test_simplified": raw["test_simplified"]})
        sep = train_vocal_stream([12, 13, 14])
        print(f"{'xlsr, Demucs vocals':<26} {sep['val']['track_mv']*100:7.2f}% "
              f"{sep['test']['track_mv']*100:8.2f}% "
              f"{sep['test_simplified']['track_mv']*100:11.2f}%", flush=True)
        rows.append({"input": "xlsr Demucs vocals", "val": sep["val"], "test": sep["test"],
                     "test_simplified": sep["test_simplified"]})

    elif args.table == "S3":
        base = train_stream(FEATS["MERT"], [6, 7, 8])
        for ts in ("test", "test_simplified"):
            print(f"MERT base {ts} track-MV {base[ts]['track_mv']*100:.2f}%", flush=True)
        print(flush=True)
        for kind in ["lid", "phon", "multipart"]:
            row = {"aux": kind}
            for ts in ("test", "test_simplified"):
                try:
                    _, _, _, acc = _song_probe("train", ts, kind)
                    row[f"{ts}:alone"] = float(acc)
                    print(f"{kind:<10} {ts:<16} alone {acc*100:6.2f}%", flush=True)
                except Exception as e:
                    print(f"{kind:<10} {ts:<16} unavailable ({type(e).__name__})", flush=True)
            rows.append(row)

    elif args.table == "S4":
        base = train_stream(FEATS["MERT"], [6, 7, 8])
        lab = [l for _, l, _ in _load_split_metadata("train")]
        pri = np.bincount(lab, minlength=NUM_CLASSES).astype(float)
        lp = np.log(pri / pri.sum())
        print(f"{'tau':>6} {'test MV':>9} {'test bal':>9} {'tsimp MV':>10} {'tsimp bal':>10}",
              flush=True)
        for tau in [0.0, 0.25, 0.5, 0.75, 1.0]:
            row = {"tau": tau}
            cells = []
            for ts in ("test", "test_simplified"):
                L, Y, F = base[f"{ts}_logits"]
                tb, y = track_logits(L, Y, F)
                p = (tb - tau * lp).argmax(1)
                bal = float(np.mean([(p[y == c] == c).mean()
                                     for c in range(NUM_CLASSES) if (y == c).sum()]))
                row[f"{ts}:mv"] = float((p == y).mean()); row[f"{ts}:bal"] = bal
                cells += [(p == y).mean() * 100, bal * 100]
            print(f"{tau:>6.2f} {cells[0]:8.2f}% {cells[1]:8.2f}% "
                  f"{cells[2]:9.2f}% {cells[3]:9.2f}%", flush=True)
            rows.append(row)

    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w") as f:
            json.dump({"table": args.table, "rows": rows}, f, indent=2, default=str)
        print(f"\nwrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
