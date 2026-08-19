"""
Does the checkpoint/fusion selection rule explain the 68.34 vs 70.85 gap?

The 576-configuration search picked the checkpoint and the fusion weights by
minimum validation *loss*, as specified. An earlier run of the same
architecture (MERT Mid + vocal + LID) picked both by validation *accuracy* and
scored 2.5 points higher on test. Nothing else about the architecture differs,
so either the rule is the cause or the two runs simply landed differently.

This isolates it. One training pass per stream records both checkpoints — the
one with the lowest validation loss and the one with the highest validation
accuracy — so the comparison shares its optimisation trajectory and its seed.
The fusion weights (alpha over the two audio streams, w over the LID stream)
are then tuned each way on val, giving a 2x2:

                       weights by val loss | weights by val acc
    ckpt by val loss             .         |         .
    ckpt by val acc              .         |         .

Usage:
    python src/selection_rule.py --out results/selection_rule.json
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
import config as cfg
from config import BATCH_SIZE, NUM_CLASSES
from model import NavahiClassifier
from session_tables import set_seed, FEATS
from session_tables2 import _aux_logits, _align

EPOCHS = 15
TEST = "test"
LAYERS = [6, 7, 8]          # "Mid"
VOCAL_LAYERS = [12, 13, 14]
STACK = 12                  # 60 s


def _infer(model, loader, device):
    model.eval()
    L, Y, F = [], [], []
    tot, n = 0.0, 0
    with torch.no_grad():
        for x, y, c, fi in loader:
            x, y, c = x.to(device), y.to(device), c.to(device)
            lo, cp = model(x)
            loss, _, _ = model.compute_loss(lo, cp, y, c)
            tot += float(loss) * len(y); n += len(y)
            L.append(lo.cpu().numpy()); Y.append(y.cpu().numpy()); F.append(fi.numpy())
    return np.concatenate(L), np.concatenate(Y), np.concatenate(F), tot / max(n, 1)


def train_dual(kind, balance="none", lam=1.0, device=None):
    """Train once, keep the best-val-loss AND the best-val-accuracy checkpoint."""
    set_seed()
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if kind == "mert":
        cfg.FEATURES_DIR = FEATS["MERT"]
        import dataset as ds_mod
        ds_mod.FEATURES_DIR = FEATS["MERT"]
        mk = lambda sp, ov: ds_mod.NavahiDataset(sp, stack_size=STACK, overlap=ov,
                                                 time_indices=LAYERS)
    else:
        from dataset_vocal import NavahiVocalDataset
        mk = lambda sp, ov: NavahiVocalDataset(sp, stack_size=STACK, overlap=ov,
                                               vocal_indices=VOCAL_LAYERS)

    tr, va, te = mk("train", False), mk("val", True), mk(TEST, True)
    tl = DataLoader(tr, batch_size=BATCH_SIZE, shuffle=True)
    vl = DataLoader(va, batch_size=BATCH_SIZE, shuffle=False)
    tel = DataLoader(te, batch_size=BATCH_SIZE, shuffle=False)

    model = NavahiClassifier(input_dim=int(tr[0][0].shape[0]),
                             lambda_reg=lam, cls_weight=2.5).to(device)
    if balance == "class_weight":
        lab = np.array([s[2] for s in tr.samples])
        cnt = np.bincount(lab, minlength=NUM_CLASSES).astype(float)
        w = cnt.sum() / (NUM_CLASSES * np.maximum(cnt, 1))
        model.cls_loss_fn = torch.nn.CrossEntropyLoss(
            weight=torch.tensor(w / w.mean(), dtype=torch.float32, device=device))
    opt = torch.optim.Adam(model.parameters(), lr=2e-5)

    best = {"loss": (float("inf"), None, -1), "acc": (-1.0, None, -1)}
    for ep in range(1, EPOCHS + 1):
        model.train()
        for x, y, c, _ in tl:
            x, y, c = x.to(device), y.to(device), c.to(device)
            opt.zero_grad()
            lo, cp = model(x)
            loss, _, _ = model.compute_loss(lo, cp, y, c)
            loss.backward(); opt.step()
        L, Y, _, vloss = _infer(model, vl, device)
        vacc = float((L.argmax(1) == Y).mean())
        snap = lambda: {k: v.detach().clone() for k, v in model.state_dict().items()}
        if vloss < best["loss"][0]:
            best["loss"] = (vloss, snap(), ep)
        if vacc > best["acc"][0]:
            best["acc"] = (vacc, snap(), ep)
        print(f"  {kind:5s} ep {ep:2d}  val_loss {vloss:.4f}  val_acc {vacc*100:5.2f}%",
              flush=True)

    out = {}
    for rule in ("loss", "acc"):
        model.load_state_dict(best[rule][1])
        out[rule] = {"epoch": best[rule][2], "criterion": best[rule][0],
                     "val": _infer(model, vl, device)[:3],
                     TEST: _infer(model, tel, device)[:3]}
    print(f"  {kind}: val-loss picks epoch {out['loss']['epoch']}, "
          f"val-acc picks epoch {out['acc']['epoch']}", flush=True)
    return out


def pool(L, Y, F):
    ids = np.unique(F)
    return (np.stack([L[F == f].mean(0) for f in ids]),
            np.array([Y[F == f][0] for f in ids]))


def xent(z, y):
    z = z - z.max(1, keepdims=True)
    return float(-(z[np.arange(len(y)), y] - np.log(np.exp(z).sum(1))).mean())


def acc(z, y):
    return float((z.argmax(1) == y).mean())


def fuse(mert, voc, ckpt_rule, weight_rule):
    """Tune alpha and w_lid on val by `weight_rule`, then score test."""
    score = (lambda z, y: -xent(z, y)) if weight_rule == "loss" else acc
    P = {}
    for sp in ("val", TEST):
        tm, y = pool(*mert[ckpt_rule][sp])
        tv, _ = pool(*voc[ckpt_rule][sp])
        n = min(len(tm), len(tv))
        P[sp] = (tm[:n], tv[:n], y[:n])

    tm, tv, yv = P["val"]
    alpha = max((score(a * tm + (1 - a) * tv, yv), a)
                for a in np.arange(0, 1.001, 0.05))[1]

    Z = {sp: (alpha * P[sp][0] + (1 - alpha) * P[sp][1], P[sp][2]) for sp in P}
    Pv, sv, _, _ = _aux_logits("lid", "val")
    bi, ai = _align("val", sv)
    zv, yv2 = Z["val"][0][bi], Z["val"][1][bi]
    w_lid = max((score((1 - w) * zv + w * Pv[ai], yv2), w)
                for w in np.arange(0, 0.451, 0.025))[1]

    Pt, st, _, _ = _aux_logits("lid", TEST)
    bi, ai = _align(TEST, st)
    zt = (1 - w_lid) * Z[TEST][0][bi] + w_lid * Pt[ai]
    yt = Z[TEST][1][bi]
    pred = zt.argmax(1)
    bal = float(np.mean([(pred[yt == c] == c).mean()
                         for c in range(NUM_CLASSES) if (yt == c).sum()]))
    return {"alpha": round(float(alpha), 2), "w_lid": round(float(w_lid), 3),
            "test_acc": acc(zt, yt), "balanced": bal,
            "music_only": acc(*Z[TEST]), "n": int(len(yt))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/selection_rule.json")
    ap.add_argument("--balance", default="none", choices=["none", "class_weight"])
    args = ap.parse_args()

    print("training MERT Mid stream (both checkpoints kept)...", flush=True)
    mert = train_dual("mert", balance=args.balance)
    print("training vocal stream (both checkpoints kept)...", flush=True)
    voc = train_dual("vocal")

    rows = []
    for ck in ("loss", "acc"):
        for wt in ("loss", "acc"):
            r = fuse(mert, voc, ck, wt)
            r["ckpt_rule"] = f"val {ck}"
            r["weight_rule"] = f"val {wt}"
            rows.append(r)

    print(f"\n=== MERT Mid + vocal + LID on `{TEST}` "
          f"(balance={args.balance}) ===")
    print(f"{'checkpoint':<12}{'weights':<12}{'alpha':>7}{'w_lid':>8}"
          f"{'music':>9}{'+LID':>9}{'balanced':>10}")
    for r in rows:
        print(f"{r['ckpt_rule']:<12}{r['weight_rule']:<12}{r['alpha']:>7.2f}"
              f"{r['w_lid']:>8.3f}{r['music_only']*100:>8.2f}%"
              f"{r['test_acc']*100:>8.2f}%{r['balanced']*100:>9.2f}%")

    base = next(r for r in rows if r["ckpt_rule"] == "val loss"
                and r["weight_rule"] == "val loss")
    top = max(rows, key=lambda r: r["test_acc"])
    print(f"\nval-loss everywhere: {base['test_acc']*100:.2f}%   "
          f"best rule ({top['ckpt_rule']} ckpt, {top['weight_rule']} weights): "
          f"{top['test_acc']*100:.2f}%   delta {(top['test_acc']-base['test_acc'])*100:+.2f}")

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    json.dump({"rows": rows, "epochs": EPOCHS, "balance": args.balance,
               "architecture": "MERT-95M Mid[6,7,8] 60s + vocal xlsr[12,13,14] + MMS-LID",
               "mert_epoch": {k: mert[k]["epoch"] for k in ("loss", "acc")},
               "vocal_epoch": {k: voc[k]["epoch"] for k in ("loss", "acc")}},
              open(args.out, "w"), indent=2)
    print(f"wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
