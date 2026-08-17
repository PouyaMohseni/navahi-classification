"""
Reproduce the experiments of the Navāhī paper, under both the original protocol
and the corrected one.

Paper: "Navāhī: A Geo-Tagged Dataset for Regional Music Classification".
Method (§3): MERT embeddings of 5 s segments, layers [6,7,8]; twelve segments
concatenated to 60 s; MLP 27648→1024→256→128→32 with dropout 0.2/0.4 on the
last two hidden layers; two heads (8-way softmax, 2-d coordinate regression);
loss L_cls + λ·L_reg with a 2.5:1 class-to-regression ratio and λ=1; Adam,
lr 2e-5, batch 32, 10 epochs; checkpoint = highest validation classification
accuracy; 5 s sliding window at validation/test.

Tables reproduced:
  3  main result                                    (--table 3)
  4  input duration 5-120 s                          (--table 4)
  5  class-imbalance mitigation                      (--table 5)
  6  backbone x layer depth x lambda                 (--table 6)

Two protocols, selected with --protocol:

  original   train on `train`, select the checkpoint on `val`, report on
             `test`. This is what the paper did. Note `val` shares 100% of its
             albums with `train`, so the selection signal is leaky.

  corrected  train on `train_g`, select on the album/artist-disjoint `val_g`,
             report on `test`. Same data volume for the model, honest
             selection.

Reporting `test` (201 tracks) rather than `test_simplified` (153): the latter
applies a `Select` filter whose criterion is undocumented, and the same model
scores 83.66% on it versus 70.85% on the full split.

Usage:
    python src/reproduce_paper.py --table 3 --protocol original
    python src/reproduce_paper.py --table 4 --protocol corrected --out results/t4.json
"""

import argparse
import json
import os
import random
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader, WeightedRandomSampler, Subset

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as cfg
from config import BATCH_SIZE, SEED, NUM_CLASSES, CLASS_NAMES
from dataset import NavahiDataset, _load_split_metadata
from model import NavahiClassifier
from evaluate import compute_metrics

# 5 s per segment, so a duration in seconds is stack_size * 5.
DURATIONS = [5, 10, 15, 20, 30, 40, 60, 90, 120]
LAYER_SETS = {"Low": [3, 4, 5], "Mid": [6, 7, 8], "High": [9, 10, 11]}
BACKBONES = {
    # name -> (features dir env default, n_hidden_states)
    "MERT": "/lustre07/scratch/pmohseni/navahi-features",
    "Music2vec": "/lustre07/scratch/pmohseni/navahi-features-music2vec",
    # MusicHuBERT is cited via the MERT paper but is not publicly released on
    # the Hub; Table 6's third backbone cannot be reproduced.
}


def set_seed(s=SEED):
    random.seed(s); np.random.seed(s)
    torch.manual_seed(s); torch.cuda.manual_seed_all(s)


def _loaders(train_ds, val_ds, balance, batch_size):
    """Paper Table 5: none / class weight / balanced loader / sub-sampled."""
    labels = np.array([s[2] for s in train_ds.samples])
    class_w = None
    if balance == "class_weight":
        cnt = np.bincount(labels, minlength=NUM_CLASSES).astype(float)
        w = cnt.sum() / (NUM_CLASSES * np.maximum(cnt, 1))
        class_w = torch.tensor(w / w.mean(), dtype=torch.float32)
        tl = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    elif balance == "loader":
        cnt = np.bincount(labels, minlength=NUM_CLASSES).astype(float)
        sw = (1.0 / np.maximum(cnt, 1))[labels]
        sampler = WeightedRandomSampler(torch.tensor(sw, dtype=torch.double),
                                        num_samples=len(labels), replacement=True)
        tl = DataLoader(train_ds, batch_size=batch_size, sampler=sampler)
    elif balance == "subsample":
        rng = np.random.default_rng(SEED)
        n = int(np.bincount(labels, minlength=NUM_CLASSES).min())
        idx = np.concatenate([rng.choice(np.where(labels == c)[0], n, replace=False)
                              for c in range(NUM_CLASSES) if (labels == c).sum()])
        tl = DataLoader(Subset(train_ds, idx.tolist()), batch_size=batch_size, shuffle=True)
    else:
        tl = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    return tl, DataLoader(val_ds, batch_size=batch_size, shuffle=False), class_w


@torch.no_grad()
def _eval(model, loader, device):
    """
    Window-level metrics plus track-level majority vote.

    The two differ a lot here, and the paper does not state which it reports:
    it evaluates with a 5 s sliding window, so every window is a sample, but a
    regional label belongs to a track. `mv_acc` aggregates windows per track.
    """
    model.eval()
    L, Y, CP, CT, F = [], [], [], [], []
    for x, y, c, fi in loader:
        lo, cp = model(x.to(device))
        L.append(lo.cpu()); Y.append(y); CP.append(cp.cpu()); CT.append(c); F.append(fi)
    L, Y = torch.cat(L), torch.cat(Y)
    m = compute_metrics(L, Y, torch.cat(CP), torch.cat(CT))
    lo_np, y_np, f_np = L.numpy(), Y.numpy(), torch.cat(F).numpy()
    ids = np.unique(f_np)
    fp = np.array([np.bincount(lo_np[f_np == f].argmax(1),
                               minlength=NUM_CLASSES).argmax() for f in ids])
    fy = np.array([y_np[f_np == f][0] for f in ids])
    m["mv_acc"] = float((fp == fy).mean())
    m["mv_balanced"] = float(np.mean([(fp[fy == c] == c).mean()
                                      for c in range(NUM_CLASSES) if (fy == c).sum()]))
    m["n_files"] = int(len(ids))
    return m


def run_one(features_dir, layers, stack_size, lam, balance, protocol,
            test_split="test", epochs=10, lr=2e-5, cls_weight=2.5,
            batch_size=BATCH_SIZE, device=None):
    """Train one configuration and evaluate it. Returns a metrics dict."""
    cfg.FEATURES_DIR = features_dir
    import dataset as ds_mod
    ds_mod.FEATURES_DIR = features_dir

    tr_split, va_split = ("train", "val") if protocol == "original" else ("train_g", "val_g")
    set_seed()
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_ds = ds_mod.NavahiDataset(tr_split, stack_size=stack_size, overlap=False,
                                    time_indices=layers)
    val_ds = ds_mod.NavahiDataset(va_split, stack_size=stack_size, overlap=True,
                                  time_indices=layers)
    test_sets = {}
    for ts in (["test", "test_simplified"] if test_split == "both" else [test_split]):
        test_sets[ts] = ds_mod.NavahiDataset(ts, stack_size=stack_size, overlap=True,
                                             time_indices=layers)
    if len(train_ds) == 0 or all(len(d) == 0 for d in test_sets.values()):
        return None

    tl, vl, class_w = _loaders(train_ds, val_ds, balance, batch_size)
    tsls = {k: DataLoader(v, batch_size=batch_size, shuffle=False)
            for k, v in test_sets.items()}

    input_dim = int(train_ds[0][0].shape[0])
    torch.manual_seed(SEED)
    model = NavahiClassifier(input_dim=input_dim, lambda_reg=lam,
                             cls_weight=cls_weight).to(device)
    if class_w is not None:
        model.cls_loss_fn = torch.nn.CrossEntropyLoss(weight=class_w.to(device))
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=0)

    best_acc, best_state = -1.0, None
    for ep in range(1, epochs + 1):
        model.train()
        for x, y, c, _ in tl:
            x, y, c = x.to(device), y.to(device), c.to(device)
            opt.zero_grad()
            lo, cp = model(x)
            loss, _, _ = model.compute_loss(lo, cp, y, c)
            loss.backward()
            opt.step()
        m = _eval(model, vl, device)
        if m["acc"] > best_acc:          # paper: checkpoint by best val accuracy
            best_acc = m["acc"]
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)

    out = {"val_acc": best_acc, "input_dim": input_dim,
           "n_train_windows": len(train_ds)}
    for k, dl in tsls.items():
        for mk, mv in _eval(model, dl, device).items():
            out[f"{k}:{mk}"] = mv
    return out


def _fmt(m, ts="test"):
    p = f"{ts}:"
    return (f"[{ts}] win {m[p+'acc']*100:6.2f}  TRACK-MV {m[p+'mv_acc']*100:6.2f}  "
            f"bal {m[p+'balanced_acc']*100:6.2f}  top2 {m[p+'top2_acc']*100:6.2f}  "
            f"P {m[p+'precision']*100:6.2f}  R {m[p+'recall']*100:6.2f}  "
            f"F1 {m[p+'f1']*100:6.2f}  MSE {m[p+'reg_mse']:.3f}  R2 {m[p+'reg_r2']:.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--table", type=int, required=True, choices=[3, 4, 5, 6])
    ap.add_argument("--protocol", default="original", choices=["original", "corrected"])
    ap.add_argument("--test_split", default="both",
                    choices=["test", "test_simplified", "both"])
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    MERT = BACKBONES["MERT"]
    rows = []
    print(f"table {args.table} | protocol {args.protocol} | test split {args.test_split}\n",
          flush=True)

    if args.table == 3:
        m = run_one(MERT, LAYER_SETS["Mid"], 12, 1.0, "none", args.protocol, args.test_split)
        print(f"paper Table 3 (MERT Mid, 60 s, lambda=1): {_fmt(m)}", flush=True)
        print("  paper reported: acc 74.80  bal 72.97  top2 86.12  P 75.53  R 72.97  F1 73.26")
        rows.append({"config": "table3", **m})

    elif args.table == 4:
        print(f"{'seconds':>8} {'stack':>6}  metrics", flush=True)
        for sec in DURATIONS:
            st = sec // 5
            m = run_one(MERT, LAYER_SETS["Mid"], st, 1.0, "none", args.protocol, args.test_split)
            if m is None:
                print(f"{sec:>8} {st:>6}  (no data)", flush=True); continue
            print(f"{sec:>8} {st:>6}  {_fmt(m)}", flush=True)
            rows.append({"seconds": sec, "stack": st, **m})

    elif args.table == 5:
        for bal, name in [("none", "No Balance"), ("class_weight", "Class Weight"),
                          ("loader", "Data Loader Balance"), ("subsample", "Sub-sampled Train Set")]:
            m = run_one(MERT, LAYER_SETS["Mid"], 12, 1.0, bal, args.protocol, args.test_split)
            print(f"{name:<24} {_fmt(m)}", flush=True)
            rows.append({"balance": name, **m})

    elif args.table == 6:
        for bname, bdir in BACKBONES.items():
            if not os.path.isdir(bdir):
                print(f"{bname}: features missing at {bdir} — skipped", flush=True)
                continue
            for lname, layers in LAYER_SETS.items():
                for lam in [0.0, 0.5, 1.0]:
                    m = run_one(bdir, layers, 12, lam, "none", args.protocol, args.test_split)
                    if m is None:
                        continue
                    print(f"{bname:<10} {lname:<5} lam={lam:<4} {_fmt(m)}", flush=True)
                    rows.append({"backbone": bname, "layers": lname, "lambda": lam, **m})
        print("\nNote: MusicHuBERT (paper's third backbone) is not publicly "
              "released on the Hub and cannot be reproduced.")

    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w") as f:
            json.dump({"table": args.table, "protocol": args.protocol,
                       "test_split": args.test_split, "rows": rows}, f, indent=2)
        print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
