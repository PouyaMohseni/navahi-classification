"""
Train the attention/transformer model (src/model_attn.py) on cached MERT features.

Reports file-level majority-vote accuracy alongside window accuracy, since
file-level is what fusion and the final metric use.

Usage:
    python src/train_attn.py --train_split train_g --val_split val_g --epochs 30
"""

import argparse
import json
import os
import random
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import BATCH_SIZE, SEED, EVAL_WINDOW_SIZE, NUM_CLASSES
from dataset_seq import NavahiSeqDataset, class_weights_from
from model_attn import NavahiAttentiveClassifier


def set_seed(s):
    random.seed(s); np.random.seed(s)
    torch.manual_seed(s); torch.cuda.manual_seed_all(s)


def file_mv_acc(logits, labels, fidx):
    ids = np.unique(fidx)
    correct = 0
    for f in ids:
        m = fidx == f
        pred = np.bincount(logits[m].argmax(1), minlength=NUM_CLASSES).argmax()
        correct += int(pred == labels[m][0])
    return correct / len(ids), len(ids)


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    L, Y, F = [], [], []
    for x, y, c, fi in loader:
        logits, _ = model(x.to(device))
        L.append(logits.cpu().numpy()); Y.append(y.numpy()); F.append(fi.numpy())
    L, Y, F = np.concatenate(L), np.concatenate(Y), np.concatenate(F)
    win = float((L.argmax(1) == Y).mean())
    mv, n = file_mv_acc(L, Y, F)
    return win, mv, n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train_split", default="train_g")
    ap.add_argument("--val_split", default="val_g")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--stack_size", type=int, default=EVAL_WINDOW_SIZE)
    ap.add_argument("--batch_size", type=int, default=BATCH_SIZE)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight_decay", type=float, default=0.01)
    ap.add_argument("--d_model", type=int, default=256)
    ap.add_argument("--n_layers", type=int, default=2)
    ap.add_argument("--n_heads", type=int, default=4)
    ap.add_argument("--dropout", type=float, default=0.2)
    ap.add_argument("--layer_dropout", type=float, default=0.0)
    ap.add_argument("--balanced", action="store_true",
                    help="Inverse-frequency class weights (train is 5.8:1 skewed)")
    ap.add_argument("--save_final", action="store_true")
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    set_seed(SEED)
    os.makedirs(args.output, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    tr = NavahiSeqDataset(args.train_split, stack_size=args.stack_size, overlap=False)
    va = NavahiSeqDataset(args.val_split, stack_size=args.stack_size, overlap=True)
    print(f"Train {len(tr)} windows | Val {len(va)} windows")

    trl = DataLoader(tr, batch_size=args.batch_size, shuffle=True, num_workers=2)
    val = DataLoader(va, batch_size=args.batch_size, shuffle=False, num_workers=2)

    cw = class_weights_from(args.train_split).to(device) if args.balanced else None
    if cw is not None:
        print(f"class weights: {np.round(cw.cpu().numpy(), 3)}")

    model = NavahiAttentiveClassifier(
        d_model=args.d_model, n_heads=args.n_heads, n_layers=args.n_layers,
        max_len=max(64, args.stack_size), dropout=args.dropout,
        layer_dropout=args.layer_dropout, class_weights=cw).to(device)
    n_par = sum(p.numel() for p in model.parameters())
    print(f"parameters: {n_par/1e6:.2f}M")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr,
                            weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=args.lr, total_steps=args.epochs * max(1, len(trl)),
        pct_start=0.2)

    ckpt = os.path.join(args.output, "best_model.pt")
    best, hist = 0.0, []
    for ep in range(1, args.epochs + 1):
        model.train()
        corr = n = 0
        for x, y, c, _ in trl:
            x, y, c = x.to(device), y.to(device), c.to(device)
            opt.zero_grad()
            logits, cp = model(x)
            loss, _, _ = model.compute_loss(logits, cp, y, c)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step()
            corr += (logits.argmax(1) == y).sum().item(); n += len(x)

        win, mv, nf = evaluate(model, val, device)
        hist.append({"epoch": ep, "train_acc": corr / n, "val_win": win, "val_mv": mv})
        print(f"Epoch {ep:02d}/{args.epochs}  train_acc={corr/n:.4f}  "
              f"val_win={win:.4f}  val_file_mv={mv:.4f} ({nf} files)", flush=True)

        if args.save_final:
            if ep == args.epochs:
                torch.save({"model_state": model.state_dict(), "args": vars(args),
                            "epoch": ep}, ckpt)
                print(f"  --> saved FINAL epoch {ep}")
        elif mv > best:
            best = mv
            torch.save({"model_state": model.state_dict(), "args": vars(args),
                        "epoch": ep, "val_mv": mv}, ckpt)
            print(f"  --> saved (val_file_mv={mv:.4f})")

    lw = model.layer_weights()
    print(f"\nlearned MERT layer weights: {np.round(lw, 3)}")
    print(f"top layers: {list(np.argsort(lw)[::-1][:5])}")
    if not args.save_final:
        print(f"best val file-MV: {best:.4f}")

    with open(os.path.join(args.output, "results.json"), "w") as f:
        json.dump({"history": hist, "best_val_mv": best,
                   "layer_weights": lw.tolist(), "params": n_par,
                   "args": vars(args)}, f, indent=2)


if __name__ == "__main__":
    main()
