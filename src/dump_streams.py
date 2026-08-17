"""
Cache window-level logits for an arbitrary set of streams.

dump_logits.py assumes one MERT stream plus vocal checkpoints read through
NavahiVocalDataset (which looks for <stem>_vocal.npy under FEATURES_DUAL_DIR).
The raw-audio vocal stream is a plain NavahiDataset over a *different*
FEATURES_DIR, so it cannot be expressed there. This takes explicit
(name, checkpoint, features_dir, layers) triples instead.

Streams are asserted to share window ordering, since fusion combines them
element-wise.

Usage:
    python src/dump_streams.py --split val_g --out logits/val_g.npz \
        --stream mert:$SCRATCH/navahi-checkpoints-grouped/best_model.pt:$SCRATCH/navahi-features:6,7,8 \
        --stream xlsrraw:$SCRATCH/navahi-newfeat/xlsrraw_low/best_model.pt:$SCRATCH/navahi-features-xlsr-raw:6,7,8
"""

import argparse
import json
import os
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config
from config import BATCH_SIZE, EVAL_WINDOW_SIZE, VALID_SPLITS
from model import NavahiClassifier


def _infer(model, ds, device):
    loader = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=False)
    ll, la, lf = [], [], []
    with torch.no_grad():
        for x, labels, _, fidx in loader:
            logits, _ = model(x.to(device))
            ll.append(logits.cpu()); la.append(labels); lf.append(fidx)
    return (torch.cat(ll).numpy(), torch.cat(la).numpy(), torch.cat(lf).numpy())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test_simplified", choices=VALID_SPLITS)
    ap.add_argument("--stack_size", type=int, default=EVAL_WINDOW_SIZE)
    ap.add_argument("--stream", action="append", required=True,
                    help="name:ckpt:features_dir:l1,l2,l3")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}  |  split {args.split}")

    store, meta = {}, {}
    ref_labels = ref_fidx = None

    for spec in args.stream:
        name, ckpt_path, feat_dir, layers = spec.split(":")
        layers = [int(x) for x in layers.split(",")]

        # NavahiDataset resolves features through config.FEATURES_DIR at
        # construction time, so point it at this stream's directory first.
        config.FEATURES_DIR = feat_dir
        import dataset as ds_mod
        ds_mod.FEATURES_DIR = feat_dir
        ds = ds_mod.NavahiDataset(args.split, stack_size=args.stack_size,
                                  overlap=True, time_indices=layers)

        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        model = NavahiClassifier(input_dim=ckpt["input_dim"]).to(device)
        model.load_state_dict(ckpt["model_state"])
        model.eval()

        logits, labels, fidx = _infer(model, ds, device)
        if ref_labels is None:
            ref_labels, ref_fidx = labels, fidx
        else:
            assert np.array_equal(labels, ref_labels), f"{name}: label order differs"
            assert np.array_equal(fidx, ref_fidx), f"{name}: file index order differs"
        store[name] = logits.astype(np.float32)
        meta[name] = {"ckpt": ckpt_path, "features": feat_dir, "layers": layers,
                      "epoch": ckpt.get("epoch")}
        print(f"  {name:12s} {logits.shape}  ({len(np.unique(fidx))} files)  "
              f"layers={layers}")

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    np.savez_compressed(args.out, labels=ref_labels, fidx=ref_fidx, **store)
    with open(os.path.splitext(args.out)[0] + "_meta.json", "w") as f:
        json.dump({"split": args.split, "streams": meta}, f, indent=2, default=str)
    print(f"\nSaved {len(store)} streams -> {args.out}")


if __name__ == "__main__":
    main()
