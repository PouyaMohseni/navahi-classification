"""
Cache window-level logits for every stream to a single .npz.

Inference is the expensive part of fusion analysis and it never changes once
the checkpoints are fixed, so run it once per split and iterate on the fusion
maths on CPU afterwards (see src/fusion_analysis.py).

Streams dumped:
  mert          — full-instrumental MERT single-stream checkpoint
  vocal_run_XX  — every vocal grid checkpoint in --vocal_dir
  drums_run_XX / melodic_run_XX — optional, if --triple_dir is given

All streams are asserted to share window ordering (same labels, same file
indices), because downstream fusion combines them element-wise.

Usage:
    python src/dump_logits.py --split val \
        --mert_ckpt $SCRATCH/navahi-checkpoints-v5/best_model.pt \
        --vocal_dir $SCRATCH/navahi-vocal-gs \
        --out       logits/val.npz
"""

import argparse
import json
import os
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import BATCH_SIZE, EVAL_WINDOW_SIZE, FEATURE_DIM
from dataset import NavahiDataset
from dataset_vocal import NavahiVocalDataset
from dataset_triple import NavahiDrumsDataset, NavahiMelodicDataset
from model import NavahiClassifier

VOCAL_INPUT_DIM = 36864


def _infer(model, ds, device):
    loader = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=False)
    ll, la, lf = [], [], []
    with torch.no_grad():
        for x, labels, _, fidx in loader:
            logits, _ = model(x.to(device))
            ll.append(logits.cpu())
            la.append(labels)
            lf.append(fidx)
    return (torch.cat(ll).numpy(),
            torch.cat(la).numpy(),
            torch.cat(lf).numpy())


def _load_model(ckpt_path, device, default_input_dim):
    ckpt  = torch.load(ckpt_path, map_location=device, weights_only=False)
    model = NavahiClassifier(input_dim=ckpt.get("input_dim", default_input_dim)).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model


def _run_params(run_dir):
    json_path = os.path.join(run_dir, "results.json")
    if not os.path.exists(json_path):
        return {}
    with open(json_path) as f:
        return json.load(f).get("params", {})


def _collect(run_dir, prefix=None):
    return sorted(
        d for d in os.listdir(run_dir)
        if (prefix is None or d.startswith(prefix))
        and os.path.isdir(os.path.join(run_dir, d))
        and os.path.exists(os.path.join(run_dir, d, "best_model.pt"))
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test_simplified",
                    choices=["train", "val", "test", "test_simplified"])
    ap.add_argument("--mert_ckpt", required=True)
    ap.add_argument("--vocal_dir", required=True)
    ap.add_argument("--triple_dir", default=None,
                    help="Optional dir with drums_run_XX/ and melodic_run_XX/")
    ap.add_argument("--stack_size", type=int, default=EVAL_WINDOW_SIZE)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}  |  Split: {args.split}")

    store, meta = {}, {}
    ref_labels = ref_fidx = None

    def _add(name, logits, labels, fidx, params):
        nonlocal ref_labels, ref_fidx
        if ref_labels is None:
            ref_labels, ref_fidx = labels, fidx
        else:
            # Fusion combines streams element-wise, so ordering must match exactly.
            assert len(labels) == len(ref_labels), (
                f"{name}: {len(labels)} windows vs reference {len(ref_labels)}")
            assert np.array_equal(labels, ref_labels), f"{name}: label order differs"
            assert np.array_equal(fidx, ref_fidx), f"{name}: file index order differs"
        store[name] = logits.astype(np.float32)
        meta[name] = params
        print(f"  {name:18s} {logits.shape}  ({len(np.unique(fidx))} files)")

    print("\nMERT (full instrumental):")
    model = _load_model(args.mert_ckpt, device, FEATURE_DIM)
    ds = NavahiDataset(args.split, stack_size=args.stack_size, overlap=True)
    _add("mert", *_infer(model, ds, device), {"ckpt": args.mert_ckpt})

    print("\nVocal runs:")
    for rn in _collect(args.vocal_dir):
        p = _run_params(os.path.join(args.vocal_dir, rn))
        layers = p.get("layers", [6, 7, 8])
        if isinstance(layers, str):
            layers = json.loads(layers)
        model = _load_model(os.path.join(args.vocal_dir, rn, "best_model.pt"),
                            device, VOCAL_INPUT_DIM)
        ds = NavahiVocalDataset(args.split, stack_size=args.stack_size,
                                overlap=True, vocal_indices=layers)
        _add(f"vocal_{rn}", *_infer(model, ds, device), p)

    if args.triple_dir:
        for stream, ds_class in [("drums", NavahiDrumsDataset),
                                 ("melodic", NavahiMelodicDataset)]:
            print(f"\n{stream.capitalize()} runs:")
            for rn in _collect(args.triple_dir, stream + "_run_"):
                p = _run_params(os.path.join(args.triple_dir, rn))
                model = _load_model(os.path.join(args.triple_dir, rn, "best_model.pt"),
                                    device, FEATURE_DIM)
                ds = ds_class(args.split, stack_size=args.stack_size, overlap=True,
                              mert_indices=p.get("layers", [6, 7, 8]))
                _add(rn, *_infer(model, ds, device), p)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    np.savez_compressed(args.out, labels=ref_labels, fidx=ref_fidx,
                        stream_names=np.array(sorted(store)), **store)
    with open(os.path.splitext(args.out)[0] + "_meta.json", "w") as f:
        json.dump({"split": args.split, "stack_size": args.stack_size,
                   "n_windows": int(len(ref_labels)),
                   "n_files": int(len(np.unique(ref_fidx))),
                   "streams": meta}, f, indent=2, default=str)

    print(f"\nSaved {len(store)} streams x {len(ref_labels)} windows -> {args.out}")


if __name__ == "__main__":
    main()
