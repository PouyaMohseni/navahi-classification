"""
Three-stream late fusion: melodic MERT + drums MERT + vocal wav2vec2.

Evaluates every combination of (melodic_run × drums_run × vocal_run)
across 18 fusion strategies and reports the top results.

Streams:
  melodic — bass+other from Demucs → MERT → (N_segs, 13, 768)
  drums   — drums stem from Demucs → MERT → (N_segs, 13, 768)
  vocal   — vocals stem from Demucs → wav2vec2-xlsr-53 → (N_segs, 25, 1024)

Usage:
    python src/late_fusion_3stream_eval.py \
        --melodic_dir $SCRATCH/navahi-triple-gs \
        --drums_dir   $SCRATCH/navahi-triple-gs \
        --vocal_dir   $SCRATCH/navahi-vocal-gs \
        --split       test_simplified
"""

import argparse
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import (balanced_accuracy_score,
                              precision_score, recall_score, f1_score)
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import BATCH_SIZE, EVAL_WINDOW_SIZE, FEATURE_DIM, CLASS_NAMES, NUM_CLASSES
from dataset_triple import NavahiMelodicDataset, NavahiDrumsDataset
from dataset_vocal import NavahiVocalDataset
from model import NavahiClassifier


def _infer(model, ds, device):
    loader = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=False)
    ll, la, lf = [], [], []
    with torch.no_grad():
        for x, labels, _, fidx in loader:
            logits, _ = model(x.to(device))
            ll.append(logits.cpu()); la.append(labels); lf.append(fidx)
    return torch.cat(ll), torch.cat(la).numpy(), torch.cat(lf).numpy()


def _mv(preds, labels, fidx):
    fp, fl = [], []
    for fid in np.unique(fidx):
        m = fidx == fid
        fp.append(np.bincount(preds[m], minlength=8).argmax())
        fl.append(labels[m][0])
    return float(np.mean(np.array(fp) == np.array(fl))), len(fl)


def fuse3(ml, dl, vl, labels, fidx):
    """
    Apply 18 fusion strategies to 3 logit tensors.
    ml=melodic, dl=drums, vl=vocal; all shape (N, 8).
    Returns {strategy: (mv_acc, n_files)}.
    """
    mn = ml.numpy()
    dn = dl.numpy()
    vn = vl.numpy()
    mp = F.softmax(ml, dim=1).numpy()
    dp = F.softmax(dl, dim=1).numpy()
    vp = F.softmax(vl, dim=1).numpy()
    m_pred = mn.argmax(1)
    d_pred = dn.argmax(1)
    v_pred = vn.argmax(1)

    out = {}

    # ── Single-stream baselines ───────────────────────────────────────────────
    out["01_melodic_only"] = _mv(m_pred, labels, fidx)
    out["02_drums_only"]   = _mv(d_pred, labels, fidx)
    out["03_vocal_only"]   = _mv(v_pred, labels, fidx)

    # ── 2-stream pairs (equal logit avg) ─────────────────────────────────────
    out["04_mel_dr"]  = _mv((0.5*mn + 0.5*dn).argmax(1), labels, fidx)
    out["05_mel_vo"]  = _mv((0.5*mn + 0.5*vn).argmax(1), labels, fidx)
    out["06_dr_vo"]   = _mv((0.5*dn + 0.5*vn).argmax(1), labels, fidx)

    # ── 3-way logit weighted average ─────────────────────────────────────────
    # weights: (melodic, drums, vocal)
    weight_configs = [
        ((1/3, 1/3, 1/3), "07_equal_3"),
        ((0.5, 0.25, 0.25), "08_w50m_25d_25v"),
        ((0.25, 0.25, 0.5), "09_w25m_25d_50v"),
        ((0.4, 0.2, 0.4),   "10_w40m_20d_40v"),
        ((0.5, 0.1, 0.4),   "11_w50m_10d_40v"),
        ((0.6, 0.1, 0.3),   "12_w60m_10d_30v"),
        ((0.3, 0.1, 0.6),   "13_w30m_10d_60v"),
        ((0.45, 0.1, 0.45), "14_w45m_10d_45v"),
    ]
    for (wm, wd, wv), tag in weight_configs:
        out[tag] = _mv((wm*mn + wd*dn + wv*vn).argmax(1), labels, fidx)

    # ── Probability-based ─────────────────────────────────────────────────────
    out["15_softmax_avg_3"]  = _mv((mp + dp + vp).argmax(1),    labels, fidx)
    out["16_softmax_prod_3"] = _mv((mp * dp * vp).argmax(1),    labels, fidx)

    # ── Max confidence per window ─────────────────────────────────────────────
    best_conf = np.stack([mp.max(1), dp.max(1), vp.max(1)], axis=1).argmax(1)
    chosen    = np.where(best_conf == 0, m_pred, np.where(best_conf == 1, d_pred, v_pred))
    out["17_max_conf_3"] = _mv(chosen, labels, fidx)

    # ── Equal vote (3 models each cast one window vote) ───────────────────────
    comb_p = np.concatenate([m_pred, d_pred, v_pred])
    comb_f = np.concatenate([fidx,   fidx,   fidx])
    comb_l = np.concatenate([labels, labels, labels])
    out["18_vote_equal_3"] = _mv(comb_p, comb_l, comb_f)

    # ── 3-way Borda count ─────────────────────────────────────────────────────
    fp, fl = [], []
    for fid in np.unique(fidx):
        m = fidx == fid
        mr = np.argsort(np.argsort(mn[m].mean(0)))
        dr = np.argsort(np.argsort(dn[m].mean(0)))
        vr = np.argsort(np.argsort(vn[m].mean(0)))
        fp.append((mr + dr + vr).argmax())
        fl.append(labels[m][0])
    out["19_borda_3"] = (float(np.mean(np.array(fp) == np.array(fl))), len(fl))

    return out


def _fuse3_one(strategy, ml, dl, vl, labels, fidx):
    """Apply a single strategy, return (file_preds, file_labels)."""
    mn, dn, vn = ml.numpy(), dl.numpy(), vl.numpy()
    mp = F.softmax(ml, dim=1).numpy()
    dp = F.softmax(dl, dim=1).numpy()
    vp = F.softmax(vl, dim=1).numpy()
    m_pred, d_pred, v_pred = mn.argmax(1), dn.argmax(1), vn.argmax(1)

    if strategy == "01_melodic_only":
        w_p, w_f, w_l = m_pred, fidx, labels
    elif strategy == "02_drums_only":
        w_p, w_f, w_l = d_pred, fidx, labels
    elif strategy == "03_vocal_only":
        w_p, w_f, w_l = v_pred, fidx, labels
    elif strategy == "04_mel_dr":
        w_p, w_f, w_l = (0.5*mn + 0.5*dn).argmax(1), fidx, labels
    elif strategy == "05_mel_vo":
        w_p, w_f, w_l = (0.5*mn + 0.5*vn).argmax(1), fidx, labels
    elif strategy == "06_dr_vo":
        w_p, w_f, w_l = (0.5*dn + 0.5*vn).argmax(1), fidx, labels
    elif strategy.startswith("07_equal_3"):
        w_p, w_f, w_l = (mn + dn + vn).argmax(1), fidx, labels
    elif strategy.startswith("0") or strategy.startswith("1"):
        # Parse weight tags like "08_w50m_25d_25v"
        parts = strategy.split("_")
        wm = int(parts[1][1:-1]) / 100
        wd = int(parts[2][1:-1]) / 100
        wv = int(parts[3][1:-1]) / 100
        w_p, w_f, w_l = (wm*mn + wd*dn + wv*vn).argmax(1), fidx, labels
    elif strategy == "15_softmax_avg_3":
        w_p, w_f, w_l = (mp + dp + vp).argmax(1), fidx, labels
    elif strategy == "16_softmax_prod_3":
        w_p, w_f, w_l = (mp * dp * vp).argmax(1), fidx, labels
    elif strategy == "17_max_conf_3":
        best_conf = np.stack([mp.max(1), dp.max(1), vp.max(1)], axis=1).argmax(1)
        w_p = np.where(best_conf == 0, m_pred, np.where(best_conf == 1, d_pred, v_pred))
        w_f, w_l = fidx, labels
    elif strategy == "18_vote_equal_3":
        w_p = np.concatenate([m_pred, d_pred, v_pred])
        w_f = np.concatenate([fidx,   fidx,   fidx])
        w_l = np.concatenate([labels, labels, labels])
    elif strategy == "19_borda_3":
        fp, fl = [], []
        for fid in np.unique(fidx):
            m = fidx == fid
            mr = np.argsort(np.argsort(mn[m].mean(0)))
            dr = np.argsort(np.argsort(dn[m].mean(0)))
            vr = np.argsort(np.argsort(vn[m].mean(0)))
            fp.append((mr + dr + vr).argmax()); fl.append(labels[m][0])
        return np.array(fp), np.array(fl)
    else:
        raise ValueError(f"Unknown strategy: {strategy}")

    fp, fl = [], []
    for fid in np.unique(w_f):
        m = w_f == fid
        fp.append(np.bincount(w_p[m], minlength=8).argmax())
        fl.append(w_l[m][0])
    return np.array(fp), np.array(fl)


def _detailed_report(file_preds, file_labels, split, strategy, mel_run, dr_run, vo_run):
    acc  = (file_preds == file_labels).mean()
    bal  = balanced_accuracy_score(file_labels, file_preds)
    prec = precision_score(file_labels, file_preds, average="macro", zero_division=0)
    rec  = recall_score(file_labels,  file_preds, average="macro", zero_division=0)
    f1   = f1_score(file_labels,      file_preds, average="macro", zero_division=0)

    print(f"\n{'='*65}")
    print(f"Detailed 3-stream report — {split}")
    print(f"  melodic={mel_run}  drums={dr_run}  vocal={vo_run}")
    print(f"  strategy={strategy}")
    print(f"{'='*65}")
    print(f"  Files:          {len(file_labels)}")
    print(f"  Accuracy:       {acc:.4f}  ({acc*100:.2f}%)")
    print(f"  Balanced Acc:   {bal:.4f}  ({bal*100:.2f}%)")
    print(f"  Precision:      {prec:.4f}  (macro)")
    print(f"  Recall:         {rec:.4f}  (macro)")
    print(f"  F1:             {f1:.4f}  (macro)")
    print(f"\n  Per-class accuracy (majority vote):")
    for c in range(NUM_CLASSES):
        mask = file_labels == c
        if mask.sum() == 0:
            continue
        cls_acc = (file_preds[mask] == c).mean()
        print(f"    {CLASS_NAMES[c]:<35} {cls_acc*100:5.1f}%  (n={mask.sum()})")
    print(f"{'='*65}")


def load_model(ckpt_path, device, default_input_dim):
    ckpt  = torch.load(ckpt_path, map_location=device, weights_only=False)
    model = NavahiClassifier(input_dim=ckpt.get("input_dim", default_input_dim)).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model, ckpt


def _collect_runs(run_dir, stream_filter=None):
    """Return sorted list of run subdirs containing best_model.pt."""
    if stream_filter:
        prefix = stream_filter + "_run_"
        return sorted(
            d for d in os.listdir(run_dir)
            if d.startswith(prefix)
            and os.path.exists(os.path.join(run_dir, d, "best_model.pt"))
        )
    return sorted(
        d for d in os.listdir(run_dir)
        if os.path.isdir(os.path.join(run_dir, d))
        and os.path.exists(os.path.join(run_dir, d, "best_model.pt"))
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--melodic_dir", required=True,
                        help="Dir with melodic_run_XX/ subdirs from train_triple_grid.py")
    parser.add_argument("--drums_dir",   required=True,
                        help="Dir with drums_run_XX/ subdirs from train_triple_grid.py")
    parser.add_argument("--vocal_dir",   required=True,
                        help="Dir with run_XX/ subdirs from train_vocal_grid.py")
    parser.add_argument("--split",       default="test_simplified",
                        choices=["train", "val", "test", "test_simplified"])
    parser.add_argument("--stack_size",  type=int, default=EVAL_WINDOW_SIZE)
    parser.add_argument("--top",         type=int, default=20)
    parser.add_argument("--detail",      action="store_true")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}  |  Split: {args.split}")

    melodic_runs = _collect_runs(args.melodic_dir, "melodic")
    drums_runs   = _collect_runs(args.drums_dir,   "drums")
    vocal_runs   = _collect_runs(args.vocal_dir)

    print(f"Melodic runs: {len(melodic_runs)}  "
          f"Drums runs: {len(drums_runs)}  "
          f"Vocal runs: {len(vocal_runs)}")

    # ── Pre-compute all logits ────────────────────────────────────────────────
    def _get_logits_mert(run_dir_path, ds_class, run_name):
        ckpt_path = os.path.join(run_dir_path, run_name, "best_model.pt")
        json_path = os.path.join(run_dir_path, run_name, "results.json")
        params = {}
        if os.path.exists(json_path):
            with open(json_path) as f:
                params = json.load(f).get("params", {})
        layers = params.get("layers", [6, 7, 8])
        model, _ = load_model(ckpt_path, device, FEATURE_DIM)
        ds = ds_class(args.split, stack_size=args.stack_size, overlap=True,
                      mert_indices=layers)
        logits, labels, fidx = _infer(model, ds, device)
        return logits, labels, fidx, params

    def _get_logits_vocal(vocal_dir_path, run_name):
        ckpt_path = os.path.join(vocal_dir_path, run_name, "best_model.pt")
        json_path = os.path.join(vocal_dir_path, run_name, "results.json")
        params = {}
        if os.path.exists(json_path):
            with open(json_path) as f:
                params = json.load(f).get("params", {})
        vocal_layers = params.get("layers", [6, 7, 8])
        if isinstance(vocal_layers, str):
            import ast; vocal_layers = ast.literal_eval(vocal_layers)
        model, _ = load_model(ckpt_path, device, 36864)
        ds = NavahiVocalDataset(args.split, stack_size=args.stack_size,
                                 overlap=True, vocal_indices=vocal_layers)
        logits, labels, fidx = _infer(model, ds, device)
        return logits, labels, fidx, params

    print("\nRunning melodic inference...")
    mel_cache = {}
    ref_labels, ref_fidx = None, None
    for rn in melodic_runs:
        logits, labels, fidx, params = _get_logits_mert(args.melodic_dir,
                                                         NavahiMelodicDataset, rn)
        mel_cache[rn] = (logits, params)
        if ref_labels is None:
            ref_labels, ref_fidx = labels, fidx
        print(f"  {rn}: {len(np.unique(fidx))} files")

    print("\nRunning drums inference...")
    dr_cache = {}
    for rn in drums_runs:
        logits, labels, fidx, params = _get_logits_mert(args.drums_dir,
                                                          NavahiDrumsDataset, rn)
        dr_cache[rn] = (logits, params)
        print(f"  {rn}: {len(np.unique(fidx))} files")

    print("\nRunning vocal inference...")
    vo_cache = {}
    for rn in vocal_runs:
        logits, labels, fidx, params = _get_logits_vocal(args.vocal_dir, rn)
        vo_cache[rn] = (logits, params)
        print(f"  {rn}: {len(np.unique(fidx))} files")

    # ── Evaluate all combinations ─────────────────────────────────────────────
    print("\nEvaluating combinations...")
    all_rows = []

    for mel_run, (ml, mel_p) in mel_cache.items():
        for dr_run, (dl, dr_p) in dr_cache.items():
            for vo_run, (vl, vo_p) in vo_cache.items():
                # alignment check
                if not (len(ml) == len(dl) == len(vl)):
                    continue

                strats = fuse3(ml, dl, vl, ref_labels, ref_fidx)
                for strat, (acc, n_files) in strats.items():
                    all_rows.append({
                        "mel_run": mel_run, "dr_run": dr_run, "vo_run": vo_run,
                        "mel_layers": mel_p.get("layer_name", "?"),
                        "dr_layers":  dr_p.get("layer_name",  "?"),
                        "vo_layers":  vo_p.get("layer_name",  "?"),
                        "strategy": strat,
                        "mv_acc": acc, "n_files": n_files,
                    })

    if not all_rows:
        print("No results — check that all run directories have best_model.pt files.")
        return

    all_rows.sort(key=lambda r: r["mv_acc"], reverse=True)

    hdr = (f"{'Mel':>14} {'Dr':>14} {'Vo':>8}  "
           f"{'Strategy':<22} {'MV Acc':>9}")
    print(f"\nTop {args.top} results (split={args.split}):")
    print(hdr)
    print("─" * len(hdr))
    for r in all_rows[:args.top]:
        print(f"{r['mel_run']:>14} {r['dr_run']:>14} {r['vo_run']:>8}  "
              f"{r['strategy']:<22} {r['mv_acc']:>8.4f}  ({r['mv_acc']*100:.2f}%)")

    best = all_rows[0]
    mel_only = next((r for r in all_rows if r["strategy"] == "01_melodic_only"), None)
    print(f"\n{'='*60}")
    print(f"BEST: {best['mel_run']} + {best['dr_run']} + {best['vo_run']}")
    print(f"  Strategy: {best['strategy']}")
    print(f"  MV Accuracy: {best['mv_acc']*100:.2f}%  (n={best['n_files']} files)")
    if mel_only:
        delta = best["mv_acc"] - mel_only["mv_acc"]
        sign  = "+" if delta >= 0 else ""
        print(f"  vs melodic-only: {mel_only['mv_acc']*100:.2f}%  (Δ {sign}{delta*100:.2f}%)")
    print(f"{'='*60}")

    if args.detail:
        ml, _ = mel_cache[best["mel_run"]]
        dl, _ = dr_cache[best["dr_run"]]
        vl, _ = vo_cache[best["vo_run"]]
        fp, fl = _fuse3_one(best["strategy"], ml, dl, vl, ref_labels, ref_fidx)
        _detailed_report(fp, fl, args.split, best["strategy"],
                         best["mel_run"], best["dr_run"], best["vo_run"])


if __name__ == "__main__":
    main()
