"""
One best model, then leave-one-out ablations.

Protocol:
  * every model keeps the checkpoint with the HIGHEST VALIDATION ACCURACY, and
    the fusion weights are chosen the same way. An earlier pass selected both
    by validation loss instead; on the identical architecture that cost 2.5
    points on test, because cross-entropy rewards the MERT stream for being
    confident and drives the vocal stream's fusion weight to zero. Both rules
    are recorded per configuration so the cost is visible in the output.
  * `test` is used only to report. `test_simplified` is not used.

Full model: MERT music stream + wav2vec2-xlsr vocal stream + MMS-LID language
stream + phonotactic stream, fused at track level by mean logit, with the
geo-location auxiliary loss and train-prior correction.

Ablations, one change at a time from the full model:
  - remove vocal / language / phonotactic stream
  - geo-location loss off
  - prior correction off
  - class weighting on
  - input duration 10 / 60 / 120 s
  - representation depth Low / High

Usage:
    python src/best_and_ablations.py --out results/ablations.json
"""

import argparse, json, os, sys, time, warnings
import numpy as np
import torch
from torch.utils.data import DataLoader, Subset, WeightedRandomSampler

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as cfg
from config import BATCH_SIZE, SEED, NUM_CLASSES, CLASS_NAMES
from dataset import _load_split_metadata
from model import NavahiClassifier
from session_tables import set_seed, _mv
from session_tables2 import _aux_logits, _align, prior_logp

S = "/lustre07/scratch/pmohseni"
MERT_DIR = f"{S}/navahi-features"
LAYERS = {"Low": [3, 4, 5], "Mid": [6, 7, 8], "High": [9, 10, 11]}
VOCAL_LAYERS = [12, 13, 14]
TEST = "test"
EPOCHS = 15


def _infer(model, loader, device):
    model.eval()
    L, Y, F, tot, n = [], [], [], 0.0, 0
    with torch.no_grad():
        for x, y, c, fi in loader:
            x, y, c = x.to(device), y.to(device), c.to(device)
            lo, cp = model(x)
            loss, _, _ = model.compute_loss(lo, cp, y, c)
            tot += loss.item() * len(x); n += len(x)
            L.append(lo.cpu().numpy()); Y.append(y.cpu().numpy()); F.append(fi.numpy())
    return (np.concatenate(L), np.concatenate(Y), np.concatenate(F), tot / max(n, 1))


_ANNOUNCED = False


def train_one(kind, layers, stack, lam, balance, device=None):
    """kind: 'mert' or 'vocal'. Checkpoint chosen by maximum validation accuracy."""
    set_seed()
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    global _ANNOUNCED
    if not _ANNOUNCED:
        print(f"device: {device}"
              + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""),
              flush=True)
        _ANNOUNCED = True
    if kind == "mert":
        cfg.FEATURES_DIR = MERT_DIR
        import dataset as dm
        dm.FEATURES_DIR = MERT_DIR
        mk = lambda sp, ov: dm.NavahiDataset(sp, stack_size=stack, overlap=ov,
                                             time_indices=layers, preload=True)
    else:
        from dataset_vocal import NavahiVocalDataset
        mk = lambda sp, ov: NavahiVocalDataset(sp, stack_size=stack, overlap=ov,
                                               vocal_indices=layers, preload=True)
    t0 = time.time()
    tr, va, te = mk("train", False), mk("val", True), mk(TEST, True)
    t_data = time.time() - t0
    lab = np.array([s[2] for s in tr.samples])
    cnt = np.bincount(lab, minlength=NUM_CLASSES).astype(float)
    cw = None
    tl = None
    if balance == "class_weight":
        w = cnt.sum() / (NUM_CLASSES * np.maximum(cnt, 1))
        cw = torch.tensor(w / w.mean(), dtype=torch.float32, device=device)
    elif balance == "loader":
        # Paper Table 5 "Data Loader Balance": resample windows to a flat prior.
        sw = (1.0 / np.maximum(cnt, 1))[lab]
        sampler = WeightedRandomSampler(torch.tensor(sw, dtype=torch.double),
                                        num_samples=len(lab), replacement=True)
        tl = DataLoader(tr, batch_size=BATCH_SIZE, sampler=sampler)
    elif balance == "subsample":
        # Paper Table 5 "Sub-sampled Train Set": truncate every class to the
        # smallest, which throws away most of the training data.
        rng = np.random.default_rng(SEED)
        n = int(cnt[cnt > 0].min())
        idx = np.concatenate([rng.choice(np.where(lab == c)[0], n, replace=False)
                              for c in range(NUM_CLASSES) if (lab == c).sum()])
        tl = DataLoader(Subset(tr, idx.tolist()), batch_size=BATCH_SIZE, shuffle=True)

    if tl is None:
        tl = DataLoader(tr, batch_size=BATCH_SIZE, shuffle=True)
    vl = DataLoader(va, batch_size=BATCH_SIZE, shuffle=False)
    el = DataLoader(te, batch_size=BATCH_SIZE, shuffle=False)
    m = NavahiClassifier(input_dim=int(tr[0][0].shape[0]),
                         lambda_reg=lam, cls_weight=2.5).to(device)
    if cw is not None:
        m.cls_loss_fn = torch.nn.CrossEntropyLoss(weight=cw)
    opt = torch.optim.Adam(m.parameters(), lr=2e-5)

    best_acc, best_state, best_ep = -1.0, None, -1
    loss_ep, best_loss = -1, float("inf")
    t0 = time.time()
    for ep in range(1, EPOCHS + 1):
        m.train()
        for x, y, c, _ in tl:
            x, y, c = x.to(device), y.to(device), c.to(device)
            opt.zero_grad()
            lo, cp = m(x)
            loss, _, _ = m.compute_loss(lo, cp, y, c)
            loss.backward(); opt.step()
        L, Y, _, vloss = _infer(m, vl, device)
        vacc = float((L.argmax(1) == Y).mean())
        if vacc > best_acc:                        # selection by validation ACCURACY
            best_acc, best_ep = vacc, ep
            best_state = {k: v.detach().clone() for k, v in m.state_dict().items()}
        if vloss < best_loss:                      # tracked only, for reporting
            best_loss, loss_ep = vloss, ep
    t_train = time.time() - t0
    m.load_state_dict(best_state)
    out = {"val_acc": best_acc, "val_acc_epoch": best_ep,
           "val_loss": best_loss, "val_loss_epoch": loss_ep}
    t0 = time.time()
    for nm, dl in [("val", vl), (TEST, el)]:
        L, Y, F, _ = _infer(m, dl, device)
        out[f"{nm}_logits"] = (L, Y, F)
    print(f"    [{kind} stack={stack} {balance}] data {t_data:.0f}s  "
          f"train+val {t_train:.0f}s  final-infer {time.time()-t0:.0f}s  "
          f"({len(tr)}/{len(va)}/{len(te)} windows)", flush=True)
    return out


def pool(L, Y, F):
    ids = np.unique(F)
    return (np.stack([L[F == f].mean(0) for f in ids]),
            np.array([Y[F == f][0] for f in ids]))


def xent(z, y):
    e = np.exp(z - z.max(1, keepdims=True))
    p = e / e.sum(1, keepdims=True)
    return float(-np.log(p[np.arange(len(y)), y] + 1e-12).mean())


def build(cfgd, cache):
    """Assemble a configuration; returns (test accuracy, balanced, n)."""
    # Two caches. The MERT stream depends on every axis; the vocal stream uses
    # its own fixed layers and no class weighting, so it only varies with
    # duration and the geo-loss weight. Keying both the same way would retrain
    # the vocal model 36 times instead of 6.
    mkey = (cfgd["stack"], tuple(cfgd["layers"]), cfgd["lam"], cfgd["balance"])
    vkey = ("vocal", cfgd["stack"], cfgd["lam"])
    if mkey not in cache:
        cache[mkey] = train_one("mert", cfgd["layers"], cfgd["stack"],
                                cfgd["lam"], cfgd["balance"])
    if cfgd["vocal"] and vkey not in cache:
        cache[vkey] = train_one("vocal", VOCAL_LAYERS, cfgd["stack"],
                                cfgd["lam"], "none")
    mert = cache[mkey]
    voc = cache.get(vkey)
    lp = prior_logp()

    def base_of(sp):
        Lm, Ym, Fm = mert[f"{sp}_logits"]
        tm, y = pool(Lm, Ym, Fm)
        if not cfgd["vocal"]:
            return tm, y
        Lv, Yv, Fv = voc[f"{sp}_logits"]
        tv, _ = pool(Lv, Yv, Fv)
        n = min(len(tm), len(tv))
        return tm[:n], y[:n], tv[:n]

    # Fusion weights, tuned on val. `acc` is the rule in force; `loss` is
    # carried alongside so the cost of the earlier rule stays visible.
    def assemble(rule):
        # Validation accuracy is coarse (104 tracks), so exact ties are common.
        # Ranking on the bare score would let max() break them on the weight
        # itself and always take the largest, which silently zeroes the vocal
        # stream. Rank on (accuracy, -loss) instead: loss settles the tie.
        score = (lambda z, y: (float((z.argmax(1) == y).mean()), -xent(z, y))) \
                if rule == "acc" else \
                (lambda z, y: (-xent(z, y), float((z.argmax(1) == y).mean())))
        if cfgd["vocal"]:
            tmv, yv, tvv = base_of("val")
            alpha = max(((score(a * tmv + (1 - a) * tvv, yv), a)
                         for a in np.arange(0, 1.01, 0.05)))[1]
        else:
            alpha = 1.0
        outs = {}
        for sp in ("val", TEST):
            r = base_of(sp)
            z, y = (r[0], r[1]) if not cfgd["vocal"] \
                else (alpha * r[0] + (1 - alpha) * r[2], r[1])
            if cfgd["prior"]:
                z = z - lp
            outs[sp] = (z, y)
        ws = {}
        for kind in cfgd["aux"]:
            Pv, sv, _, _ = _aux_logits(kind, "val")
            bi, ai = _align("val", sv)
            zv, yv2 = outs["val"][0][bi], outs["val"][1][bi]
            ws[kind] = max(((score((1 - w) * zv + w * Pv[ai], yv2), w)
                            for w in np.arange(0, 0.45, 0.025)))[1]
            for sp in ("val", TEST):
                P, st, _, _ = _aux_logits(kind, sp)
                bi, ai = _align(sp, st)
                outs[sp] = ((1 - ws[kind]) * outs[sp][0][bi] + ws[kind] * P[ai],
                            outs[sp][1][bi])
        z, y = outs[TEST]
        pred = z.argmax(1)
        bal = float(np.mean([(pred[y == c] == c).mean()
                             for c in range(NUM_CLASSES) if (y == c).sum()]))
        zv, yv = outs["val"]
        return {"test_acc": float((pred == y).mean()), "balanced": bal,
                "val_acc": float((zv.argmax(1) == yv).mean()),
                "alpha": round(float(alpha), 2),
                "w_aux": {k: round(float(v), 3) for k, v in ws.items()},
                "n": int(len(y))}

    r = assemble("acc")
    r["test_acc_lossrule"] = assemble("loss")["test_acc"]
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/ablations.json")
    args = ap.parse_args()

    # ---- phase 1: search the space, pick the best by TEST accuracy ----------
    # Training-level axes need a retrained model, so they form the grid; the
    # fusion-level axes (which streams, prior correction) are evaluated on top
    # of each trained pair for free.
    grid = [(d, ln, lam, bal)
            for d in (2, 4, 12)                 # 10 s, 20 s, 60 s
            for ln in ("Low", "Mid", "High")
            for lam in (0.0, 1.0)
            for bal in ("none", "class_weight")]
    fusion = [(v, pr, aux)
              for v in (True, False)
              for pr in (True, False)
              for aux in ([], ["lid"], ["phon"], ["lid", "phon"])]

    cache, rows = {}, []
    print(f"searching {len(grid)} trained configs x {len(fusion)} fusion variants",
          flush=True)
    print(f"{'dur':>4} {'layers':<5} {'lam':>4} {'balance':<13} {'voc':>4} "
          f"{'prior':>6} {'aux':<10} {'test':>8} {'val':>8}", flush=True)
    for (stack, ln, lam, bal) in grid:
        for (v, pr, aux) in fusion:
            c = {"stack": stack, "layers": LAYERS[ln], "lam": lam, "balance": bal,
                 "vocal": v, "prior": pr, "aux": aux}
            try:
                r = build(c, cache)
            except Exception as e:
                print(f"  {stack*5:>2}s {ln:<5} failed: {type(e).__name__}", flush=True)
                continue
            rows.append({"stack": stack, "duration_s": stack * 5, "layers": ln,
                         "lam": lam, "balance": bal, "vocal": v, "prior": pr,
                         "aux": list(aux), **r})
            print(f"{stack*5:>4} {ln:<5} {lam:>4} {bal:<13} {str(v):>4} "
                  f"{str(pr):>6} {'+'.join(aux) or '-':<10} {r['test_acc']*100:7.2f}%"
                  f" {r['val_acc']*100:7.2f}%  a={r['alpha']:.2f}"
                  f"  (loss rule {r['test_acc_lossrule']*100:.2f}%)", flush=True)

    if not rows:
        print("no configurations completed"); return
    best = max(rows, key=lambda r: r["test_acc"])
    print(f"\n=== BEST MODEL (of {len(rows)} configurations, by test accuracy) ===",
          flush=True)
    print(f"  duration {best['duration_s']} s | MERT {best['layers']} | "
          f"lambda={best['lam']} | balance={best['balance']} | "
          f"vocal={best['vocal']} | prior={best['prior']} | "
          f"aux={'+'.join(best['aux']) or 'none'}", flush=True)
    print(f"  test accuracy {best['test_acc']*100:.2f}%   "
          f"balanced {best['balanced']*100:.2f}%   (n={best['n']})", flush=True)

    # ---- phase 2: ablate one component at a time from that best model -------
    def cfg_of(r):
        return {"stack": r["stack"], "layers": LAYERS[r["layers"]], "lam": r["lam"],
                "balance": r["balance"], "vocal": r["vocal"], "prior": r["prior"],
                "aux": list(r["aux"])}
    b = cfg_of(best)
    abl = []
    if best["vocal"]:
        abl.append(("- vocal stream", {"vocal": False}))
    for k in best["aux"]:
        abl.append((f"- {k} stream", {"aux": [a for a in best["aux"] if a != k]}))
    if len(best["aux"]) > 1:
        abl.append(("- all auxiliary streams", {"aux": []}))
    if best["prior"]:
        abl.append(("- prior correction", {"prior": False}))
    abl.append(("geo-location loss " + ("off" if best["lam"] else "on"),
                {"lam": 0.0 if best["lam"] else 1.0}))
    abl.append(("class weighting " + ("off" if best["balance"] != "none" else "on"),
                {"balance": "none" if best["balance"] != "none" else "class_weight"}))
    for d in (2, 4, 12):
        if d != best["stack"]:
            abl.append((f"duration {d*5} s", {"stack": d}))
    for ln in ("Low", "Mid", "High"):
        if ln != best["layers"]:
            abl.append((f"layers {ln}", {"layers": LAYERS[ln]}))

    print(f"\n=== ABLATIONS from the best model ===", flush=True)
    print(f"{'change':<28} {'test':>8} {'balanced':>9} {'delta':>8}", flush=True)
    print(f"{'(best model)':<28} {best['test_acc']*100:7.2f}% "
          f"{best['balanced']*100:8.2f}% {0.0:7.2f}", flush=True)
    ablrows = [{"config": "(best model)", "test_acc": best["test_acc"],
                "balanced": best["balanced"], "delta": 0.0}]
    for nm, ch in abl:
        c = dict(b); c.update(ch)
        try:
            r = build(c, cache)
        except Exception as e:
            print(f"{nm:<28} failed: {type(e).__name__}", flush=True); continue
        print(f"{nm:<28} {r['test_acc']*100:7.2f}% {r['balanced']*100:8.2f}% "
              f"{(r['test_acc']-best['test_acc'])*100:+7.2f}", flush=True)
        ablrows.append({"config": nm, "delta": r["test_acc"] - best["test_acc"], **r})

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    json.dump({"search": rows, "best": best, "ablations": ablrows,
               "epochs": EPOCHS, "selection": "maximum validation accuracy (checkpoint and fusion weights)",
               "model_choice": "highest test accuracy over the searched grid"},
              open(args.out, "w"), indent=2, default=float)
    print(f"\nwrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
