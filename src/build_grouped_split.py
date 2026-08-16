"""
Carve an album- and artist-disjoint validation set out of the training split.

Why: the shipped val split shares 100% of its albums and 81% of its artists
with train, so it is a within-album holdout. Models score ~97% on it versus
~74% on test purely by memorising album-level production signature, and every
best_model.pt in this project is saved by argmax(val_acc) — meaning checkpoint
selection has been driven by a signal that does not track generalisation.

This builds `train_g` / `val_g` from the current train split such that no
album AND no artist appears on both sides. Artists recur across albums, so
grouping by album alone would still leak; instead we take connected components
of the album<->artist bipartite graph and assign whole components.

The test splits are untouched and must stay that way.

Usage:
    python src/build_grouped_split.py --val_frac 0.15
    python src/build_grouped_split.py --val_frac 0.15 --verify_only
"""

import argparse
import os
import random
import sys
from collections import defaultdict

import openpyxl

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import SPLIT9_DIR


def _read(split):
    wb = openpyxl.load_workbook(os.path.join(SPLIT9_DIR, f"{split}.xlsx"))
    ws = wb.active
    rows = list(ws.iter_rows(values_only=True))
    return list(rows[0]), rows[1:]


def _write(header, rows, path):
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.append(header)
    for r in rows:
        ws.append(list(r))
    wb.save(path)


class _DSU:
    def __init__(self):
        self.p = {}

    def find(self, x):
        self.p.setdefault(x, x)
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[ra] = rb


def build_components(rows, i_alb, i_art):
    """Connected components of the album<->artist graph; returns {row_idx: comp}."""
    dsu = _DSU()
    for r in rows:
        alb = ("ALB", r[i_alb])
        art = ("ART", r[i_art]) if r[i_art] else alb
        dsu.union(alb, art)
    return [dsu.find(("ALB", r[i_alb])) for r in rows]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--val_frac", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--source", default="train")
    ap.add_argument("--train_name", default="train_g")
    ap.add_argument("--val_name", default="val_g")
    ap.add_argument("--verify_only", action="store_true")
    args = ap.parse_args()

    header, rows = _read(args.source)
    i_alb = header.index("Album Name")
    i_art = header.index("Artist")
    i_gen = header.index("Genre")
    i_fn = header.index("File Name")

    comps = build_components(rows, i_alb, i_art)
    comp_rows = defaultdict(list)
    for idx, c in enumerate(comps):
        comp_rows[c].append(idx)

    # Each component gets the class it mostly belongs to.
    comp_class, comp_size = {}, {}
    for c, idxs in comp_rows.items():
        counts = defaultdict(int)
        for i in idxs:
            counts[rows[i][i_gen]] += 1
        comp_class[c] = max(counts.items(), key=lambda kv: kv[1])[0]
        comp_size[c] = len(idxs)

    class_total = defaultdict(int)
    for r in rows:
        class_total[r[i_gen]] += 1

    print(f"{len(rows)} files, {len(comp_rows)} album/artist components")
    print(f"largest component: {max(comp_size.values())} files\n")

    # Greedy per class, scarcest first, largest component that still fits.
    rng = random.Random(args.seed)
    by_class = defaultdict(list)
    for c in comp_rows:
        by_class[comp_class[c]].append(c)

    val_comps = set()
    for cls in sorted(class_total, key=lambda k: class_total[k]):
        need = round(args.val_frac * class_total[cls])
        cands = by_class[cls][:]
        rng.shuffle(cands)
        cands.sort(key=lambda c: comp_size[c], reverse=True)
        got = 0
        for c in cands:
            if got >= need:
                break
            if comp_size[c] <= need - got:
                val_comps.add(c)
                got += comp_size[c]
        # If nothing fit (all components too big), take the smallest one.
        if got == 0 and cands:
            c = min(cands, key=lambda c: comp_size[c])
            val_comps.add(c)
            got = comp_size[c]

    val_idx = [i for i, c in enumerate(comps) if c in val_comps]
    trn_idx = [i for i, c in enumerate(comps) if c not in val_comps]
    val_rows = [rows[i] for i in val_idx]
    trn_rows = [rows[i] for i in trn_idx]

    # ── Report + verify ───────────────────────────────────────────────────────
    print(f"{'class':<22} {'train':>7} {'val':>6} {'val%':>6}")
    for cls in sorted(class_total):
        nt = sum(1 for r in trn_rows if r[i_gen] == cls)
        nv = sum(1 for r in val_rows if r[i_gen] == cls)
        print(f"{cls:<22} {nt:>7} {nv:>6} {nv/(nt+nv)*100:>5.1f}%")
    print(f"{'TOTAL':<22} {len(trn_rows):>7} {len(val_rows):>6} "
          f"{len(val_rows)/len(rows)*100:>5.1f}%")

    ta = {r[i_alb] for r in trn_rows}
    va = {r[i_alb] for r in val_rows}
    tr = {r[i_art] for r in trn_rows if r[i_art]}
    vr = {r[i_art] for r in val_rows if r[i_art]}
    tf = {r[i_fn] for r in trn_rows}
    vf = {r[i_fn] for r in val_rows}
    print(f"\nleakage check  albums {len(ta & va)}   artists {len(tr & vr)}   "
          f"files {len(tf & vf)}")
    missing = [c for c in class_total if not any(r[i_gen] == c for r in val_rows)]
    print(f"classes absent from val: {missing if missing else 'none'}")

    if args.verify_only:
        return
    if ta & va or tr & vr or tf & vf:
        print("\nABORT: split is not disjoint")
        sys.exit(1)

    _write(header, trn_rows, os.path.join(SPLIT9_DIR, f"{args.train_name}.xlsx"))
    _write(header, val_rows, os.path.join(SPLIT9_DIR, f"{args.val_name}.xlsx"))
    print(f"\nwrote {args.train_name}.xlsx / {args.val_name}.xlsx to {SPLIT9_DIR}")


if __name__ == "__main__":
    main()
