"""
NavahiDataset — loads (N_segs, 13, 768) per-file features and builds
windows by CONCATENATING consecutive segments (not mean-pooling).

Window construction (matches mlptest/mlptest-reg2.py StackedAudioDataset):
  1. Take stack_size consecutive segments from the same file
     → array (stack_size, 13, 768)
  2. Concatenate along the last axis:
     np.concatenate(segs, axis=-1) → (13, 768*stack_size)
  3. Select time_indices rows → (len(time_indices), 768*stack_size)
  4. Flatten → len(time_indices)*768*stack_size  (e.g. 3*768*12 = 27648)

Stride:
  overlap=False  (training)   stride = stack_size  (non-overlapping)
  overlap=True   (val/test)   stride = 1           (sliding window)

Each __getitem__ returns:
  x:      float32 tensor (FEATURE_DIM,)
  label:  int in [0, 7]
  coords: float32 tensor (2,) — normalised [lat, lon] ∈ [0, 1]
"""

import os
import sys

import numpy as np
import openpyxl
import torch
from torch.utils.data import Dataset

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import (
    FEATURES_DIR, SPLIT9_DIR, VALID_SPLITS, feature_split,
    MERT_LAYERS,
    LAT_MIN, LAT_MAX, LON_MIN, LON_MAX, CLASS_COORDS,
)

_GENRE_TO_LABEL = {
    "Gilan":              0,
    "Lorestan":           1,
    "Khorasan":           2,
    "Kordestan":          3,
    "Azerbaijan":         4,
    "Sistan&Baluchestan": 5,
    "Turkaman":           6,
    "Bushehr":            7,
}


# Segment counts come from a header read per file; a grid search asks for the
# same ones thousands of times over a networked filesystem.
_NSEG_CACHE = {}


def _n_segs(path: str) -> int:
    n = _NSEG_CACHE.get(path)
    if n is None:
        n = int(np.load(path, mmap_mode="r").shape[0])
        _NSEG_CACHE[path] = n
    return n


def _normalize_coords(lat: float, lon: float) -> np.ndarray:
    return np.array([(lat - LAT_MIN) / (LAT_MAX - LAT_MIN),
                     (lon - LON_MIN) / (LON_MAX - LON_MIN)], dtype=np.float32)


# Every dataset construction re-parses a split workbook, and a grid search
# builds hundreds of datasets. The workbooks do not change during a run, so the
# parse is memoized; callers get a fresh list so none of them can corrupt it.
_META_CACHE = {}


def _load_split_metadata(split: str) -> list:
    cached = _META_CACHE.get(split)
    if cached is not None:
        return list(cached)
    records = _parse_split_metadata(split)
    _META_CACHE[split] = records
    return list(records)


def _parse_split_metadata(split: str) -> list:
    wb = openpyxl.load_workbook(os.path.join(SPLIT9_DIR, f"{split}.xlsx"))
    ws = wb.active
    rows = list(ws.iter_rows(values_only=True))
    h = list(rows[0])
    fn_col, genre_col = h.index("File Name"), h.index("Genre")
    if split == "test_simplified":
        lat_col = h.index("Genre_x")
        lon_col = h.index("Genre_y")
    else:
        lat_col = h.index("State_x")
        lon_col = h.index("State_y")
    sel_col  = h.index("Select")  if "Select"  in h else None
    sel2_col = h.index("Select2") if "Select2" in h else None

    records = []
    for r in rows[1:]:
        if sel_col  is not None and r[sel_col]  == 0:
            continue
        if sel2_col is not None and r[sel2_col] == 0:
            continue
        fname, genre = r[fn_col], r[genre_col]
        if not fname or genre not in _GENRE_TO_LABEL:
            continue
        label = _GENRE_TO_LABEL[genre]
        lat, lon = r[lat_col], r[lon_col]
        coords = _normalize_coords(float(lat), float(lon)) if (lat and lon) \
                 else _normalize_coords(*CLASS_COORDS[label])
        records.append((os.path.splitext(fname)[0], label, coords))
    return records


class NavahiDataset(Dataset):
    def __init__(
        self,
        split:        str  = "train",
        stack_size:   int  = 12,
        overlap:      bool = False,
        time_indices: list = None,
        preload:      bool = False,
    ):
        assert split in VALID_SPLITS, f"unknown split {split}"
        self.stack_size   = stack_size
        self.time_indices = time_indices if time_indices is not None else MERT_LAYERS
        self.preload      = preload
        self._cache       = {} if preload else None
        stride = 1 if overlap else stack_size

        self.samples = []  # (feat_path, start, label, coords, file_idx)
        feat_dir  = os.path.join(FEATURES_DIR, feature_split(split))
        metadata  = _load_split_metadata(split)
        missing   = 0
        file_idx  = 0

        for stem, label, coords in metadata:
            feat_path = os.path.join(feat_dir, stem + ".npy")
            if not os.path.exists(feat_path):
                missing += 1
                continue
            n_segs = _n_segs(feat_path)
            start = 0
            while start + stack_size <= n_segs:
                self.samples.append((feat_path, start, label, coords, file_idx))
                start += stride
            file_idx += 1

        if missing:
            print(f"[NavahiDataset/{split}] {missing}/{len(metadata)} files missing "
                  "— run extract_features.py first")

    def __len__(self):
        return len(self.samples)

    def _selected(self, feat_path):
        """Track features restricted to the wanted layers, held in RAM.

        The unconditional `np.load` below re-reads a whole 6 MB track file for
        every window and keeps ~110 KB of it — 56x read amplification, paid
        once per window per epoch. With `preload=True` each track is read once
        and layer-sliced up front, which measures ~116x faster per window and
        costs well under a gigabyte for the whole corpus.
        """
        arr = self._cache.get(feat_path)
        if arr is None:
            arr = np.ascontiguousarray(np.load(feat_path)[:, self.time_indices, :])
            self._cache[feat_path] = arr
        return arr

    def __getitem__(self, idx):
        feat_path, start, label, coords, file_idx = self.samples[idx]
        if self.preload:
            # (stack_size, L, 768) -> (L, 768*stack_size), matching the
            # concatenate-then-select ordering of the slow path exactly.
            window = self._selected(feat_path)[start : start + self.stack_size]
            selected = np.ascontiguousarray(window.transpose(1, 0, 2)) \
                         .reshape(len(self.time_indices), -1)
        else:
            feats  = np.load(feat_path)                      # (N_segs, 13, 768)
            window = feats[start : start + self.stack_size]  # (stack_size, 13, 768)

            # Concatenate segments along last axis → (13, 768*stack_size)
            stacked = np.concatenate(window, axis=-1)

            # Select layers → (len(time_indices), 768*stack_size)
            selected = stacked[self.time_indices, :]

        x = torch.from_numpy(selected.reshape(-1).astype(np.float32))
        return x, label, torch.from_numpy(coords), file_idx
