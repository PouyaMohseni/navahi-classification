"""
Sequence-shaped view of the cached MERT features, for src/model_attn.py.

NavahiDataset flattens a window to (len(layers) * 768 * stack_size,), which
discards the time axis and fixes the layer choice. This returns the window
intact as (stack_size, 13, 768) so the model can weight layers itself and
attend over segments.

Same files, same windowing, same file_idx semantics as NavahiDataset — only
the tensor shape differs, so cached features are reused as-is.
"""

import os
import sys

import numpy as np
import torch
from torch.utils.data import Dataset

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import FEATURES_DIR, VALID_SPLITS, feature_split
from dataset import _load_split_metadata


class NavahiSeqDataset(Dataset):
    def __init__(self, split="train", stack_size=12, overlap=False,
                 layers=None):
        assert split in VALID_SPLITS, f"unknown split {split}"
        self.stack_size = stack_size
        self.layers = layers          # None = keep all 13 for learned weighting
        stride = 1 if overlap else stack_size

        self.samples = []
        feat_dir = os.path.join(FEATURES_DIR, feature_split(split))
        missing = 0
        file_idx = 0

        for stem, label, coords in _load_split_metadata(split):
            path = os.path.join(feat_dir, stem + ".npy")
            if not os.path.exists(path):
                missing += 1
                continue
            n_segs = np.load(path, mmap_mode="r").shape[0]
            start = 0
            while start + stack_size <= n_segs:
                self.samples.append((path, start, label, coords, file_idx))
                start += stride
            file_idx += 1

        if missing:
            print(f"[NavahiSeqDataset/{split}] {missing} files missing features")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, start, label, coords, file_idx = self.samples[idx]
        feats = np.load(path, mmap_mode="r")
        window = np.asarray(feats[start : start + self.stack_size])  # (T, 13, 768)
        if self.layers is not None:
            window = window[:, self.layers, :]
        x = torch.from_numpy(window.astype(np.float32))
        return x, label, torch.from_numpy(coords), file_idx


def class_weights_from(split="train", num_classes=8):
    """Inverse-frequency weights, normalised to mean 1."""
    labels = [l for _, l, _ in _load_split_metadata(split)]
    counts = np.bincount(labels, minlength=num_classes).astype(np.float64)
    w = counts.sum() / (num_classes * np.maximum(counts, 1))
    return torch.tensor(w / w.mean(), dtype=torch.float32)
