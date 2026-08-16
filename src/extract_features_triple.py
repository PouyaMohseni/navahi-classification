"""
Triple-stream feature extraction: separate audio into drums and melodic stems
using Demucs (htdemucs), then encode both with MERT.

  drums              (htdemucs drums)              → MERT → (N_segs, 13, 768)
  melodic = bass+other (htdemucs bass + other)     → MERT → (N_segs, 13, 768)

Vocal features already exist in features_dual/<split>/<stem>_vocal.npy — not re-extracted.

Saved as two files per song:
  features_triple/<split>/<stem>_drums.npy    shape (N_segs, 13, 768)
  features_triple/<split>/<stem>_melodic.npy  shape (N_segs, 13, 768)

Usage:
    python src/extract_features_triple.py [--split train|val|test|all]
"""

import argparse
import os
import sys

import numpy as np
import openpyxl
import torch
import librosa
from tqdm import tqdm
from transformers import AutoModel, Wav2Vec2FeatureExtractor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import (
    NAVAHI_ROOT, SPLIT9_DIR, FEATURES_TRIPLE_DIR,
    MERT_MODEL, MERT_SAMPLE_RATE,
    SEGMENT_SEC,
)

TARGET_DB = -20.0
EPS = 1e-9


def rms_normalize(audio: np.ndarray) -> np.ndarray:
    rms = np.sqrt(np.mean(audio ** 2))
    return audio * (10 ** (TARGET_DB / 20)) / (rms + EPS)


def segment_audio(audio: np.ndarray, sr: int) -> list:
    seg_len = SEGMENT_SEC * sr
    segs = []
    for start in range(0, len(audio), seg_len):
        s = audio[start:start + seg_len]
        if len(s) < seg_len:
            s = np.pad(s, (0, seg_len - len(s)))
        segs.append(s)
    return segs


def separate_stems(audio_path: str, device: torch.device):
    """Returns (drums_np, melodic_np) both at MERT_SAMPLE_RATE."""
    from demucs.pretrained import get_model
    from demucs.apply import apply_model
    from demucs.audio import convert_audio

    model = get_model("htdemucs")
    model.to(device).eval()

    audio_np, sr = librosa.load(audio_path, sr=None, mono=False)
    if audio_np.ndim == 1:
        audio_np = audio_np[np.newaxis, :]
    wav = torch.from_numpy(audio_np.astype(np.float32))
    wav = convert_audio(wav, sr, model.samplerate, model.audio_channels)
    wav = wav.unsqueeze(0).to(device)

    with torch.no_grad():
        sources = apply_model(model, wav, device=device)[0]

    stem_names = model.sources
    stems = {name: sources[i] for i, name in enumerate(stem_names)}

    drums   = stems["drums"].mean(0).cpu().numpy()
    melodic = (stems["bass"] + stems["other"]).mean(0).cpu().numpy()

    native_sr = model.samplerate
    drums   = rms_normalize(librosa.resample(drums,   orig_sr=native_sr, target_sr=MERT_SAMPLE_RATE))
    melodic = rms_normalize(librosa.resample(melodic, orig_sr=native_sr, target_sr=MERT_SAMPLE_RATE))
    return drums, melodic


@torch.no_grad()
def embed_mert(audio: np.ndarray, model, processor, device) -> np.ndarray:
    """Returns (13, 768) — all hidden states, mean-pooled over time."""
    inputs = processor(audio, sampling_rate=MERT_SAMPLE_RATE,
                       return_tensors="pt", padding=True)
    inputs = {k: v.to(device) for k, v in inputs.items()}
    out = model(**inputs, output_hidden_states=True)
    return torch.stack(out.hidden_states).squeeze(1).mean(-2).cpu().numpy()


def extract_triple_features(audio_path, mert_model, mert_proc, device):
    """Returns (drums_feats, melodic_feats): each (N_segs, 13, 768)."""
    drums_full, melodic_full = separate_stems(audio_path, device)

    drums_segs   = segment_audio(drums_full,   MERT_SAMPLE_RATE)
    melodic_segs = segment_audio(melodic_full, MERT_SAMPLE_RATE)
    n_segs = min(len(drums_segs), len(melodic_segs))

    drums_list, melodic_list = [], []
    for i in range(n_segs):
        drums_list.append(embed_mert(drums_segs[i],   mert_model, mert_proc, device))
        melodic_list.append(embed_mert(melodic_segs[i], mert_model, mert_proc, device))

    return (np.stack(drums_list).astype(np.float32),
            np.stack(melodic_list).astype(np.float32))


def build_file_index(navahi_root: str) -> dict:
    index = {}
    for src in ["Mahoor", "Spotify", "Cassette", "AppleMusic"]:
        d = os.path.join(navahi_root, "Data", src)
        if os.path.isdir(d):
            for f in os.listdir(d):
                if f.lower().endswith(".mp3"):
                    index[f] = os.path.join(d, f)
    for split in ["train", "test"]:
        nav = os.path.join(navahi_root, "Navahi-Dataset", split)
        if not os.path.isdir(nav):
            continue
        for cls in os.listdir(nav):
            d = os.path.join(nav, cls)
            if os.path.isdir(d):
                for f in os.listdir(d):
                    if f.lower().endswith(".mp3"):
                        index[f] = os.path.join(d, f)
    return index


def load_split_filenames(split: str) -> list:
    wb = openpyxl.load_workbook(os.path.join(SPLIT9_DIR, f"{split}.xlsx"))
    ws = wb.active
    rows = list(ws.iter_rows(values_only=True))
    col = list(rows[0]).index("File Name")
    return [r[col] for r in rows[1:] if r[col]]


def process_split(split, file_index, mert_model, mert_proc, device):
    filenames = load_split_filenames(split)
    out_dir = os.path.join(FEATURES_TRIPLE_DIR, split)
    os.makedirs(out_dir, exist_ok=True)

    print(f"\n[{split}] {len(filenames)} files")
    errors = []

    for fname in tqdm(filenames, desc=split):
        stem = os.path.splitext(fname)[0]
        drums_path   = os.path.join(out_dir, stem + "_drums.npy")
        melodic_path = os.path.join(out_dir, stem + "_melodic.npy")
        if os.path.exists(drums_path) and os.path.exists(melodic_path):
            continue
        audio_path = file_index.get(fname)
        if audio_path is None:
            errors.append((fname, "not in index"))
            continue
        try:
            drums_feats, melodic_feats = extract_triple_features(
                audio_path, mert_model, mert_proc, device)
            np.save(drums_path,   drums_feats)
            np.save(melodic_path, melodic_feats)
        except Exception as e:
            errors.append((fname, str(e)))
            print(f"\n  ERROR {fname}: {e}")

    if errors:
        print(f"\n{len(errors)} errors in [{split}]:")
        for f, e in errors[:10]:
            print(f"  {f}: {e}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default="all",
                        choices=["train", "val", "test", "all"])
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    device = torch.device(
        "cuda" if torch.cuda.is_available() else
        "mps"  if torch.backends.mps.is_available() else
        "cpu"
    ) if args.device == "auto" else torch.device(args.device)
    print(f"Device: {device}")

    print("Building file index...")
    file_index = build_file_index(NAVAHI_ROOT)
    print(f"Indexed {len(file_index)} audio files")

    print(f"Loading MERT: {MERT_MODEL}")
    mert_model = AutoModel.from_pretrained(MERT_MODEL, trust_remote_code=True).to(device).eval()
    mert_proc  = Wav2Vec2FeatureExtractor.from_pretrained(MERT_MODEL, trust_remote_code=True)

    splits = ["train", "val", "test"] if args.split == "all" else [args.split]
    for split in splits:
        process_split(split, file_index, mert_model, mert_proc, device)

    print("\nTriple-stream extraction complete.")
    print(f"Saved to: {FEATURES_TRIPLE_DIR}")
    print("  <stem>_drums.npy:   (N_segs, 13, 768)")
    print("  <stem>_melodic.npy: (N_segs, 13, 768)")


if __name__ == "__main__":
    main()
