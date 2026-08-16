"""
Generic SSL feature extraction on RAW (unseparated) audio.

Two motivations, both measured earlier in this project:

  * features are the bottleneck, not the head — a transformer over the cached
    MERT-95M features lost to the crude MLP, and every model reaches ~99%
    train accuracy. So a stronger encoder is the lever that remains.
  * separation hurts this repertoire — the triple-stream split cost 4.6 points
    and LID scored 48.4% on raw audio vs 43.2% on Demucs vocals. So the vocal
    encoder is worth re-running on raw audio too.

Saves <stem>.npy of shape (N_segs, n_hidden_states, hidden_dim), all layers,
mean-pooled over time within each segment — same layout as
extract_features.py, so the existing datasets read it unchanged.

Usage:
    python src/extract_features_generic.py --split train \
        --model m-a-p/MERT-v1-330M --sr 24000 --out_dir $SCRATCH/navahi-features-mert330
    python src/extract_features_generic.py --split train \
        --model facebook/wav2vec2-large-xlsr-53 --sr 16000 \
        --out_dir $SCRATCH/navahi-features-xlsr-raw
"""

import argparse
import os
import sys

import numpy as np
import torch
import librosa
from tqdm import tqdm
from transformers import AutoModel, Wav2Vec2FeatureExtractor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import NAVAHI_ROOT, SEGMENT_SEC
from extract_features_lid import build_file_index, load_split_filenames, rms_normalize


def segment_audio(audio, sr, seconds):
    n = seconds * sr
    return [np.pad(a, (0, max(0, n - len(a))))
            for a in (audio[i:i + n] for i in range(0, max(len(audio), n), n))]


@torch.no_grad()
def embed(segs, model, proc, sr, device, batch=4):
    out = []
    for i in range(0, len(segs), batch):
        inp = proc(segs[i:i + batch], sampling_rate=sr,
                   return_tensors="pt", padding=True)
        inp = {k: v.to(device) for k, v in inp.items()}
        hs = model(**inp, output_hidden_states=True).hidden_states  # L x (B,T,D)
        h = torch.stack(hs, dim=1).mean(2)                          # (B, L, D)
        out.append(h.float().cpu().numpy())
    return np.concatenate(out).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="all",
                    choices=["train", "val", "test", "all"])
    ap.add_argument("--model", required=True)
    ap.add_argument("--sr", type=int, required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--seconds", type=int, default=SEGMENT_SEC)
    ap.add_argument("--batch", type=int, default=4)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}  |  {args.model} @ {args.sr} Hz")

    idx = build_file_index(NAVAHI_ROOT)
    print(f"Indexed {len(idx)} audio files")

    model = AutoModel.from_pretrained(args.model, trust_remote_code=True).to(device).eval()
    proc = Wav2Vec2FeatureExtractor.from_pretrained(args.model, trust_remote_code=True)
    print(f"params: {sum(p.numel() for p in model.parameters())/1e6:.0f}M")

    splits = ["train", "val", "test"] if args.split == "all" else [args.split]
    for split in splits:
        out = os.path.join(args.out_dir, split)
        os.makedirs(out, exist_ok=True)
        names = load_split_filenames(split)
        print(f"\n[{split}] {len(names)} files", flush=True)
        errs = 0
        for fname in tqdm(names, desc=split):
            stem = os.path.splitext(fname)[0]
            dst = os.path.join(out, stem + ".npy")
            if os.path.exists(dst):
                continue
            src = idx.get(fname)
            if src is None:
                errs += 1
                continue
            try:
                a, _ = librosa.load(src, sr=args.sr, mono=True)
                feats = embed(segment_audio(rms_normalize(a), args.sr, args.seconds),
                              model, proc, args.sr, device, args.batch)
                np.save(dst, feats)
            except Exception as e:
                errs += 1
                print(f"\n  ERROR {fname}: {e}", flush=True)
        if errs:
            print(f"  {errs} errors in {split}")

    print(f"\nDone -> {args.out_dir}")


if __name__ == "__main__":
    main()
