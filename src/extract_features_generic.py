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

    # m-a-p/music2vec-v1 ships a config.json whose `vocab_size` holds a
    # filesystem path rather than an int; the strict config validator rejects it
    # at load time, so passing vocab_size as a kwarg is too late. Copy the repo
    # locally, repair the field on disk, and load from there.
    model_src = args.model
    try:
        model = AutoModel.from_pretrained(model_src, trust_remote_code=True)
    except Exception as e:
        print(f"  direct load failed ({type(e).__name__}); patching config", flush=True)
        import json, shutil
        from huggingface_hub import snapshot_download
        got = snapshot_download(args.model,
                                allow_patterns=["*.json", "*.py", "*.bin", "*.safetensors"])
        model_src = os.path.join(os.environ.get("HF_HOME", "/tmp"),
                                 args.model.split("/")[-1] + "-patched")
        os.makedirs(model_src, exist_ok=True)
        for f in os.listdir(got):
            s = os.path.join(got, f)
            if os.path.isfile(s):
                shutil.copy2(s, os.path.join(model_src, f))
        cpath = os.path.join(model_src, "config.json")
        conf = json.load(open(cpath))
        if not isinstance(conf.get("vocab_size"), int):
            conf["vocab_size"] = 32
            json.dump(conf, open(cpath, "w"), indent=2)
        model = AutoModel.from_pretrained(model_src, trust_remote_code=True)
    model = model.to(device).eval()
    # NB: the per-file loop below rebinds `src` to the audio path, so the model
    # source is kept in its own name.
    proc = Wav2Vec2FeatureExtractor.from_pretrained(model_src, trust_remote_code=True)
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
