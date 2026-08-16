"""
Head-to-head test of language-ID feature variants, to find out whether *any*
formulation of LID carries region information on this repertoire.

The first attempt (5 s segments, MMS-LID posteriors over Demucs vocals) mostly
returned junk attractors — Breton, Javanese, Hawaiian — on sung audio. Speech
LID models are trained on speech; singing has sustained vowels, melisma and a
much wider pitch range, and ~20% of these tracks are instrumental, where the
vocals stem is amplified separation residue.

Variants tested (all reuse the cached vocal stems, so no Demucs cost):
  post_5s    posteriors, 5 s segments        — the original formulation
  post_20s   posteriors, 20 s segments       — LID wants utterance-length audio
  embed_20s  pooled hidden state, 20 s       — representation, not the argmax
  raw_20s    posteriors on unseparated audio — is Demucs helping or hurting?
  embed_raw  pooled hidden state, unseparated

Each variant is reduced to one song-level vector, then a logistic-regression
probe is trained on val and evaluated on test. val and test are album-disjoint
from each other, so this is a fair separability test. Chance is 12.5%.

Usage:
    python src/lid_variants.py --variants post_5s post_20s embed_20s raw_20s
"""

import argparse
import os
import sys

import numpy as np
import torch
import librosa
import soundfile as sf
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.decomposition import PCA
from tqdm import tqdm
from transformers import AutoFeatureExtractor, Wav2Vec2ForSequenceClassification

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import CLASS_NAMES, NUM_CLASSES
from dataset import _load_split_metadata
from extract_features_lid import (LID_MODEL, LID_SR, FEATURES_LID_DIR,
                                  rms_normalize, build_file_index)

VARIANTS = ["post_5s", "post_20s", "embed_20s", "raw_20s", "embed_raw"]


def segments(audio, sr, seconds):
    n = int(seconds * sr)
    return [np.pad(audio[i:i + n], (0, max(0, n - len(audio[i:i + n]))))
            for i in range(0, max(len(audio), n), n)]


@torch.no_grad()
def encode(segs, model, fe, device, want_embed, batch=4):
    outs = []
    for i in range(0, len(segs), batch):
        inp = fe(segs[i:i + batch], sampling_rate=LID_SR,
                 return_tensors="pt", padding=True)
        inp = {k: v.to(device) for k, v in inp.items()}
        if want_embed:
            h = model.wav2vec2(**inp).last_hidden_state    # (B, T, H)
            outs.append(h.mean(1).float().cpu().numpy())
        else:
            outs.append(model(**inp).logits.float().cpu().numpy())
    return np.concatenate(outs)


def song_vector(stem, split, variant, model, fe, device, file_index):
    """One vector per song for the given variant, or None if audio is missing."""
    want_embed = variant.startswith("embed")
    use_raw = "raw" in variant
    secs = 5 if variant.endswith("_5s") else 20

    if use_raw:
        path = file_index.get(stem + ".mp3")
        if path is None or not os.path.exists(path):
            return None
        audio, _ = librosa.load(path, sr=LID_SR, mono=True)
        audio = rms_normalize(audio)
    else:
        path = os.path.join(FEATURES_LID_DIR, split, "vocals", stem + ".flac")
        if not os.path.exists(path):
            return None
        audio, _ = sf.read(path, dtype="float32")

    feats = encode(segments(audio, LID_SR, secs), model, fe, device, want_embed)
    return feats.mean(0)


def build(meta_split, stem_split, variant, model, fe, device, file_index):
    """
    meta_split supplies labels, stem_split names the cached-stem directory.
    They differ for test_simplified, which is a relabelled view of test audio.
    """
    meta = _load_split_metadata(meta_split)
    X, y = [], []
    for stem, label, _ in tqdm(meta, desc=f"{variant}/{meta_split}", leave=False):
        v = song_vector(stem, stem_split, variant, model, fe, device, file_index)
        if v is not None:
            X.append(v)
            y.append(label)
    return np.stack(X), np.array(y)


def probe(Xtr, ytr, Xte, yte, n_comp=48):
    n_comp = min(n_comp, Xtr.shape[0] - 1, Xtr.shape[1])
    clf = make_pipeline(StandardScaler(), PCA(n_components=n_comp, random_state=0),
                        LogisticRegression(max_iter=5000, C=1.0,
                                           class_weight="balanced"))
    clf.fit(Xtr, ytr)
    pred = clf.predict(Xte)
    per_class = {}
    for c in range(NUM_CLASSES):
        m = yte == c
        if m.sum():
            per_class[CLASS_NAMES[c]] = float((pred[m] == c).mean())
    return float((pred == yte).mean()), per_class


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", nargs="+", default=VARIANTS, choices=VARIANTS)
    ap.add_argument("--train_split", default="val")
    ap.add_argument("--test_split", default="test_simplified")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    model = Wav2Vec2ForSequenceClassification.from_pretrained(LID_MODEL).to(device).eval()
    fe = AutoFeatureExtractor.from_pretrained(LID_MODEL)
    file_index = build_file_index(os.environ["NAVAHI_ROOT"])

    # test_simplified metadata maps onto the cached 'test' stem directory.
    stem_split = {"test_simplified": "test"}.get(args.test_split, args.test_split)

    print(f"\nprobe: train on {args.train_split}, test on {args.test_split} "
          f"(chance {100/NUM_CLASSES:.1f}%)\n")
    results = {}
    for v in args.variants:
        Xtr, ytr = build(args.train_split, args.train_split, v,
                         model, fe, device, file_index)
        Xte, yte = build(args.test_split, stem_split, v,
                         model, fe, device, file_index)
        acc, per_class = probe(Xtr, ytr, Xte, yte)
        results[v] = (acc, per_class, Xtr.shape[1])
        print(f"{v:<11} dim={Xtr.shape[1]:<5} train={len(ytr):<4} test={len(yte):<4} "
              f"acc={acc*100:6.2f}%", flush=True)

    print(f"\n{'='*66}\nPer-class accuracy by variant\n{'='*66}")
    hdr = f"{'class':<28}" + "".join(f"{v[:9]:>10}" for v in args.variants)
    print(hdr)
    for c in CLASS_NAMES:
        row = f"{c[:27]:<28}"
        for v in args.variants:
            row += f"{results[v][1].get(c, float('nan'))*100:>9.1f}%"
        print(row)


if __name__ == "__main__":
    main()
