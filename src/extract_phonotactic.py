"""
Phone-sequence extraction for dialect classification (PRLM-style).

Language ID asks "which of N languages is this?". Dialect identity is finer:
Luri vs Persian, Bakhtiari vs Luri, Talysh vs Gilaki vs Mazandarani are
dialect-level distinctions a 1024-way language classifier is not built to make.
The speech literature's standard answer is phone recognition followed by
language modelling — recognise the phone sequence, then classify on
**phonotactics**: which sound sequences occur, and how often.

Two reasons to expect this where LID struggled:
  * it is a different signal from LID posteriors, so its errors should
    decorrelate from the existing streams — the property that decides whether
    a stream is worth fusing, and the one drums lacked;
  * phone inventories survive singing better than whole-utterance language
    identity, and that mismatch is what produced nonsense LID labels
    (Breton, Hawaiian) on this repertoire.

This script saves the **collapsed phone-id sequence** per song rather than a
histogram. The recogniser has 392 phones, so unigrams+bigrams would be 154,056
dimensions against 1287 songs — hopeless. Keeping sequences lets the n-gram
vocabulary be fitted on the training split only, at classification time.

Saved per song:
  <stem>_phon.npy   (T,) int16 collapsed phone ids

Usage:
    python src/extract_phonotactic.py --split train
"""

import argparse
import json
import os
import sys

import numpy as np
import torch
import librosa
from tqdm import tqdm
from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2ForCTC

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import NAVAHI_ROOT
from extract_features_lid import build_file_index, load_split_filenames, rms_normalize

PHON_MODEL = "facebook/wav2vec2-lv-60-espeak-cv-ft"
PHON_SR = 16000
SEG_SEC = 20

OUT_DIR = os.environ.get("NAVAHI_FEATURES_PHON_DIR",
                         "/lustre07/scratch/pmohseni/navahi-features-phon")


def segments(audio, sr, seconds):
    n = seconds * sr
    return [np.pad(a, (0, max(0, n - len(a))))
            for a in (audio[i:i + n] for i in range(0, max(len(audio), n), n))]


@torch.no_grad()
def phone_ids(segs, model, fe, device, blank, batch=4):
    """CTC greedy decode -> phone ids with blanks and repeats collapsed."""
    out = []
    for i in range(0, len(segs), batch):
        inp = fe(segs[i:i + batch], sampling_rate=PHON_SR,
                 return_tensors="pt", padding=True)
        inp = {k: v.to(device) for k, v in inp.items()}
        pred = model(**inp).logits.argmax(-1).cpu().numpy()
        for row in pred:
            keep, prev = [], -1
            for t in row:
                if t != prev and t != blank:
                    keep.append(int(t))
                prev = int(t)
            out.extend(keep)
    return np.asarray(out, dtype=np.int16)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="all",
                    choices=["train", "val", "test", "all"])
    ap.add_argument("--seconds", type=int, default=SEG_SEC)
    ap.add_argument("--batch", type=int, default=4)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}  |  {PHON_MODEL}")

    # AutoProcessor pulls in Wav2Vec2PhonemeCTCTokenizer, which needs the
    # `phonemizer` package for its text->phone backend. We only decode audio,
    # so load the feature extractor and read vocab.json directly.
    fe = Wav2Vec2FeatureExtractor.from_pretrained(PHON_MODEL)
    model = Wav2Vec2ForCTC.from_pretrained(PHON_MODEL).to(device).eval()
    blank = model.config.pad_token_id
    print(f"phone vocab: {model.config.vocab_size}  blank id: {blank}")

    os.makedirs(OUT_DIR, exist_ok=True)
    try:
        from huggingface_hub import hf_hub_download
        vocab = json.load(open(hf_hub_download(PHON_MODEL, "vocab.json")))
        with open(os.path.join(OUT_DIR, "phones.json"), "w") as f:
            json.dump({v: k for k, v in vocab.items()}, f)
    except Exception as e:
        print(f"  (vocab dump skipped: {e})")

    idx = build_file_index(NAVAHI_ROOT)
    splits = ["train", "val", "test"] if args.split == "all" else [args.split]
    for split in splits:
        out = os.path.join(OUT_DIR, split)
        os.makedirs(out, exist_ok=True)
        names = load_split_filenames(split)
        print(f"\n[{split}] {len(names)} files", flush=True)
        errs, lens = 0, []
        for fname in tqdm(names, desc=split):
            stem = os.path.splitext(fname)[0]
            dst = os.path.join(out, stem + "_phon.npy")
            if os.path.exists(dst):
                continue
            src = idx.get(fname)
            if src is None:
                errs += 1
                continue
            try:
                a, _ = librosa.load(src, sr=PHON_SR, mono=True)
                seq = phone_ids(segments(rms_normalize(a), PHON_SR, args.seconds),
                                model, fe, device, blank, args.batch)
                np.save(dst, seq)
                lens.append(len(seq))
            except Exception as e:
                errs += 1
                print(f"\n  ERROR {fname}: {e}", flush=True)
        if lens:
            print(f"  phones/song: median {int(np.median(lens))} "
                  f"p10 {int(np.percentile(lens,10))} p90 {int(np.percentile(lens,90))}")
        if errs:
            print(f"  {errs} errors in {split}")

    print(f"\nDone -> {OUT_DIR}")


if __name__ == "__main__":
    main()
