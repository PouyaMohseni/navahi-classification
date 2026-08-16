"""
Language-ID feature extraction: Demucs vocals stem → MMS-LID-1024 posteriors.

Rationale: Iranian regional repertoires are sung in different languages, and
the classes the dual-stream baseline gets wrong are exactly the ones a language
model separates natively — Turkmen (Golestan), Luri/Bakhtiari (Lorestan),
Azerbaijani (Azerbaijan). MERT is music-pretrained and wav2vec2-xlsr is
phonetic but not trained to *discriminate* languages, so this stream carries
evidence neither existing stream exposes.

  vocals (htdemucs) → 16 kHz mono → MMS-LID-1024 → (N_segs, 1024) logits

Segmentation matches SEGMENT_SEC (5 s) so the window count lines up with the
MERT/vocal streams and late fusion can combine them element-wise. Context is
recovered by stacking segments in the dataset (12 × 5 s = 60 s).

Saved per song:
  features_lid/<split>/<stem>_lid.npy      (N_segs, 1024) float32
  features_lid/<split>/vocals/<stem>.flac  16 kHz mono vocal stem (--save-stems)

The stems are kept because Phase 2/3 discarded theirs, forcing a full Demucs
re-run for this experiment; caching them makes future vocal-stream work free.

Usage:
    python src/extract_features_lid.py --split train
"""

import argparse
import json
import os
import sys

import numpy as np
import openpyxl
import torch
import librosa
import soundfile as sf
from tqdm import tqdm
from transformers import AutoFeatureExtractor, Wav2Vec2ForSequenceClassification
from huggingface_hub import hf_hub_download

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import NAVAHI_ROOT, SPLIT9_DIR, SEGMENT_SEC

LID_MODEL   = "facebook/mms-lid-1024"
LID_SR      = 16000
TARGET_DB   = -20.0
EPS         = 1e-9

FEATURES_LID_DIR = os.environ.get(
    "NAVAHI_FEATURES_LID_DIR",
    "/lustre07/scratch/pmohseni/navahi-features-lid")


def rms_normalize(audio: np.ndarray) -> np.ndarray:
    rms = np.sqrt(np.mean(audio ** 2))
    return audio * (10 ** (TARGET_DB / 20)) / (rms + EPS)


def segment_audio(audio: np.ndarray, sr: int, seconds: int = SEGMENT_SEC) -> list:
    seg_len = seconds * sr
    segs = []
    for start in range(0, len(audio), seg_len):
        s = audio[start:start + seg_len]
        if len(s) < seg_len:
            s = np.pad(s, (0, seg_len - len(s)))
        segs.append(s)
    return segs


def load_demucs(device):
    """Load htdemucs once — the triple-stream extractor reloaded it per song."""
    from demucs.pretrained import get_model
    model = get_model("htdemucs")
    model.to(device).eval()
    return model


def separate_vocals(audio_path, demucs, device):
    """
    Returns (vocals, raw_rms): vocals mono @ LID_SR, RMS-normalised, plus the
    stem's RMS *before* normalisation.

    The raw RMS matters: much of this repertoire is instrumental, and
    normalising a near-silent vocals stem to -20 dB amplifies separation
    residue into full-scale noise, which a language model will happily
    classify as something. Callers use raw_rms to tell real singing from
    amplified artefacts.
    """
    from demucs.apply import apply_model
    from demucs.audio import convert_audio

    audio_np, sr = librosa.load(audio_path, sr=None, mono=False)
    if audio_np.ndim == 1:
        audio_np = audio_np[np.newaxis, :]
    wav = torch.from_numpy(audio_np.astype(np.float32))
    wav = convert_audio(wav, sr, demucs.samplerate, demucs.audio_channels)
    wav = wav.unsqueeze(0).to(device)

    with torch.no_grad():
        sources = apply_model(demucs, wav, device=device)[0]

    vocals = sources[demucs.sources.index("vocals")].mean(0).cpu().numpy()
    vocals = librosa.resample(vocals, orig_sr=demucs.samplerate, target_sr=LID_SR)
    raw_rms = float(np.sqrt(np.mean(vocals ** 2)))
    return rms_normalize(vocals), raw_rms


@torch.no_grad()
def embed_lid(segments, model, fe, device, batch_size=8) -> np.ndarray:
    """Returns (N_segs, 1024) raw language logits."""
    out = []
    for i in range(0, len(segments), batch_size):
        batch = segments[i:i + batch_size]
        inputs = fe(batch, sampling_rate=LID_SR, return_tensors="pt", padding=True)
        inputs = {k: v.to(device) for k, v in inputs.items()}
        out.append(model(**inputs).logits.float().cpu().numpy())
    return np.concatenate(out).astype(np.float32)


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


def process_split(split, file_index, demucs, lid_model, fe, device, save_stems,
                  raw=False, seconds=SEGMENT_SEC):
    filenames = load_split_filenames(split)
    suffix = "_lidraw" if raw else "_lid"
    out_dir = os.path.join(FEATURES_LID_DIR, split)
    os.makedirs(out_dir, exist_ok=True)
    stem_dir = os.path.join(out_dir, "vocals")
    if save_stems and not raw:
        os.makedirs(stem_dir, exist_ok=True)

    print(f"\n[{split}] {len(filenames)} files", flush=True)
    errors = []
    rms_log = {}

    for fname in tqdm(filenames, desc=split):
        stem = os.path.splitext(fname)[0]
        lid_path = os.path.join(out_dir, stem + suffix + ".npy")
        if os.path.exists(lid_path):
            continue
        audio_path = file_index.get(fname)
        if audio_path is None:
            errors.append((fname, "not in index"))
            continue
        try:
            if raw:
                audio, _ = librosa.load(audio_path, sr=LID_SR, mono=True)
                audio = rms_normalize(audio)
            else:
                audio, raw_rms = separate_vocals(audio_path, demucs, device)
                rms_log[fname] = raw_rms
                if save_stems:
                    sf.write(os.path.join(stem_dir, stem + ".flac"), audio, LID_SR)
            feats = embed_lid(segment_audio(audio, LID_SR, seconds),
                              lid_model, fe, device)
            np.save(lid_path, feats)
        except Exception as e:
            errors.append((fname, str(e)))
            print(f"\n  ERROR {fname}: {e}", flush=True)

    # Vocal-stem energy separates real singing from amplified separation
    # residue on instrumental tracks; downstream code gates on this.
    if rms_log:
        with open(os.path.join(out_dir, "vocal_rms.json"), "w") as f:
            json.dump(rms_log, f, indent=2)
        vals = np.array(list(rms_log.values()))
        print(f"  vocal-stem RMS: median {np.median(vals):.5f}  "
              f"p10 {np.percentile(vals, 10):.5f}  p90 {np.percentile(vals, 90):.5f}")

    if errors:
        print(f"\n{len(errors)} errors in [{split}]:")
        for f, e in errors[:10]:
            print(f"  {f}: {e}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default="all",
                        choices=["train", "val", "test", "all"])
    parser.add_argument("--device", default="auto")
    parser.add_argument("--save-stems", action="store_true", default=True)
    parser.add_argument("--no-save-stems", dest="save_stems", action="store_false")
    parser.add_argument("--raw", action="store_true",
                        help="Skip Demucs and run LID on unseparated audio. "
                             "Measured better: probing MMS-LID posteriors gives "
                             "48.4%% on raw 20s audio vs 43.2%% on separated "
                             "vocals (12.5%% chance), and it removes the whole "
                             "separation cost.")
    parser.add_argument("--seconds", type=int, default=SEGMENT_SEC,
                        help="Segment length. 20 beats 5 (43.2%% vs 37.4%%): "
                             "LID expects utterance-length audio.")
    args = parser.parse_args()

    device = (torch.device("cuda" if torch.cuda.is_available() else "cpu")
              if args.device == "auto" else torch.device(args.device))
    print(f"Device: {device}")

    print("Building file index...")
    file_index = build_file_index(NAVAHI_ROOT)
    print(f"Indexed {len(file_index)} audio files")

    demucs = None
    if not args.raw:
        print("Loading htdemucs...")
        demucs = load_demucs(device)

    print(f"Loading {LID_MODEL}...")
    lid_model = Wav2Vec2ForSequenceClassification.from_pretrained(LID_MODEL).to(device).eval()
    fe = AutoFeatureExtractor.from_pretrained(LID_MODEL)

    # config.id2label is empty for this checkpoint; langs.txt holds the ordering
    # (one "- xxx" entry per line). Persist it so feature columns stay decodable.
    langs_path = hf_hub_download(LID_MODEL, "langs.txt")
    langs = [l.strip().lstrip("- ").strip() for l in open(langs_path) if l.strip()]
    os.makedirs(FEATURES_LID_DIR, exist_ok=True)
    np.save(os.path.join(FEATURES_LID_DIR, "langs.npy"), np.array(langs))
    print(f"LID label space: {len(langs)} languages")

    splits = ["train", "val", "test"] if args.split == "all" else [args.split]
    for split in splits:
        process_split(split, file_index, demucs, lid_model, fe, device,
                      args.save_stems, args.raw, args.seconds)

    print("\nLID extraction complete.")
    print(f"Saved to: {FEATURES_LID_DIR}")
    print("  <stem>_lid.npy: (N_segs, 1024) language logits")


if __name__ == "__main__":
    main()
