"""
Multipart-texture features for Iranian regional music.

"Multipart" here is used in the ICTM sense — several parts sounding
*simultaneously* — not multi-sectional form over time (that is
src/structure_features.py, a different phenomenon). The multipart textures
present in this repertoire are:

  * drone + melody      dotar, tanbur, neyanban sustaining a pitch under a
                        moving line
  * heterophony         instrument doubling the voice with independent
                        ornamentation, giving near-unison but non-identical
                        parts
  * parallel motion     parts moving in fixed intervals (4ths/5ths/octaves)
  * responsorial        leader alternating with group (Bushehr, Kordestan,
                        Lorestan)

Descriptors, all computed from raw audio via a harmonic salience function:

  poly_*    number of simultaneously salient pitches per frame — the degree of
            multipart texture, and its variability over the piece
  ivl_*     histogram of intervals between concurrent pitches (12 semitone
            classes) — unison/octave dominance indicates heterophony, strong
            5ths/4ths indicate parallel organum-like motion
  drone_*   longest and mean sustained run of a single pitch class, and how
            much energy sits in the most-sustained class — drone presence
  sync_*    onset synchrony between parts — homophonic (aligned) vs polyphonic
            (independent) attack behaviour
  resp_*    alternation of vocal-band energy at phrase scale — responsorial
            leader/group exchange

Usage:
    python src/multipart_features.py --split train_g --out DIR
    python src/multipart_features.py --probe          # train_g -> val_g
"""

import argparse
import os
import sys

import numpy as np
import librosa

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import CLASS_NAMES, NUM_CLASSES, NAVAHI_ROOT
from dataset import _load_split_metadata
from extract_features_lid import build_file_index

SR = 22050
BPO = 36                     # 3 bins per semitone, enough to see near-unison
N_OCT = 5
MAX_SEC = 240                # cap analysis length for cost
OUT_DEFAULT = "/lustre07/scratch/pmohseni/navahi-features-multipart"


def _salience(y, sr):
    n_bins = BPO * N_OCT
    fmin = librosa.note_to_hz("C2")
    C = np.abs(librosa.cqt(y, sr=sr, fmin=fmin, n_bins=n_bins,
                           bins_per_octave=BPO, hop_length=512))
    freqs = librosa.cqt_frequencies(n_bins, fmin=fmin, bins_per_octave=BPO)
    S = librosa.salience(C, freqs=freqs, harmonics=[1, 2, 3, 4],
                         weights=[1.0, 0.5, 0.33, 0.25], fill_value=0)
    return S, C


def _frame_peaks(col, thresh):
    """Indices of local maxima above threshold — the concurrent pitches."""
    out = []
    for i in range(1, len(col) - 1):
        if col[i] > thresh and col[i] >= col[i - 1] and col[i] >= col[i + 1]:
            out.append(i)
    return out


def multipart_vector(path):
    y, sr = librosa.load(path, sr=SR, mono=True, duration=MAX_SEC)
    if len(y) < sr:
        return None
    y = y / (np.sqrt(np.mean(y ** 2)) + 1e-9) * 0.1
    S, C = _salience(y, sr)
    S = S / (S.max() + 1e-9)
    T = S.shape[1]
    thresh = 0.25

    # ── polyphony degree: concurrent salient pitches per frame ───────────────
    counts, ivl = [], np.zeros(12, dtype=np.float64)
    for t in range(0, T, 2):
        pk = _frame_peaks(S[:, t], thresh)
        counts.append(len(pk))
        for a in range(len(pk)):
            for b in range(a + 1, len(pk)):
                semis = abs(pk[b] - pk[a]) / (BPO / 12.0)
                ivl[int(round(semis)) % 12] += 1
    counts = np.asarray(counts, dtype=np.float64)
    if ivl.sum() > 0:
        ivl = ivl / ivl.sum()
    poly = [counts.mean(), counts.std(), float((counts >= 2).mean()),
            float((counts >= 3).mean()), float((counts <= 1).mean()),
            np.percentile(counts, 90)]

    # ── drone: a pitch class held under changing material ────────────────────
    # Earlier this thresholded each pitch class against its own mean+std over
    # time, which almost never fires on a genuinely constant drone: a pitch
    # that is always present has a low std, so mean+std sits above its own
    # sustained level. Longest runs came out at 1-2% of the song for a
    # repertoire built on dotar/tanbur drones. Test *relative dominance within
    # each frame* instead — a drone is a pitch class that stays among the
    # strongest frame after frame.
    chroma = librosa.feature.chroma_cqt(C=C, bins_per_octave=BPO)
    ch = chroma / (chroma.max(axis=0, keepdims=True) + 1e-9)
    active = ch > 0.55
    runs, occ = [], []
    for pc in range(active.shape[0]):
        best = cur = 0
        for v in active[pc]:
            cur = cur + 1 if v else 0
            best = max(best, cur)
        runs.append(best)
        occ.append(active[pc].mean())
    runs = np.asarray(runs, dtype=np.float64) / max(1, active.shape[1])
    occ = np.asarray(occ, dtype=np.float64)
    # Persistence: how self-similar the chroma vector stays over time. A drone
    # holds one class constant while the melody moves, giving high persistence.
    cn = ch / (np.linalg.norm(ch, axis=0, keepdims=True) + 1e-9)
    persist = float(np.mean(np.sum(cn[:, :-1] * cn[:, 1:], axis=0))) if ch.shape[1] > 1 else 0.0
    drone = [runs.max(), runs.mean(), float(occ.max()),
             float(occ.max() - np.median(occ)), persist]

    # ── onset synchrony: aligned attacks (homophony) vs independent ──────────
    onset = librosa.onset.onset_strength(S=librosa.amplitude_to_db(C, ref=np.max), sr=sr)
    if onset.std() > 0:
        o = (onset - onset.mean()) / onset.std()
        peaks = float((o > 1.5).mean())
        ac = librosa.autocorrelate(o, max_size=min(200, len(o)))
        ac = ac / (ac[0] + 1e-9)
        sync = [peaks, float(o.std()), float(ac[1:].max()), float(ac[1:].mean())]
    else:
        sync = [0.0, 0.0, 0.0, 0.0]

    # ── responsorial: alternation of vocal-band energy at phrase scale ───────
    # Energy in the vocal band (~100-850 Hz). librosa.feature.rms infers
    # frame_length from S.shape[-2], so a sliced spectrogram must not be passed
    # to it; sum the band directly instead.
    Sf = np.abs(librosa.stft(y, n_fft=2048, hop_length=512))
    band = np.sqrt((Sf[10:80] ** 2).sum(axis=0))
    if len(band) > 20 and band.std() > 0:
        b = (band - band.mean()) / band.std()
        w = max(4, len(b) // 100)
        sm = np.convolve(b, np.ones(w) / w, mode="valid")
        ac = librosa.autocorrelate(sm, max_size=min(300, len(sm)))
        ac = ac / (ac[0] + 1e-9)
        resp = [float(np.abs(np.diff(np.sign(sm))).mean()), float(sm.std()),
                float(ac[5:].max() if len(ac) > 5 else 0.0)]
    else:
        resp = [0.0, 0.0, 0.0]

    return np.concatenate([poly, ivl, drone, sync, resp]).astype(np.float32)


FEATURE_NAMES = (
    [f"poly_{k}" for k in ["mean", "std", "ge2", "ge3", "le1", "p90"]] +
    [f"ivl_{i}" for i in range(12)] +
    [f"drone_{k}" for k in ["maxrun", "meanrun", "occ", "occspread", "persist"]] +
    [f"sync_{k}" for k in ["peakrate", "std", "acmax", "acmean"]] +
    [f"resp_{k}" for k in ["altrate", "std", "acmax"]]
)


def build(split, out_dir=None):
    idx = build_file_index(NAVAHI_ROOT)
    X, y, stems = [], [], []
    cache = os.path.join(out_dir, f"{split}.npz") if out_dir else None
    if cache and os.path.exists(cache):
        d = np.load(cache, allow_pickle=True)
        return d["X"], d["y"], list(d["stems"])
    for stem, label, _ in _load_split_metadata(split):
        p = idx.get(stem + ".mp3")
        if p is None:
            continue
        try:
            v = multipart_vector(p)
        except Exception:
            v = None
        if v is None:
            continue
        X.append(v); y.append(label); stems.append(stem)
    X = np.stack(X); y = np.array(y)
    if cache:
        os.makedirs(out_dir, exist_ok=True)
        np.savez_compressed(cache, X=X, y=y, stems=np.array(stems))
    return X, y, stems


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default=None)
    ap.add_argument("--out", default=OUT_DEFAULT)
    ap.add_argument("--probe", action="store_true")
    args = ap.parse_args()

    if args.split:
        X, y, s = build(args.split, args.out)
        print(f"{args.split}: {X.shape} -> {args.out}")
        return

    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import make_pipeline
    Xtr, ytr, _ = build("train_g", args.out)
    Xv, yv, _ = build("val_g", args.out)
    clf = make_pipeline(StandardScaler(),
                        LogisticRegression(max_iter=5000, class_weight="balanced"))
    clf.fit(Xtr, ytr)
    pred = clf.predict(Xv)
    print(f"\nMULTIPART texture: dim={Xtr.shape[1]}  val_g {(pred==yv).mean()*100:.2f}%  "
          f"(chance {100/NUM_CLASSES:.1f}%)")
    for c in range(NUM_CLASSES):
        m = yv == c
        if m.sum():
            print(f"   {CLASS_NAMES[c][:30]:<32} {(pred[m]==c).mean()*100:5.1f}%  (n={m.sum()})")
    lr = clf.named_steps["logisticregression"]
    imp = np.abs(lr.coef_).mean(0)
    order = np.argsort(imp)[::-1][:12]
    print("\nmost discriminative multipart descriptors:")
    for i in order:
        print(f"   {FEATURE_NAMES[i]:<16} {imp[i]:.3f}")


if __name__ == "__main__":
    main()
