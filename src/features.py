import argparse
import sys
from pathlib import Path

import librosa
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import FEATURES_CSV, FEATURES_DIR, METADATA_WINGBEATS, ROOT, SR
from src.preprocess import load_clip

N_MFCC = 13
N_FFT = 512
HOP = 128
F0_RANGE = (150, 1500)          # mosquito wingbeat frequencies (Hz)
BANDS = [(0, 250), (250, 500), (500, 750), (750, 1000),
         (1000, 1500), (1500, 2000), (2000, 3000), (3000, 4000)]

META_COLS = ["path", "species", "genus", "is_aedes", "group", "source"]


def spectrum(y):
    """Magnitude spectrum of the whole clip (Hann window) and its frequencies."""
    mag = np.abs(np.fft.rfft(y * np.hanning(len(y))))
    freqs = np.fft.rfftfreq(len(y), d=1 / SR)
    return mag, freqs


def peak_near(mag, freqs, f, tol=0.04):
    """Largest magnitude within +-4 % of frequency f."""
    band = (freqs >= f * (1 - tol)) & (freqs <= f * (1 + tol))
    return mag[band].max() if band.any() else 0.0


def extract(y):
    """Return a dict of features for one normalized clip."""
    feats = {}
    mag, freqs = spectrum(y)

    # wingbeat frequency and harmonics
    in_range = (freqs >= F0_RANGE[0]) & (freqs <= F0_RANGE[1])
    i0 = np.argmax(np.where(in_range, mag, 0))
    f0, a0 = freqs[i0], mag[i0] + 1e-12
    feats["f0_hz"] = f0
    for h in (2, 3, 4):
        feats[f"harm{h}_ratio"] = peak_near(mag, freqs, h * f0) / a0

    # MFCCs
    mfcc = librosa.feature.mfcc(y=y, sr=SR, n_mfcc=N_MFCC, n_fft=N_FFT, hop_length=HOP, n_mels=40, fmax=SR / 2)
    for k in range(N_MFCC):
        feats[f"mfcc{k + 1}_mean"] = mfcc[k].mean()
        feats[f"mfcc{k + 1}_std"] = mfcc[k].std()

    # spectral shape
    kw = dict(y=y, sr=SR, n_fft=N_FFT, hop_length=HOP)
    feats["spec_centroid"] = librosa.feature.spectral_centroid(**kw).mean()
    feats["spec_bandwidth"] = librosa.feature.spectral_bandwidth(**kw).mean()
    feats["spec_rolloff"] = librosa.feature.spectral_rolloff(**kw).mean()
    feats["spec_flatness"] = librosa.feature.spectral_flatness(y=y, n_fft=N_FFT, hop_length=HOP).mean()
    feats["zcr"] = librosa.feature.zero_crossing_rate(y, frame_length=N_FFT, hop_length=HOP).mean()

    # share of energy per frequency band
    power = mag ** 2
    total = power.sum() + 1e-12
    for lo, hi in BANDS:
        feats[f"band_{lo}_{hi}"] = power[(freqs >= lo) & (freqs < hi)].sum() / total
    return feats


def features_for_file(path):
    try:
        return extract(load_clip(ROOT / path))
    except Exception as e:          # a broken file should not stop 30,000 others
        print(f"  could not process {path}: {e}")
        return None


def main(n_jobs):
    if not METADATA_WINGBEATS.exists():
        sys.exit(f"{METADATA_WINGBEATS.relative_to(ROOT)} not found. Run: python src/load_data.py")
    meta = pd.read_csv(METADATA_WINGBEATS)
    print(f"Extracting features from {len(meta):,} clips ...")

    rows = Parallel(n_jobs=n_jobs, batch_size=64)(
        delayed(features_for_file)(p) for p in tqdm(meta["path"], unit="clip"))

    ok = [r is not None for r in rows]
    if not all(ok):
        print(f"Dropped {ok.count(False)} clips that could not be processed.")
    feats = pd.DataFrame([r for r in rows if r is not None])
    out = pd.concat([meta.loc[ok, META_COLS].reset_index(drop=True), feats], axis=1)

    FEATURES_DIR.mkdir(parents=True, exist_ok=True)
    out.to_csv(FEATURES_CSV, index=False, float_format="%.6g")
    print(f"Saved {len(out):,} rows x {feats.shape[1]} features to {FEATURES_CSV.relative_to(ROOT)}")
    print("\nAverage wingbeat frequency (f0) per species:")
    print(out.groupby("species")["f0_hz"].median().round(0).to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Extract features for every clip in the metadata.")
    parser.add_argument("--n-jobs", type=int, default=-1, help="CPU cores to use (-1 = all)")
    main(parser.parse_args().n_jobs)