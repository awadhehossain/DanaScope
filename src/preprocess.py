import sys
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import CLIP_SAMPLES, SR


def read_audio(path):
    """Read an audio file as mono float32 at 8 kHz."""
    y, sr = sf.read(str(path), dtype="float32", always_2d=True)
    y = y.mean(axis=1)                      # stereo -> mono
    if sr != SR:
        y = librosa.resample(y, orig_sr=sr, target_sr=SR)
    return y.astype(np.float32)


def fix_length(y, n=CLIP_SAMPLES):
    """Cut or zero-pad a signal to exactly n samples."""
    if len(y) >= n:
        return y[:n]
    return np.pad(y, (0, n - len(y)))


def normalize(y):
    """Remove any DC offset and scale so the loudest point is 1."""
    y = y - y.mean()
    peak = np.abs(y).max()
    return y / peak if peak > 0 else y


def load_clip(path):
    """Read one Wingbeats clip, ready for feature extraction."""
    return normalize(fix_length(read_audio(path)))


def split_into_windows(y, n=CLIP_SAMPLES, hop=None, min_rms=0.01):
    """
    Cut a long recording (e.g. an Abuzz phone clip) into 0.625 s windows.
    Windows that are almost silent (RMS below min_rms of the loudest
    part) are dropped. Each window is normalized.
    """
    hop = hop or n
    y = y - y.mean()
    if len(y) < n:
        return [normalize(fix_length(y, n))]
    windows = [y[s:s + n] for s in range(0, len(y) - n + 1, hop)]
    rms = np.array([np.sqrt(np.mean(w ** 2)) for w in windows])
    keep = rms >= min_rms * rms.max() if rms.max() > 0 else rms > 0
    return [normalize(w) for w, k in zip(windows, keep) if k]