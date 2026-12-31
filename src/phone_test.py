"""
Phone test: do models trained on optical-sensor clips work on smartphone recordings?
Owner: Adiba Anam | Branch: evaluation_0112430538

Needs: the Abuzz recordings in data/processed/abuzz (see below), and the
trained models in results/saved_models (run the four model files first).
Abuzz is used for testing only; no model ever trains on it.

Folder layout: the species must be in a folder name or the file name, e.g.
    data/processed/abuzz/Aedes aegypti/rec_001.wav
    data/processed/abuzz/Culex quinquefasciatus/rec_014.wav
Files of other species are skipped. WAV, FLAC, OGG and MP3 are read directly
(any sampling rate, mono or stereo); convert other formats with ffmpeg first.

Run from the project root:
    python src/phone_test.py

What it does
  1. cuts each recording into 0.625 s windows and keeps the loudest ones
  2. extracts the same features as for Wingbeats
  3. every saved model predicts each window; the most common answer is the
     prediction for the whole recording
  4. saves: data/metadata/metadata_abuzz.csv
            results/metrics/phone_test.csv              scores per model
            results/metrics/phone_test_predictions.csv  answer per recording
            results/figures/phone_test.png
"""
import argparse
import os
import sys
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import (AEDES, CLIP_SAMPLES, FIGURES_DIR, METADATA_DIR, METRICS_DIR, MODELS_DIR,
                        ROOT, SPECIES_KEYWORDS)
from src.evaluate import MODEL_ORDER, NICE_NAMES, TASKS, scores
from src.features import extract
from src.preprocess import fix_length, normalize, read_audio
from src.split import feature_columns, load_features

ABUZZ_DIR = ROOT / "data" / "processed" / "abuzz"
AUDIO_EXT = {".wav", ".flac", ".ogg", ".mp3"}


def species_of(path):
    """Find the species in any folder name or the file name."""
    for part in reversed(path.parts):
        name = part.lower()
        for keyword, label in SPECIES_KEYWORDS.items():
            if keyword in name:
                return label
    return None


def scan(folder):
    rows, skipped = [], 0
    for dirpath, _, filenames in os.walk(folder):
        for fn in sorted(filenames):
            path = Path(dirpath) / fn
            if path.suffix.lower() not in AUDIO_EXT:
                continue
            species = species_of(path.relative_to(folder))
            if species is None:
                skipped += 1
                continue
            rows.append({"path": path.relative_to(ROOT).as_posix(), "species": species,
                         "is_aedes": int(species in AEDES)})
    if skipped:
        print(f"Skipped {skipped} files with no matching species in their name or folder.")
    return pd.DataFrame(rows)


def loudest_windows(y, max_windows, n=CLIP_SAMPLES):
    """0.625 s windows with 50 % overlap; keep the loudest ones (mosquito closest to the phone)."""
    y = y - y.mean()
    if len(y) <= n:
        return [normalize(fix_length(y, n))]
    windows = [y[s:s + n] for s in range(0, len(y) - n + 1, n // 2)]
    rms = np.array([np.sqrt(np.mean(w ** 2)) for w in windows])
    keep = sorted(np.argsort(rms)[::-1][:max_windows])
    return [normalize(windows[i]) for i in keep if rms[i] > 0]


def recording_features(path, max_windows):
    try:
        y = read_audio(ROOT / path)
        return [extract(w) for w in loudest_windows(y, max_windows)]
    except Exception as e:
        print(f"  could not process {path}: {e}")
        return []


def majority(values):
    return values.value_counts().index[0]


def plot(results, path):
    t = results[results["level"] == "recording"]
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    names = [m for m in MODEL_ORDER if m in set(t["model"])]
    x = np.arange(len(names))
    for i, task in enumerate(TASKS):
        vals = [t[(t["model"] == m) & (t["task"] == task)]["f1"].mean() for m in names]
        bars = ax.bar(x + (i - 0.5) * 0.38, vals, 0.38,
                      label="6 species" if task == "species" else "Aedes vs non-Aedes")
        ax.bar_label(bars, fmt="%.2f", fontsize=8, padding=2)
    ax.set_xticks(x, [NICE_NAMES[m] for m in names])
    ax.set_ylim(0, 1.2)
    ax.set_ylabel("F1 score (per recording)")
    ax.set_title("Phone test on Abuzz smartphone recordings")
    ax.legend(fontsize=8, loc="upper center", ncol=2, frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main(folder, max_windows, n_jobs):
    if not folder.exists():
        sys.exit(f"Folder not found: {folder}\nPut the Abuzz recordings there first.")
    meta = scan(folder)
    if meta.empty:
        sys.exit("No recordings of the 6 species found. Check the folder and file names.")
    METADATA_DIR.mkdir(parents=True, exist_ok=True)
    meta.to_csv(METADATA_DIR / "metadata_abuzz.csv", index=False)
    print("Recordings per species:")
    print(meta["species"].value_counts().to_string())

    columns = feature_columns(load_features())
    models = {}
    for name in MODEL_ORDER:
        for task in TASKS:
            p = MODELS_DIR / f"{name}_{task}.joblib"
            if p.exists():
                models[(name, task)] = joblib.load(p)
    if not models:
        sys.exit("No saved models found. Run the model files in models/ first.")

    print(f"\nExtracting features from {len(meta):,} recordings (up to {max_windows} windows each) ...")
    per_rec = Parallel(n_jobs=n_jobs)(delayed(recording_features)(p, max_windows) for p in meta["path"])
    windows = pd.DataFrame([{"rec": i, **f} for i, feats in enumerate(per_rec) for f in feats])
    if windows.empty:
        sys.exit("No windows could be extracted.")
    windows = windows.merge(meta[["species", "is_aedes"]], left_on="rec", right_index=True)
    X = windows[columns]
    print(f"{len(windows):,} windows from {windows['rec'].nunique():,} recordings")

    rows, predictions = [], meta.copy()
    target = {"species": "species", "aedes": "is_aedes"}
    for (name, task), model in models.items():
        win_pred = pd.Series(model.predict(X), index=windows.index)
        rec_pred = win_pred.groupby(windows["rec"]).agg(majority)
        rec_true = meta.loc[rec_pred.index, target[task]]
        predictions.loc[rec_pred.index, f"{name}_{task}"] = rec_pred.values
        rows.append({"model": name, "task": task, "level": "window",
                     **scores(windows[target[task]], win_pred), "n": len(windows)})
        rows.append({"model": name, "task": task, "level": "recording",
                     **scores(rec_true, rec_pred), "n": len(rec_pred)})

    results = pd.DataFrame(rows)
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    results.to_csv(METRICS_DIR / "phone_test.csv", index=False, float_format="%.4f")
    predictions.to_csv(METRICS_DIR / "phone_test_predictions.csv", index=False)
    plot(results, FIGURES_DIR / "phone_test.png")

    show = results[results["level"] == "recording"][["model", "task", "accuracy", "f1", "aedes_recall", "n"]]
    print("\nScores per recording:")
    print(show.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print(f"\nSaved results in {METRICS_DIR.relative_to(ROOT)} and {FIGURES_DIR.relative_to(ROOT)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Test the saved models on Abuzz phone recordings.")
    parser.add_argument("--folder", type=Path, default=ABUZZ_DIR, help="folder with the recordings")
    parser.add_argument("--max-windows", type=int, default=20, help="loudest windows kept per recording")
    parser.add_argument("--n-jobs", type=int, default=-1, help="CPU cores to use (-1 = all)")
    args = parser.parse_args()
    main(args.folder.resolve(), args.max_windows, args.n_jobs)
