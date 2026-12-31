"""
Noise test: how well does each model work when the recording is noisy?
Owner: Adiba Anam | Branch: evaluation_0112430538

Needs: the Wingbeats audio in data/raw/wingbeats, and the trained models in
results/saved_models (run the four model files first).

Run from the project root:
    python src/noise_test.py
    python src/noise_test.py --n-per-species 500     # more clips, slower

What it does
  1. takes test-set clips only (never clips the models were trained on)
  2. adds white noise at SNR 20, 10, 5 and 0 dB (lower = noisier)
  3. extracts the features again and asks every saved model
  4. saves the scores: results/metrics/noise_test.csv
     and charts:       results/figures/noise_test_species.png, noise_test_aedes.png
"""
import argparse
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
from src.config import FIGURES_DIR, METRICS_DIR, MODELS_DIR, ROOT, SEED
from src.evaluate import MODEL_ORDER, NICE_NAMES, TASKS, scores
from src.features import extract
from src.preprocess import load_clip, normalize
from src.split import feature_columns, load_features, split_indices

SNR_LEVELS = [None, 20, 10, 5, 0]          # None = the clean clip
TARGET = {"species": "species", "aedes": "is_aedes"}


def add_noise(y, snr_db, rng):
    """Add white noise so that signal power / noise power = snr_db."""
    signal_power = np.mean(y ** 2)
    noise_power = signal_power / (10 ** (snr_db / 10))
    return normalize(y + rng.normal(0, np.sqrt(noise_power), len(y)))


def noisy_features(path, snr_db, seed):
    y = load_clip(ROOT / path)
    if snr_db is not None:
        y = add_noise(y, snr_db, np.random.default_rng(seed))
    return extract(y)


def load_models():
    models = {}
    for name in MODEL_ORDER:
        for task in TASKS:
            path = MODELS_DIR / f"{name}_{task}.joblib"
            if path.exists():
                models[(name, task)] = joblib.load(path)
            else:
                print(f"  not found, skipped: {path.relative_to(ROOT)}")
    if not models:
        sys.exit("No saved models found. Run the model files in models/ first.")
    return models


def plot(results, task, path):
    t = results[results["task"] == task]
    levels = [lvl for lvl in ["clean", "20", "10", "5", "0"] if lvl in set(t["snr_db"])]
    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    for name in MODEL_ORDER:
        m = t[t["model"] == name].set_index("snr_db")
        if len(m):
            ax.plot(levels, m.loc[levels, "f1"], marker="o", label=NICE_NAMES[name])
    ax.set_xlabel("Noise level (SNR in dB; lower = noisier)")
    ax.set_ylabel("F1 score")
    ax.set_ylim(0, 1.05)
    ax.set_title("Noise test - " + ("6 species" if task == "species" else "Aedes vs non-Aedes"))
    ax.grid(axis="y", alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1), frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main(n_per_species, n_jobs):
    df = load_features()
    _, test_idx, _ = split_indices(df)
    test = (df.iloc[test_idx]
              .sample(frac=1, random_state=SEED)          # shuffle, then take n per species
              .groupby("species")
              .head(n_per_species)
              .reset_index(drop=True))
    if not (ROOT / test["path"].iloc[0]).exists():
        sys.exit(f"Audio not found: {test['path'].iloc[0]}\nPut the Wingbeats data in data/raw/wingbeats first.")
    columns = feature_columns(df)
    models = load_models()
    print(f"Testing {len(models)} models on {len(test):,} test clips at {len(SNR_LEVELS)} noise levels ...")

    rows = []
    for snr in SNR_LEVELS:
        label = "clean" if snr is None else str(snr)
        feats = Parallel(n_jobs=n_jobs, batch_size=32)(
            delayed(noisy_features)(p, snr, i) for i, p in enumerate(test["path"]))
        X = pd.DataFrame(feats)[columns]
        for (name, task), model in models.items():
            y_true = test[TARGET[task]]
            rows.append({"model": name, "task": task, "snr_db": label,
                         **scores(y_true, model.predict(X)), "n_clips": len(test)})
        done = pd.DataFrame(rows)
        f1s = done[done["snr_db"] == label].groupby("task")["f1"].mean()
        print(f"  SNR {label:>5}: mean F1 species {f1s.get('species', float('nan')):.3f} | "
              f"aedes {f1s.get('aedes', float('nan')):.3f}")

    results = pd.DataFrame(rows)
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    results.to_csv(METRICS_DIR / "noise_test.csv", index=False, float_format="%.4f")
    for task in TASKS:
        if (results["task"] == task).any():
            plot(results, task, FIGURES_DIR / f"noise_test_{task}.png")
            table = (results[results["task"] == task]
                     .pivot(index="model", columns="snr_db", values="f1")
                     .reindex(columns=[c for c in ["clean", "20", "10", "5", "0"]]))
            print(f"\nF1 by noise level - {task}:")
            print(table.to_string(float_format=lambda v: f"{v:.3f}"))
    print(f"\nSaved {METRICS_DIR.relative_to(ROOT) / 'noise_test.csv'} and charts in {FIGURES_DIR.relative_to(ROOT)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Test the saved models on noisy clips.")
    parser.add_argument("--n-per-species", type=int, default=200, help="test clips per species (default 200)")
    parser.add_argument("--n-jobs", type=int, default=-1, help="CPU cores to use (-1 = all)")
    args = parser.parse_args()
    main(args.n_per_species, args.n_jobs)
