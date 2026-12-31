import argparse
import shutil
import subprocess
import sys
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import (CLIP_SAMPLES, FEATURES_CSV, FIGURES_DIR, METRICS_DIR, MODELS_DIR,
                        ROOT, SPECIES_KEYWORDS, SR)
from src.features import extract, spectrum
from src.preprocess import fix_length, normalize, read_audio
from src.split import feature_columns, split_indices

MODEL_ORDER = ["logistic_regression", "decision_tree", "random_forest", "svm"]
NICE_NAMES = {"logistic_regression": "Logistic Regression", "decision_tree": "Decision Tree",
              "random_forest": "Random Forest", "svm": "SVM"}
MAX_WINDOWS = 10
LINE = "=" * 60


# ---------------- picking the clip ----------------

def random_test_clip(species_word, seed):
    """A clip from the test split, so the models have never seen it."""
    if not FEATURES_CSV.exists():
        sys.exit("data/features/features.csv not found. Run the data pipeline first.")
    df = pd.read_csv(FEATURES_CSV)
    _, test_idx, _ = split_indices(df)
    test = df.iloc[test_idx]
    if species_word:
        test = test[test["species"].str.lower().str.contains(species_word.lower(), regex=False)]
        if test.empty:
            sys.exit(f"No test clip matches '{species_word}'. Try aegypti, albopictus, gambiae ...")
    row = test.sample(n=1, random_state=seed).iloc[0]
    return ROOT / row["path"], row["species"], "test clip, never seen in training"


def known_label(path):
    """True species of a file: from features.csv if it is a Wingbeats clip, else from its name."""
    if FEATURES_CSV.exists():
        df = pd.read_csv(FEATURES_CSV)
        try:
            rel = path.resolve().relative_to(ROOT).as_posix()
        except ValueError:
            rel = None
        match = df.index[df["path"] == rel]
        if len(match):
            train_idx, _, _ = split_indices(df)
            seen = "in the training data" if match[0] in set(train_idx) else "test clip, never seen in training"
            return df.loc[match[0], "species"], seen
    for part in reversed(path.parts):
        for keyword, label in SPECIES_KEYWORDS.items():
            if keyword in part.lower():
                return label, "from the file name"
    return None, None


# ---------------- audio and features ----------------

def windows_of(y):
    """One clip, or the loudest 0.625 s windows of a longer recording."""
    y = y - y.mean()
    if len(y) <= CLIP_SAMPLES * 1.5:
        return [normalize(fix_length(y))]
    wins = [y[s:s + CLIP_SAMPLES] for s in range(0, len(y) - CLIP_SAMPLES + 1, CLIP_SAMPLES // 2)]
    rms = np.array([np.sqrt(np.mean(w ** 2)) for w in wins])
    keep = sorted(np.argsort(rms)[::-1][:MAX_WINDOWS])
    return [normalize(wins[i]) for i in keep if rms[i] > 0]


# ---------------- models ----------------

def available_models():
    names = [m for m in MODEL_ORDER
             if (MODELS_DIR / f"{m}_species.joblib").exists() and (MODELS_DIR / f"{m}_aedes.joblib").exists()]
    if not names:
        sys.exit("No trained models in results/saved_models. Run the model files in models/ first.")
    return names


def best_model(names):
    """The model with the best species F1 in all_results.csv."""
    path = METRICS_DIR / "all_results.csv"
    if path.exists():
        t = pd.read_csv(path)
        t = t[(t["task"] == "species") & t["model"].isin(names)]
        if len(t):
            return t.loc[t["f1"].idxmax(), "model"]
    return "random_forest" if "random_forest" in names else names[0]


def predict(model, X):
    """(label, confidence, probabilities or None). Several windows are averaged or voted."""
    if hasattr(model, "predict_proba"):
        proba = pd.Series(model.predict_proba(X).mean(axis=0), index=model.classes_)
        return proba.idxmax(), proba.max(), proba
    votes = pd.Series(model.predict(X)).value_counts()
    return votes.index[0], votes.iloc[0] / votes.sum(), None


def columns_for(model, fallback):
    names = getattr(model, "feature_names_in_", None)
    return list(names) if names is not None else fallback


# ---------------- output ----------------

def bar(p, width=26):
    n = int(round(p * width))
    return "#" * n + "-" * (width - n)


def show_one(name, sp_model, ae_model, X, true_species):
    sp_label, sp_conf, proba = predict(sp_model, X[columns_for(sp_model, list(X.columns))])
    ae_label, ae_conf, _ = predict(ae_model, X[columns_for(ae_model, list(X.columns))])
    print(f" Model       : {NICE_NAMES[name]}")
    if proba is not None:
        print(" Species probabilities:")
        for species, p in proba.sort_values(ascending=False).items():
            print(f"   {species:<22} {bar(p)} {p:5.0%}")
    verdict = ""
    if true_species:
        verdict = "  -> CORRECT" if sp_label == true_species else f"  -> WRONG (true: {true_species})"
    print(f"\n Prediction  : {sp_label}  ({sp_conf:.0%}){verdict}")
    if int(ae_label) == 1:
        print(f" Dengue alert: AEDES - dengue carrier!  ({ae_conf:.0%})")
    else:
        print(f" Dengue alert: not Aedes  ({ae_conf:.0%})")
    return sp_label, int(ae_label)


def show_all(names, models, X, true_species):
    print(f" {'Model':<21}{'Species':<24}{'Dengue alert':<14}")
    print(" " + "-" * 58)
    result = None
    for name in names:
        sp_label, sp_conf, _ = predict(models[name][0], X[columns_for(models[name][0], list(X.columns))])
        ae_label, ae_conf, _ = predict(models[name][1], X[columns_for(models[name][1], list(X.columns))])
        mark = "" if not true_species else (" ok" if sp_label == true_species else " x")
        alert = "AEDES" if int(ae_label) == 1 else "not Aedes"
        print(f" {NICE_NAMES[name]:<21}{(sp_label + f' {sp_conf:.0%}' + mark):<24}{alert} {ae_conf:.0%}")
        result = result or (sp_label, int(ae_label))
    return result


def plot(wave, f0, title, show):
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    mag, freqs = spectrum(wave)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    t = np.arange(len(wave)) / SR * 1000
    ax1.plot(t, wave, lw=0.8, color="#3FB8C8")
    ax1.set_xlim(0, 60)
    ax1.set_xlabel("Time (ms)")
    ax1.set_title("Wingbeat signal (first 60 ms)")
    ax2.plot(freqs, mag / mag.max(), lw=0.8, color="#E8743B")
    for h in range(1, 5):
        if h * f0 < SR / 2:
            ax2.axvline(h * f0, ls="--", lw=0.8, color="grey")
    ax2.text(f0, 1.02, f" {f0:.0f} Hz", color="grey", fontsize=9)
    ax2.set_xlim(0, SR / 2)
    ax2.set_xlabel("Frequency (Hz)")
    ax2.set_title("Spectrum (dashed = wingbeat frequency and harmonics)")
    for ax in (ax1, ax2):
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle(title, fontsize=13)
    fig.tight_layout()
    out = FIGURES_DIR / "demo_last.png"
    fig.savefig(out, dpi=150)
    print(f" Picture saved: {out.relative_to(ROOT)}")
    if show:
        plt.show()
    plt.close(fig)


def play(path):
    if sys.platform == "darwin":
        subprocess.run(["afplay", str(path)])
    elif sys.platform.startswith("win") and path.suffix.lower() == ".wav":
        import winsound
        winsound.PlaySound(str(path), winsound.SND_FILENAME)
    elif shutil.which("aplay"):
        subprocess.run(["aplay", "-q", str(path)])
    else:
        print(" (Cannot play this file here.)")


# ---------------- main ----------------

def main(args):
    if args.random:
        path, true_species, note = random_test_clip(args.species, args.seed)
    elif args.file:
        path = Path(args.file).expanduser().resolve()
        if not path.exists():
            sys.exit(f"File not found: {path}")
        true_species, note = known_label(path)
    else:
        sys.exit("Give a recording, or use --random. Example: python demo/demo.py --random")

    names = available_models()
    if args.model and args.model not in names:
        sys.exit(f"Model '{args.model}' is not trained yet. Available: {', '.join(names)}")
    chosen = [args.model] if args.model else ([best_model(names)] if not args.all else names)
    models = {n: (joblib.load(MODELS_DIR / f"{n}_species.joblib"),
                  joblib.load(MODELS_DIR / f"{n}_aedes.joblib")) for n in chosen}

    y = read_audio(path)
    wins = windows_of(y)
    X = pd.DataFrame([extract(w) for w in wins])
    f0 = float(X["f0_hz"].median())

    print(LINE)
    print(" DanaScope - live demo")
    print(LINE)
    try:
        shown = path.relative_to(ROOT).as_posix()
    except ValueError:
        shown = str(path)
    print(f" Clip        : {shown}")
    print(f" Length      : {len(y) / SR:.3g} s  ({len(wins)} window{'s' if len(wins) > 1 else ''} analysed)")
    print(f" Wingbeat    : {f0:.0f} Hz")
    if true_species:
        print(f" True species: {true_species}  ({note})")
    print(LINE)

    if args.play:
        play(path)
    if args.all:
        sp_label, ae_label = show_all(chosen, models, X, true_species)
    else:
        name = chosen[0]
        sp_label, ae_label = show_one(name, *models[name], X, true_species)
    print(LINE)

    alert = "AEDES - dengue carrier" if ae_label == 1 else "not Aedes"
    plot(wins[0], f0, f"Prediction: {sp_label}  |  {alert}", show=not args.no_plot)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="DanaScope live demo")
    parser.add_argument("file", nargs="?", help="path to a recording (wav, flac, ogg, mp3)")
    parser.add_argument("--random", action="store_true", help="use a random clip from the test set")
    parser.add_argument("--species", help="with --random: part of a species name, e.g. aegypti")
    parser.add_argument("--model", choices=MODEL_ORDER, help="use this model")
    parser.add_argument("--all", action="store_true", help="show all four models")
    parser.add_argument("--play", action="store_true", help="play the clip")
    parser.add_argument("--no-plot", action="store_true", help="do not open the picture")
    parser.add_argument("--seed", type=int, default=None, help="fix the random clip")
    main(parser.parse_args())