
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import FIGURES_DIR, METRICS_DIR


FEATURE_FAMILIES = (
    ("f0_hz", "Wingbeat frequency"),
    ("harm", "Harmonics"),
    ("mfcc", "MFCC"),
    ("spec_", "Spectral shape"),
    ("zcr", "Spectral shape"),
    ("band_", "Band energy"),
)
def family(feature):
   
    for prefix, name in FEATURE_FAMILIES:
        if feature.startswith(prefix):
            return name
    return "Other"


def importance_table(feature_names, impurity):
    
    names = list(feature_names)
    scores = np.asarray(impurity, dtype=float)
    if scores.ndim != 1 or len(scores) != len(names):
        raise ValueError("Expected one importance score per feature.")

    table = pd.DataFrame({
        "feature": names,
        "family": [family(name) for name in names],
        "impurity": scores,
    })
    return table.sort_values("impurity", ascending=False).reset_index(drop=True)


def save_importance(table, name, title, top=15):


    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    table.to_csv(METRICS_DIR / f"{name}_importance.csv", index=False, float_format="%.5f")
    families = table.groupby("family")["impurity"].sum().sort_values(ascending=False)
    families.to_csv(
        METRICS_DIR / f"{name}_importance_by_family.csv",
        header=True,
        float_format="%.5f",
    )

    top_features = table.head(top).iloc[::-1]
    fig, (features_ax, families_ax) = plt.subplots(
        1, 2, figsize=(12, 5.5), gridspec_kw={"width_ratios": [3, 2]}
    )
    features_ax.barh(top_features["feature"], top_features["impurity"], color="#E8743B")
    features_ax.set_xlabel("Impurity importance")
    features_ax.set_title(f"Top {len(top_features)} features")

    family_scores = families.iloc[::-1]
    families_ax.barh(family_scores.index, family_scores.values, color="#3FB8C8")
    families_ax.set_xlabel("Impurity importance (sum)")
    families_ax.set_title("By feature family")

    for ax in (features_ax, families_ax):
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    fig.suptitle(title)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(FIGURES_DIR / f"{name}_importance.png", dpi=150)
    plt.close(fig)

    print("\nTop 10 Decision Tree features:")
    print(table.head(10).to_string(index=False, float_format=lambda score: f"{score:.4f}"))
    print("\nImportance by feature family:")
    print(families.to_string(float_format=lambda score: f"{score:.4f}"))
    return families
