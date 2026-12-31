import sys
from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import FEATURES_CSV, ROOT, SEED, TEST_SIZE

META_COLS = ["path", "species", "genus", "is_aedes", "group", "source"]
TASKS = {"species": "species", "aedes": "is_aedes"}


def load_features():
    if not FEATURES_CSV.exists():
        sys.exit(f"{FEATURES_CSV.relative_to(ROOT)} not found. Run: python src/features.py")
    return pd.read_csv(FEATURES_CSV)


def feature_columns(df):
    return [c for c in df.columns if c not in META_COLS]


def sessions(df):
    """Recording session of each clip = the folder that holds the file, e.g. D_17_02_09_17_25_50."""
    return df["species"] + "/" + df["path"].str.rsplit("/", n=2).str[-2]


def split_indices(df):
    """
    Train/test row indices, identical for every model and both tasks.
    Clips from the same recording session stay on one side (no leakage) when
    there are enough sessions; otherwise a normal stratified split is used.
    """
    n_splits = round(1 / TEST_SIZE)                  # 0.2 -> 5 folds -> 1 fold for test
    groups = sessions(df)
    groups_per_species = groups.groupby(df["species"]).nunique()
    if groups_per_species.min() >= n_splits:
        sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=SEED)
        train_idx, test_idx = next(sgkf.split(df, df["species"], groups=groups))
        return train_idx, test_idx, "grouped by recording session"
    train_idx, test_idx = train_test_split(
        df.index.to_numpy(), test_size=TEST_SIZE, stratify=df["species"], random_state=SEED)
    return train_idx, test_idx, "stratified random (not enough recording groups to group)"

def load_split(task="species", return_groups=False):
    """
    task = "species" -> y is the species name (6 classes)
    task = "aedes"   -> y is 1 for Aedes, 0 for the rest
    """
    if task not in TASKS:
        raise ValueError(f"task must be one of {list(TASKS)}")
    df = load_features()
    train_idx, test_idx, _ = split_indices(df)
    X = df[feature_columns(df)]
    y = df[TASKS[task]]
    out = (X.iloc[train_idx], X.iloc[test_idx], y.iloc[train_idx], y.iloc[test_idx])
    if return_groups:
        groups = sessions(df)
        out += (groups.iloc[train_idx], groups.iloc[test_idx])
    return out


if __name__ == "__main__":
    df = load_features()
    train_idx, test_idx, how = split_indices(df)
    print(f"Split method: {how}")
    print(f"Train: {len(train_idx):,} clips | Test: {len(test_idx):,} clips | Features: {len(feature_columns(df))}")
    counts = pd.DataFrame({
        "train": df.iloc[train_idx]["species"].value_counts(),
        "test": df.iloc[test_idx]["species"].value_counts(),
    })
    print("\nClips per species:")
    print(counts.to_string())