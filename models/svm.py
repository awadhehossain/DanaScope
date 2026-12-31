"""
Support Vector Machine (SVM) model
Owner: Adiba Anam | Branch: svm_0112430538

Run from the project root (after features.csv and src/evaluate.py are on main):
    python models/svm.py

For both tasks (6 species, and Aedes vs non-Aedes):
  1. tunes C, gamma and class_weight with 5-fold cross-validation
  2. trains the best settings on the full training set
  3. tests it on the 20 % test set (src/evaluate.py)

An RBF SVM gets slow on many rows, so the tuning uses a stratified sample of
6,000 training clips; the final model is trained on all 24,000.
"""
import sys
import time
from pathlib import Path

import joblib
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import MODELS_DIR, SEED
from src.split import load_split

try:
    from src.evaluate import evaluate
except ImportError:
    sys.exit("src/evaluate.py not found. Pull main after evaluate.py is merged.")

MODEL_NAME = "svm"
TUNE_ROWS = 6000


def build_model():
    """Return (model, param_grid). Same shape in every model file."""
    model = Pipeline([
        ("scaler", StandardScaler()),      # SVM needs features on the same scale
        ("clf", SVC(kernel="rbf", random_state=SEED)),
    ])
    param_grid = {
        "clf__C": [1, 10, 100],
        "clf__gamma": ["scale", 0.01, 0.1],
        "clf__class_weight": [None, "balanced"],
    }
    return model, param_grid


def tuning_sample(X_train, y_train):
    if len(X_train) <= TUNE_ROWS:
        return X_train, y_train
    X_tune, _, y_tune, _ = train_test_split(X_train, y_train, train_size=TUNE_ROWS,
                                            stratify=y_train, random_state=SEED)
    return X_tune, y_tune


def run(task):
    print(f"\n========== SVM | task: {task} ==========")
    X_train, X_test, y_train, y_test = load_split(task=task)
    model, grid = build_model()
    scoring = "f1_macro" if task == "species" else "f1"

    X_tune, y_tune = tuning_sample(X_train, y_train)
    search = GridSearchCV(model, grid, cv=5, scoring=scoring, n_jobs=-1, refit=False)
    start = time.time()
    search.fit(X_tune, y_tune)
    print(f"Best settings: {search.best_params_} (CV {scoring} = {search.best_score_:.3f}, "
          f"tuned on {len(X_tune):,} clips in {time.time() - start:.0f} s)")

    model.set_params(**search.best_params_)
    start = time.time()
    model.fit(X_train, y_train)
    train_time = time.time() - start
    n_sv = model.named_steps["clf"].n_support_.sum()
    print(f"Final model trained on {len(X_train):,} clips in {train_time:.1f} s "
          f"({n_sv:,} support vectors)")

    evaluate(model, X_test, y_test, f"{MODEL_NAME}_{task}", train_time=train_time)
    joblib.dump(model, MODELS_DIR / f"{MODEL_NAME}_{task}.joblib", compress=3)


if __name__ == "__main__":
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    for task in ("species", "aedes"):
        run(task)
    print("\nDone.")
