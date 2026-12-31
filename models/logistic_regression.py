import sys
import time
from pathlib import Path

import joblib
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             f1_score, precision_score, recall_score)
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import METRICS_DIR, MODELS_DIR, SEED
from src.split import load_split

try:                                   # Adiba's shared evaluation script, once it exists
    from src.evaluate import evaluate
except ImportError:
    evaluate = None

MODEL_NAME = "logistic_regression"


def build_model():
    """Return (model, param_grid). Same shape in every model file."""
    model = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(max_iter=3000, random_state=SEED)),
    ])
    param_grid = {
        "clf__C": [0.01, 0.1, 1, 10, 100],
        "clf__class_weight": [None, "balanced"],
    }
    return model, param_grid


def basic_metrics(y_true, y_pred, task, train_time):
    """Fallback metrics until src/evaluate.py is ready."""
    avg = "macro" if task == "species" else "binary"
    return {
        "model": MODEL_NAME, "task": task,
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, average=avg, zero_division=0),
        "recall": recall_score(y_true, y_pred, average=avg, zero_division=0),
        "f1": f1_score(y_true, y_pred, average=avg, zero_division=0),
        "train_time_s": round(train_time, 2),
    }


def save_coefficients(best, feature_names, task):
    """Coefficients of the scaled features: bigger = stronger influence."""
    clf = best.named_steps["clf"]
    if task == "aedes":
        coef = pd.DataFrame({"feature": feature_names, "coefficient": clf.coef_[0]})
        coef = coef.reindex(coef["coefficient"].abs().sort_values(ascending=False).index)
    else:
        coef = pd.DataFrame(clf.coef_.T, index=feature_names, columns=clf.classes_)
        coef.index.name = "feature"
        coef = coef.reset_index()
    path = METRICS_DIR / f"{MODEL_NAME}_coefficients_{task}.csv"
    coef.to_csv(path, index=False, float_format="%.4f")
    return coef


def run(task):
    print(f"\n========== Logistic Regression | task: {task} ==========")
    X_train, X_test, y_train, y_test = load_split(task=task)
    model, grid = build_model()
    scoring = "f1_macro" if task == "species" else "f1"
    search = GridSearchCV(model, grid, cv=5, scoring=scoring, n_jobs=-1)

    start = time.time()
    search.fit(X_train, y_train)
    train_time = time.time() - start
    best = search.best_estimator_
    print(f"Best settings: {search.best_params_} (CV {scoring} = {search.best_score_:.3f})")

    y_pred = best.predict(X_test)
    if evaluate is not None:
        evaluate(best, X_test, y_test, f"{MODEL_NAME}_{task}", train_time=search.refit_time_)
    else:
        metrics = basic_metrics(y_test, y_pred, task, train_time)
        pd.DataFrame([metrics]).to_csv(METRICS_DIR / f"{MODEL_NAME}_{task}.csv", index=False)
        labels = sorted(y_test.unique())
        cm = pd.DataFrame(confusion_matrix(y_test, y_pred, labels=labels), index=labels, columns=labels)
        cm.to_csv(METRICS_DIR / f"{MODEL_NAME}_confusion_{task}.csv")
        print(classification_report(y_test, y_pred, digits=3, zero_division=0))
        print("Confusion matrix (rows = true, columns = predicted):")
        print(cm.to_string())

    coef = save_coefficients(best, X_train.columns, task)
    if task == "aedes":
        print("\nTop 5 features for Aedes vs non-Aedes (positive = pushes towards Aedes):")
        print(coef.head(5).to_string(index=False))

    joblib.dump(best, MODELS_DIR / f"{MODEL_NAME}_{task}.joblib")


if __name__ == "__main__":
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    for task in ("species", "aedes"):
        run(task)
    print(f"\nDone. Results are in {METRICS_DIR.parent}")