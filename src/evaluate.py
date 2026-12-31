"""
Shared evaluation: the same metrics, tables and plots for every model.
Owner: Adiba Anam | Branch: evaluation_0112430538

Inside a model file:
    from src.evaluate import evaluate
    evaluate(model, X_test, y_test, "svm_species", train_time=12.3)

model_name must end in _species or _aedes.
train_time = seconds to train the final model once (search.refit_time_).

After all four models have been run, compare them:
    python src/evaluate.py

Saved for each model and task (results/metrics and results/figures):
    <name>.csv              accuracy, precision, recall, F1, Aedes recall, times
    <name>_report.csv       precision / recall / F1 for every class
    <name>_confusion.csv    confusion matrix (counts)
    <name>_confusion.png    confusion matrix picture
    all_results.csv         one row per model and task (the comparison table)
"""
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             f1_score, precision_score, recall_score)

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import AEDES, FIGURES_DIR, METRICS_DIR

ALL_RESULTS = METRICS_DIR / "all_results.csv"
TASKS = ("species", "aedes")
MODEL_ORDER = ["logistic_regression", "decision_tree", "random_forest", "svm"]
NICE_NAMES = {"logistic_regression": "Logistic Regression", "decision_tree": "Decision Tree",
              "random_forest": "Random Forest", "svm": "SVM"}
BINARY_NAMES = {0: "non-Aedes", 1: "Aedes"}
METRIC_COLS = ["accuracy", "precision", "recall", "f1", "aedes_recall"]


def is_binary(y):
    """True for the Aedes task (labels 0/1), False for the 6-species task."""
    return set(pd.unique(pd.Series(y))) <= {0, 1}


def aedes_recall(y_true, y_pred):
    """
    Share of real Aedes clips that the model also calls Aedes.
    Species task: predicting either Aedes species counts as a catch.
    """
    y_true = pd.Series(np.asarray(y_true))
    y_pred = pd.Series(np.asarray(y_pred))
    if is_binary(y_true):
        true_a, pred_a = y_true == 1, y_pred == 1
    else:
        true_a, pred_a = y_true.isin(AEDES), y_pred.isin(AEDES)
    return float((true_a & pred_a).sum() / true_a.sum()) if true_a.sum() else float("nan")


def scores(y_true, y_pred):
    """Accuracy, precision, recall, F1 (macro for species, binary for Aedes) and Aedes recall."""
    if is_binary(y_true):
        kw = dict(average="binary", pos_label=1)
    else:
        kw = dict(average="macro", labels=sorted(pd.unique(pd.Series(y_true))))
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0, **kw),
        "recall": recall_score(y_true, y_pred, zero_division=0, **kw),
        "f1": f1_score(y_true, y_pred, zero_division=0, **kw),
        "aedes_recall": aedes_recall(y_true, y_pred),
    }


def split_name(model_name, binary):
    """'svm_species' -> ('svm', 'species')"""
    for task in TASKS:
        if model_name.endswith("_" + task):
            return model_name[: -len(task) - 1], task
    return model_name, "aedes" if binary else "species"


def plot_confusion(cm, title, path):
    """Colour = % of each true class, text = count and %."""
    pct = cm.div(cm.sum(axis=1).replace(0, 1), axis=0) * 100
    annot = cm.astype(str) + "\n" + pct.round(0).astype(int).astype(str) + "%"
    size = 1.1 * len(cm) + 2.5
    fig, ax = plt.subplots(figsize=(size, size * 0.85))
    sns.heatmap(pct, annot=annot.values, fmt="", cmap="Blues", vmin=0, vmax=100,
                cbar_kws={"label": "% of true class"}, ax=ax)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
    plt.setp(ax.get_yticklabels(), rotation=0)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def update_all_results(result):
    """Keep one row per model and task in all_results.csv (a re-run replaces the old row)."""
    new = pd.DataFrame([result])
    if ALL_RESULTS.exists():
        table = pd.read_csv(ALL_RESULTS)
        table = table[~((table["model"] == result["model"]) & (table["task"] == result["task"]))]
        new = pd.concat([table, new], ignore_index=True) if len(table) else new
    new.to_csv(ALL_RESULTS, index=False, float_format="%.4f")


def evaluate(model, X_test, y_test, model_name, train_time=None):
    """Test a trained model and save every result. Returns the metrics as a dict."""
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    start = time.perf_counter()
    y_pred = model.predict(X_test)
    predict_ms = (time.perf_counter() - start) / len(X_test) * 1000

    binary = is_binary(y_test)
    model_id, task = split_name(model_name, binary)
    result = {"model": model_id, "task": task, **scores(y_test, y_pred),
              "train_time_s": round(train_time, 3) if train_time is not None else np.nan,
              "predict_ms_per_clip": round(predict_ms, 4), "n_test": len(y_test)}
    pd.DataFrame([result]).to_csv(METRICS_DIR / f"{model_name}.csv", index=False, float_format="%.4f")

    report = classification_report(y_test, y_pred, output_dict=True, zero_division=0)
    pd.DataFrame(report).T.to_csv(METRICS_DIR / f"{model_name}_report.csv", float_format="%.4f")

    labels = sorted(pd.unique(pd.Series(y_test)))
    names = [BINARY_NAMES.get(int(l), l) for l in labels] if binary else labels
    cm = pd.DataFrame(confusion_matrix(y_test, y_pred, labels=labels), index=names, columns=names)
    cm.to_csv(METRICS_DIR / f"{model_name}_confusion.csv")
    title = f"{NICE_NAMES.get(model_id, model_id)} - {'6 species' if task == 'species' else 'Aedes vs non-Aedes'}"
    plot_confusion(cm, title, FIGURES_DIR / f"{model_name}_confusion.png")
    update_all_results(result)

    print(classification_report(y_test, y_pred, digits=3, zero_division=0))
    print("Confusion matrix (rows = true, columns = predicted):")
    print(cm.to_string())
    print(f"\nAccuracy {result['accuracy']:.3f} | Precision {result['precision']:.3f} | "
          f"Recall {result['recall']:.3f} | F1 {result['f1']:.3f} | Aedes recall {result['aedes_recall']:.3f}")
    print(f"Saved results for {model_name} in {METRICS_DIR.parent}")
    return result


# ---------------- comparison of all models ----------------

def plot_comparison(table, task, path):
    metrics = ["accuracy", "precision", "recall", "f1"] + (["aedes_recall"] if task == "species" else [])
    labels = {"accuracy": "Accuracy", "precision": "Precision", "recall": "Recall",
              "f1": "F1", "aedes_recall": "Aedes recall"}
    n = len(table)
    width = 0.8 / n
    x = np.arange(len(metrics))
    fig, ax = plt.subplots(figsize=(2 + 1.8 * len(metrics), 4.8))
    for i, (_, row) in enumerate(table.iterrows()):
        values = [row[m] for m in metrics]
        bars = ax.bar(x + (i - (n - 1) / 2) * width, values, width,
                      label=NICE_NAMES.get(row["model"], row["model"]))
        ax.bar_label(bars, fmt="%.2f", fontsize=7, padding=2)
    ax.set_xticks(x, [labels[m] for m in metrics])
    ax.set_ylim(0, 1.2)
    ax.set_ylabel("Score")
    ax.set_title("Model comparison - " + ("6 species" if task == "species" else "Aedes vs non-Aedes"))
    ax.legend(loc="upper center", ncol=4, fontsize=8, frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def compare():
    if not ALL_RESULTS.exists():
        sys.exit("results/metrics/all_results.csv not found. Run the model files first.")
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    table = pd.read_csv(ALL_RESULTS)
    order = {m: i for i, m in enumerate(MODEL_ORDER)}
    for task in TASKS:
        t = table[table["task"] == task].copy()
        if t.empty:
            continue
        t = t.sort_values("model", key=lambda s: s.map(order).fillna(99)).reset_index(drop=True)
        t.to_csv(METRICS_DIR / f"comparison_{task}.csv", index=False, float_format="%.4f")
        plot_comparison(t, task, FIGURES_DIR / f"comparison_{task}.png")

        print(f"\n===== {'6 species' if task == 'species' else 'Aedes vs non-Aedes'} =====")
        show = t[["model"] + METRIC_COLS + ["train_time_s", "predict_ms_per_clip"]]
        print(show.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
        best_f1 = t.loc[t["f1"].idxmax()]
        best_aedes = t.loc[t["aedes_recall"].idxmax()]
        print(f"Best F1: {NICE_NAMES.get(best_f1['model'], best_f1['model'])} ({best_f1['f1']:.3f})")
        print(f"Best Aedes recall: {NICE_NAMES.get(best_aedes['model'], best_aedes['model'])} "
              f"({best_aedes['aedes_recall']:.3f})")
        missing = [NICE_NAMES[m] for m in MODEL_ORDER if m not in set(t["model"])]
        if missing:
            print(f"Not run yet: {', '.join(missing)}")
    print(f"\nSaved comparison tables in {METRICS_DIR} and charts in {FIGURES_DIR}")


if __name__ == "__main__":
    compare()
