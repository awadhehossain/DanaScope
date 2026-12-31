

import sys
from pathlib import Path
from time import perf_counter

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import GridSearchCV
from sklearn.tree import DecisionTreeClassifier, export_text, plot_tree

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import FIGURES_DIR, METRICS_DIR, MODELS_DIR, SEED
from src.importance import importance_table, save_importance
from src.split import load_split

try:
    from src.evaluate import evaluate
except ModuleNotFoundError as exc:
    if exc.name != "src.evaluate":
        raise
    raise SystemExit("src/evaluate.py is missing. Pull main after it is merged.") from exc


MODEL_NAME = "decision_tree"
RULE_DEPTH = 3


def build_model():

    model = DecisionTreeClassifier(random_state=SEED)
    param_grid = {
        "max_depth": [5, 10, 15, 20, None],
        "min_samples_leaf": [1, 5, 10, 20],
        "criterion": ["gini", "entropy"],
        "class_weight": [None, "balanced"],
    }
    return model, param_grid


def save_rules(best_model, X_train, y_train, X_test, y_test, task):
  
    small_tree = DecisionTreeClassifier(
        max_depth=RULE_DEPTH,
        criterion=best_model.criterion,
        class_weight=best_model.class_weight,
        random_state=SEED,
    )
    small_tree.fit(X_train, y_train)

    predictions = small_tree.predict(X_test)
    average = "macro" if task == "species" else "binary"
    accuracy = accuracy_score(y_test, predictions)
    f1 = f1_score(y_test, predictions, average=average)
    class_names = (
        [str(label) for label in small_tree.classes_]
        if task == "species"
        else ["Aedes" if label == 1 else "non-Aedes" for label in small_tree.classes_]
    )

    rules = export_text(
        small_tree,
        feature_names=list(X_train.columns),
        class_names=class_names,
        decimals=3,
    )
    header = (
        f"Decision Tree rules - {task} - depth {RULE_DEPTH}\n"
        f"Test accuracy {accuracy:.3f} | F1 {f1:.3f}\n"
        "Illustration only; model comparison uses the tuned tree.\n\n"
    )
    rules_path = METRICS_DIR / f"{MODEL_NAME}_{task}_rules.txt"
    rules_path.write_text(header + rules, encoding="utf-8")

    fig, ax = plt.subplots(figsize=(20, 8))
    plot_tree(
        small_tree,
        feature_names=list(X_train.columns),
        class_names=class_names,
        filled=True,
        rounded=True,
        impurity=False,
        proportion=True,
        precision=2,
        fontsize=8,
        ax=ax,
    )
    ax.set_title(f"Decision Tree: {task} (depth {RULE_DEPTH})")
    fig.savefig(
        FIGURES_DIR / f"{MODEL_NAME}_{task}_rules.png",
        dpi=150,
        bbox_inches="tight",
    )
    plt.close(fig)
    print(f"\nIllustrative tree (accuracy {accuracy:.3f}, F1 {f1:.3f}):\n{rules}")


def run(task):
    print(f"\n========== Decision Tree | {task} ==========")
    X_train, X_test, y_train, y_test = load_split(task=task)
    model, param_grid = build_model()
    scoring = "f1_macro" if task == "species" else "f1"

    search = GridSearchCV(model, param_grid, cv=5, scoring=scoring, n_jobs=-1)
    started = perf_counter()
    search.fit(X_train, y_train)
    train_time = perf_counter() - started
    best_model = search.best_estimator_

    print(f"Best parameters: {search.best_params_}")
    print(f"Cross-validation {scoring}: {search.best_score_:.3f}")
    print(f"Tree depth: {best_model.get_depth()}, leaves: {best_model.get_n_leaves():,}")

    evaluate(
        best_model,
        X_test,
        y_test,
        f"{MODEL_NAME}_{task}",
        train_time=train_time,
    )

    table = importance_table(
        X_train.columns,
        impurity=best_model.feature_importances_,
    )
    save_importance(
        table,
        f"{MODEL_NAME}_{task}",
        f"Decision Tree - {'6 species' if task == 'species' else 'Aedes vs non-Aedes'}",
    )
    save_rules(best_model, X_train, y_train, X_test, y_test, task)
    joblib.dump(best_model, MODELS_DIR / f"{MODEL_NAME}_{task}.joblib", compress=3)


if __name__ == "__main__":
    for directory in (MODELS_DIR, METRICS_DIR, FIGURES_DIR):
        directory.mkdir(parents=True, exist_ok=True)
    for task_name in ("species", "aedes"):
        run(task_name)
    print("\nDone.")
