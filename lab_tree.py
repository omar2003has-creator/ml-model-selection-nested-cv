import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline

NUMERIC_FEATURES = ["tenure", "monthly_charges", "total_charges",
                    "num_support_calls", "senior_citizen",
                    "has_partner", "has_dependents", "contract_months"]

def load_data(filepath="telecom_churn.csv", random_state=42):
    df = pd.read_csv(filepath)
    X = df[NUMERIC_FEATURES]
    y = df["churned"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=random_state
    )
    return X_train, X_test, y_train, y_test


# ─────────────────────────────────────────────
# PART 1 — GridSearchCV
# ─────────────────────────────────────────────

def run_grid_search(X_train, y_train):
    param_grid = {
        "n_estimators": [50, 100, 200],
        "max_depth": [3, 5, 10, 20, None],
        "min_samples_split": [2, 5, 10],
    }
    rf = RandomForestClassifier(class_weight="balanced", random_state=42)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    grid_search = GridSearchCV(
        rf, param_grid, scoring="f1", cv=cv,
        n_jobs=-1, refit=True, return_train_score=False
    )
    grid_search.fit(X_train, y_train)
    return grid_search


def plot_heatmap(grid_search, output_path="results/gridsearch_heatmap.png"):
    results = pd.DataFrame(grid_search.cv_results_)

    best_mss = grid_search.best_params_["min_samples_split"]
    subset = results[results["param_min_samples_split"] == best_mss].copy()

    subset["max_depth_label"] = subset["param_max_depth"].apply(
        lambda x: "None" if x is None else str(x)
    )
    depth_order = ["3", "5", "10", "20", "None"]
    pivot = subset.pivot_table(
        index="max_depth_label",
        columns="param_n_estimators",
        values="mean_test_score"
    ).reindex(depth_order)

    fig, ax = plt.subplots(figsize=(9, 5))
    sns.heatmap(
        pivot, annot=True, fmt=".3f", cmap="YlGnBu",
        linewidths=0.5, ax=ax, vmin=pivot.values.min() - 0.01
    )
    ax.set_title(
        f"GridSearchCV F1 Scores — RF (min_samples_split={best_mss})\n"
        f"Best params: {grid_search.best_params_}  |  Best F1: {grid_search.best_score_:.4f}"
    )
    ax.set_xlabel("n_estimators")
    ax.set_ylabel("max_depth")
    plt.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    print(f"Heatmap saved to {output_path}")


# ─────────────────────────────────────────────
# PART 2 — Nested Cross-Validation
# ─────────────────────────────────────────────

def nested_cv(X, y, model, param_grid, outer_random_state=99, inner_random_state=42):
    outer_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=outer_random_state)
    inner_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=inner_random_state)

    X_arr = X.values if hasattr(X, "values") else X
    y_arr = y.values if hasattr(y, "values") else y

    outer_scores = []
    inner_best_scores = []

    for fold_idx, (train_idx, test_idx) in enumerate(outer_cv.split(X_arr, y_arr)):
        X_tr, X_te = X_arr[train_idx], X_arr[test_idx]
        y_tr, y_te = y_arr[train_idx], y_arr[test_idx]

        gs = GridSearchCV(
            model, param_grid, scoring="f1", cv=inner_cv,
            n_jobs=-1, refit=True
        )
        gs.fit(X_tr, y_tr)

        from sklearn.metrics import f1_score
        y_pred = gs.best_estimator_.predict(X_te)
        outer_f1 = f1_score(y_te, y_pred, zero_division=0)

        outer_scores.append(outer_f1)
        inner_best_scores.append(gs.best_score_)
        print(f"  Fold {fold_idx + 1}: inner={gs.best_score_:.4f}  outer={outer_f1:.4f}")

    return np.array(inner_best_scores), np.array(outer_scores)


def run_nested_cv(X_train, y_train):
    rf_param_grid = {
        "n_estimators": [50, 100, 200],
        "max_depth": [3, 5, 10, 20, None],
        "min_samples_split": [2, 5, 10],
    }
    dt_param_grid = {
        "max_depth": [3, 5, 10, 20, None],
        "min_samples_split": [2, 5, 10],
    }

    rf = RandomForestClassifier(class_weight="balanced", random_state=42)
    dt = DecisionTreeClassifier(class_weight="balanced", random_state=42)

    print("\n--- Nested CV: Random Forest ---")
    rf_inner, rf_outer = nested_cv(X_train, y_train, rf, rf_param_grid)

    print("\n--- Nested CV: Decision Tree ---")
    dt_inner, dt_outer = nested_cv(X_train, y_train, dt, dt_param_grid)

    comparison = pd.DataFrame({
        "Metric": ["Inner best_score_ (mean)", "Outer nested CV score (mean)", "Gap (inner - outer)"],
        "Random Forest": [
            f"{rf_inner.mean():.4f}",
            f"{rf_outer.mean():.4f}",
            f"{(rf_inner - rf_outer).mean():.4f}",
        ],
        "Decision Tree": [
            f"{dt_inner.mean():.4f}",
            f"{dt_outer.mean():.4f}",
            f"{(dt_inner - dt_outer).mean():.4f}",
        ],
    })

    print("\n=== Nested CV Comparison Table ===")
    print(comparison.to_string(index=False))

    comparison.to_csv("results/nested_cv_comparison.csv", index=False)
    print("Saved to results/nested_cv_comparison.csv")

    return comparison


def main():
    os.makedirs("results", exist_ok=True)

    X_train, X_test, y_train, y_test = load_data()
    print(f"Data loaded: {len(X_train)} train, {len(X_test)} test")

    print("\n[Part 1] Running GridSearchCV (45 combos × 5 folds = 225 fits)...")
    grid_search = run_grid_search(X_train, y_train)
    print(f"Best params:  {grid_search.best_params_}")
    print(f"Best F1:      {grid_search.best_score_:.4f}")
    plot_heatmap(grid_search)

    print("\n[Part 2] Running Nested CV (~1,500 fits, may take a few minutes)...")
    run_nested_cv(X_train, y_train)

    print("\nDone. All outputs saved to results/")


if __name__ == "__main__":
    main()