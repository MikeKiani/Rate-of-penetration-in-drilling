#!/usr/bin/env python3
"""Train and evaluate every classifier on the binary "high vs. low ROP" task.

Usage
-----
    python scripts/run_classification.py --data data/dataframe.csv --output results
"""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from rop.classification_models import build_models, train_and_evaluate, tune_random_forest  # noqa: E402
from rop.data import TARGET_COLUMN, load_and_prepare  # noqa: E402
from rop.features import make_binary_target, scale_features  # noqa: E402
from rop.visualize import plot_feature_importance, plot_model_comparison  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data/dataframe.csv", help="Path to the CSV dataset")
    parser.add_argument("--output", default="results", help="Directory to save results to")
    parser.add_argument("--cv", type=int, default=5, help="Number of cross-validation folds")
    parser.add_argument(
        "--tune", action="store_true", help="Re-run a grid search for the Random Forest"
    )
    args = parser.parse_args()

    X_train, X_test, y_train_reg, y_test_reg = load_and_prepare(args.data, TARGET_COLUMN)

    X_train_scaled, X_test_scaled, _ = scale_features(X_train, X_test)
    y_train, y_test, threshold = make_binary_target(y_train_reg, y_test_reg)
    print(f"Binary target threshold (median training ROP): {threshold:.2f} ft/hr")
    print(f"Train class balance: {y_train.mean():.2%} fast / {1 - y_train.mean():.2%} slow")

    models = build_models()

    if args.tune:
        print("Tuning Random Forest hyperparameters (this may take a minute)...")
        best_params = tune_random_forest(X_train_scaled, y_train, cv=args.cv)
        print("Best Random Forest params:", best_params)
        models["Random Forest"].set_params(**best_params)

    results = train_and_evaluate(
        models, X_train_scaled, y_train, X_test_scaled, y_test, cv=args.cv
    )

    os.makedirs(args.output, exist_ok=True)
    results_path = os.path.join(args.output, "classification_results.csv")
    results.to_csv(results_path, index=False)

    print("\nClassification results (sorted by cross-validated accuracy):\n")
    print(results.to_string(index=False))
    print(f"\nSaved results table to {results_path}")

    figures_dir = os.path.join(args.output, "figures")
    plot_model_comparison(
        results,
        "cv_mean_accuracy",
        os.path.join(figures_dir, "classification_comparison.png"),
        title="Classifier Comparison (5-fold CV Accuracy)",
        ylabel="Mean CV Accuracy",
    )

    rf_model = models["Random Forest"]
    plot_feature_importance(
        X_train.columns,
        rf_model.feature_importances_,
        os.path.join(figures_dir, "classification_feature_importance.png"),
        title="Random Forest Feature Importance (Classification)",
    )
    print(f"Saved figures to {figures_dir}")


if __name__ == "__main__":
    main()
