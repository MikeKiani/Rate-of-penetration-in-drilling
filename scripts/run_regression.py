#!/usr/bin/env python3
"""Train and evaluate every regressor on the continuous ROP prediction task.

Usage
-----
    python scripts/run_regression.py --data data/dataframe.csv --output results
"""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from rop.data import TARGET_COLUMN, load_and_prepare  # noqa: E402
from rop.features import scale_features  # noqa: E402
from rop.regression_models import build_models, train_and_evaluate, tune_random_forest  # noqa: E402
from rop.visualize import plot_feature_importance, plot_model_comparison  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data/dataframe.csv", help="Path to the CSV dataset")
    parser.add_argument("--output", default="results", help="Directory to save results to")
    parser.add_argument("--cv", type=int, default=5, help="Number of cross-validation folds")
    parser.add_argument(
        "--tune", action="store_true", help="Re-run a hyperparameter search for the Random Forest"
    )
    args = parser.parse_args()

    X_train, X_test, y_train, y_test = load_and_prepare(args.data, TARGET_COLUMN)
    X_train_scaled, X_test_scaled, _ = scale_features(X_train, X_test)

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
    results_path = os.path.join(args.output, "regression_results.csv")
    results.to_csv(results_path, index=False)

    print("\nRegression results (sorted by cross-validated RMSE, lower is better):\n")
    print(results.to_string(index=False))
    print(f"\nSaved results table to {results_path}")

    figures_dir = os.path.join(args.output, "figures")
    plot_model_comparison(
        results,
        "cv_mean_rmse",
        os.path.join(figures_dir, "regression_comparison.png"),
        title="Regressor Comparison (5-fold CV RMSE)",
        ylabel="Mean CV RMSE (ft/hr)",
    )

    rf_model = models["Random Forest"]
    plot_feature_importance(
        X_train.columns,
        rf_model.feature_importances_,
        os.path.join(figures_dir, "regression_feature_importance.png"),
        title="Random Forest Feature Importance (Regression)",
    )
    print(f"Saved figures to {figures_dir}")


if __name__ == "__main__":
    main()
