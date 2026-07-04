#!/usr/bin/env python3
"""Generate exploratory-data-analysis figures for the drilling dataset.

Usage
-----
    python scripts/run_eda.py --data data/dataframe.csv --output results/figures
"""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from rop.data import TARGET_COLUMN, load_data, remove_outliers  # noqa: E402
from rop.visualize import (  # noqa: E402
    plot_correlation_bar,
    plot_cross_plots,
    plot_feature_histograms,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data/dataframe.csv", help="Path to the CSV dataset")
    parser.add_argument(
        "--output", default="results/figures", help="Directory to save figures to"
    )
    parser.add_argument(
        "--outlier-std",
        type=float,
        default=2.5,
        help="Number of standard deviations used to filter ROP outliers",
    )
    args = parser.parse_args()

    df = load_data(args.data)
    print(f"Loaded {len(df)} rows from {args.data}")

    df_clean = remove_outliers(df, TARGET_COLUMN, n_std=args.outlier_std)
    print(f"{len(df_clean)} rows remain after removing outliers on '{TARGET_COLUMN}'")

    os.makedirs(args.output, exist_ok=True)

    plot_feature_histograms(df_clean, os.path.join(args.output, "histograms.png"))
    plot_correlation_bar(
        df_clean, TARGET_COLUMN, os.path.join(args.output, "correlation_bar.png")
    )
    X = df_clean.drop(columns=[TARGET_COLUMN])
    y = df_clean[TARGET_COLUMN]
    plot_cross_plots(X, y, os.path.join(args.output, "cross_plots.png"))

    print(f"Figures saved to {args.output}")


if __name__ == "__main__":
    main()
