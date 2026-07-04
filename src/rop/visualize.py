"""Plotting helpers for exploratory data analysis and results reporting.

Every function saves its figure to disk (so it can run headlessly in CI or
from a plain terminal) and also returns the ``Figure`` object in case you
want to keep working with it interactively.
"""

from __future__ import annotations

import os

import matplotlib

matplotlib.use("Agg")  # safe for headless / script use
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def _savefig(fig, output_path: str | None):
    if output_path:
        os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
        fig.savefig(output_path, bbox_inches="tight", dpi=150)


def plot_feature_histograms(df: pd.DataFrame, output_path: str | None = None):
    """Grid of histograms, one per numeric column."""
    fig = df.hist(bins=15, figsize=(16, 12))[0][0].figure
    fig.suptitle("Feature Distributions", y=1.02)
    _savefig(fig, output_path)
    return fig


def plot_correlation_bar(df: pd.DataFrame, target_column: str, output_path: str | None = None):
    """Horizontal bar chart of each feature's correlation with the target."""
    corr = df.corr(numeric_only=True)[target_column].drop(target_column).sort_values()
    colors = ["tab:red" if v < 0 else "tab:blue" for v in corr]

    fig, ax = plt.subplots(figsize=(6, 5))
    corr.plot(kind="barh", color=colors, ax=ax)
    ax.axvline(0, color="k", linewidth=0.8, linestyle="--")
    ax.set_xlabel("Correlation coefficient with " + target_column)
    ax.set_title("Feature Correlation with ROP")
    _savefig(fig, output_path)
    return fig


def plot_cross_plots(X: pd.DataFrame, y: pd.Series, output_path: str | None = None):
    """Scatter (cross) plots of every feature against the target."""
    n_cols = 3
    n_rows = int(np.ceil(len(X.columns) / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 4 * n_rows))
    axes = axes.flatten()

    for ax, col in zip(axes, X.columns):
        ax.scatter(X[col], y, s=6, alpha=0.3, color="tab:red")
        ax.set_xlabel(col, fontsize=8)
        ax.set_ylabel(y.name, fontsize=8)
        corr = np.corrcoef(X[col], y)[0, 1]
        ax.set_title(f"{col}\n(r = {corr:.2f})", fontsize=9)

    for ax in axes[len(X.columns):]:
        ax.axis("off")

    fig.tight_layout()
    _savefig(fig, output_path)
    return fig


def plot_feature_importance(
    feature_names, importances, output_path: str | None = None, title: str = "Feature Importance"
):
    """Bar chart of feature importances, sorted from most to least important."""
    order = np.argsort(importances)[::-1]
    sorted_names = np.array(feature_names)[order]
    sorted_scores = np.array(importances)[order] * 100

    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.bar(range(len(sorted_scores)), sorted_scores, color="tab:blue")
    ax.set_xticks(range(len(sorted_names)))
    ax.set_xticklabels(sorted_names, rotation=90)
    ax.set_ylabel("Importance (%)")
    ax.set_title(title)
    ax.grid(axis="x", linestyle="--", alpha=0.5)
    fig.tight_layout()
    _savefig(fig, output_path)
    return fig


def plot_model_comparison(
    results: pd.DataFrame,
    score_column: str,
    output_path: str | None = None,
    title: str = "Model Comparison",
    ylabel: str = "Score",
):
    """Bar chart comparing a metric across models. ``results`` should have
    a ``model`` column and the metric named by ``score_column``."""
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.bar(results["model"], results[score_column], color="tab:green")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
    fig.tight_layout()
    _savefig(fig, output_path)
    return fig
