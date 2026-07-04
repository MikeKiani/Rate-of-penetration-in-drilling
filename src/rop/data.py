"""Data loading, cleaning, and train/test splitting for the ROP dataset."""

from __future__ import annotations

import pandas as pd
from sklearn.model_selection import train_test_split

TARGET_COLUMN = "ROP (ft/hr)"


def load_data(path: str) -> pd.DataFrame:
    """Load the drilling dataset from a CSV file.

    Parameters
    ----------
    path : str
        Path to the CSV file (e.g. ``data/dataframe.csv``).

    Returns
    -------
    pd.DataFrame
        The raw drilling dataset.
    """
    return pd.read_csv(path, na_values=["NA", "?", ""])


def remove_outliers(df: pd.DataFrame, column: str, n_std: float = 2.5) -> pd.DataFrame:
    """Drop rows whose ``column`` value lies more than ``n_std`` standard
    deviations away from the column mean.

    This mirrors the outlier-removal step used during exploratory analysis:
    values far outside a normal range are usually sensor glitches or
    non-drilling intervals (e.g. connections, trips) rather than genuine
    penetration-rate measurements.

    Parameters
    ----------
    df : pd.DataFrame
        Input dataframe.
    column : str
        Column to test for outliers.
    n_std : float, default 2.5
        Number of standard deviations that defines the acceptable range.

    Returns
    -------
    pd.DataFrame
        A new dataframe with outlier rows removed and the index reset.
    """
    mean = df[column].mean()
    std = df[column].std()
    lower, upper = mean - n_std * std, mean + n_std * std
    cleaned = df[(df[column] >= lower) & (df[column] <= upper)].copy()
    cleaned.reset_index(drop=True, inplace=True)
    return cleaned


def shuffle_data(df: pd.DataFrame, random_state: int = 42) -> pd.DataFrame:
    """Shuffle the rows of the dataframe reproducibly."""
    shuffled = df.sample(frac=1, random_state=random_state)
    shuffled.reset_index(drop=True, inplace=True)
    return shuffled


def split_features_target(
    df: pd.DataFrame, target_column: str = TARGET_COLUMN
) -> tuple[pd.DataFrame, pd.Series]:
    """Split a dataframe into feature matrix ``X`` and target vector ``y``."""
    X = df.drop(columns=[target_column])
    y = df[target_column]
    return X, y


def train_test_split_data(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = 0.2,
    random_state: int = 42,
):
    """Thin wrapper around :func:`sklearn.model_selection.train_test_split`
    with the project's default split parameters, kept here so every script
    uses an identical, reproducible split."""
    return train_test_split(X, y, test_size=test_size, random_state=random_state)


def load_and_prepare(
    path: str,
    target_column: str = TARGET_COLUMN,
    outlier_std: float = 2.5,
    test_size: float = 0.2,
    random_state: int = 42,
):
    """Run the full loading -> cleaning -> shuffling -> splitting pipeline.

    Returns
    -------
    X_train, X_test, y_train, y_test : pd.DataFrame / pd.Series
    """
    df = load_data(path)
    df = remove_outliers(df, target_column, n_std=outlier_std)
    df = shuffle_data(df, random_state=random_state)
    X, y = split_features_target(df, target_column)
    return train_test_split_data(X, y, test_size=test_size, random_state=random_state)
