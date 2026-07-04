import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from rop.data import remove_outliers, shuffle_data, split_features_target, train_test_split_data
from rop.features import make_binary_target, scale_features


def _sample_df():
    rng = np.random.default_rng(0)
    return pd.DataFrame(
        {
            "feature_a": rng.normal(size=200),
            "feature_b": rng.normal(size=200),
            "ROP (ft/hr)": np.concatenate([rng.normal(70, 20, size=195), [1000, -900, 950, -950, 1200]]),
        }
    )


def test_remove_outliers_drops_extreme_values():
    df = _sample_df()
    cleaned = remove_outliers(df, "ROP (ft/hr)", n_std=2.5)
    assert len(cleaned) < len(df)
    assert cleaned["ROP (ft/hr)"].abs().max() < 900


def test_shuffle_data_preserves_row_count_and_content():
    df = _sample_df()
    shuffled = shuffle_data(df, random_state=1)
    assert len(shuffled) == len(df)
    assert set(shuffled["feature_a"]) == set(df["feature_a"])


def test_split_features_target_shapes():
    df = _sample_df()
    X, y = split_features_target(df, "ROP (ft/hr)")
    assert "ROP (ft/hr)" not in X.columns
    assert len(X) == len(y) == len(df)


def test_train_test_split_data_ratio():
    df = _sample_df()
    X, y = split_features_target(df, "ROP (ft/hr)")
    X_train, X_test, y_train, y_test = train_test_split_data(X, y, test_size=0.2, random_state=42)
    assert len(X_test) == int(round(0.2 * len(df)))
    assert len(X_train) + len(X_test) == len(df)


def test_scale_features_zero_mean_unit_variance():
    df = _sample_df()
    X, _ = split_features_target(df, "ROP (ft/hr)")
    X_train, X_test = X.iloc[:150], X.iloc[150:]
    X_train_scaled, X_test_scaled, scaler = scale_features(X_train, X_test)
    assert np.allclose(X_train_scaled.mean(axis=0), 0, atol=1e-8)
    assert np.allclose(X_train_scaled.std(axis=0), 1, atol=1e-8)
    assert X_test_scaled.shape == X_test.shape


def test_make_binary_target_uses_median_and_no_leakage():
    df = _sample_df()
    _, y = split_features_target(df, "ROP (ft/hr)")
    y_train, y_test = y.iloc[:150], y.iloc[150:]
    y_train_bin, y_test_bin, threshold = make_binary_target(y_train, y_test)
    assert threshold == np.median(y_train)
    assert set(np.unique(y_train_bin)).issubset({0, 1})
    assert set(np.unique(y_test_bin)).issubset({0, 1})
