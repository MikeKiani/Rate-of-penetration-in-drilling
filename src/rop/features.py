"""Feature scaling and binary-target construction.

Note on the classification task
--------------------------------
The original exploratory notebook trained classifiers (SGD, Logistic
Regression, Random Forest, AdaBoost, a Keras MLP, ...) directly on the raw,
continuous ``ROP (ft/hr)`` value. Because the exported dataset has 823
distinct ROP values across 887 rows, scikit-learn treats every unique value
as its own class. Cross-validated accuracy on a target like that is
essentially meaningless (it works out to ~0, and the built-in
``DummyClassifier`` even returns ``NaN`` because some "classes" contain a
single sample). The notebook's title, "Binary Classification", and its use
of ``binary_crossentropy`` for the neural network make it clear a binary
label was intended.

To make the classification pipeline actually do what it says, this module
derives a genuine binary target: whether the ROP for a given interval is
above or below the median. This is a standard, defensible way to turn a
continuous drilling-rate target into a "fast vs. slow penetration" label
for classification, and it is what most published ROP-classification
studies use when the raw data has no engineer-labelled class column.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler


def scale_features(X_train: pd.DataFrame, X_test: pd.DataFrame):
    """Fit a :class:`StandardScaler` on the training features and apply it
    to both the training and test sets.

    Returns
    -------
    X_train_scaled, X_test_scaled, scaler
    """
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    return X_train_scaled, X_test_scaled, scaler


def make_binary_target(
    y_train: pd.Series, y_test: pd.Series, threshold: float | None = None
):
    """Convert a continuous ROP target into a binary "high vs. low ROP"
    label, using a threshold learned from the training set only (so no
    information leaks from the test set).

    Parameters
    ----------
    y_train, y_test : pd.Series
        Continuous ROP values.
    threshold : float, optional
        Value that separates the two classes. Defaults to the median of
        ``y_train``.

    Returns
    -------
    y_train_bin, y_test_bin : np.ndarray of int
        1 if ROP > threshold ("fast" penetration), else 0 ("slow").
    threshold : float
        The threshold that was used.
    """
    if threshold is None:
        threshold = float(np.median(y_train))
    y_train_bin = (y_train > threshold).astype(int).to_numpy()
    y_test_bin = (y_test > threshold).astype(int).to_numpy()
    return y_train_bin, y_test_bin, threshold
