"""Regressors for predicting the continuous ROP value.

Gradient boosting uses ``xgboost`` if it is installed, and transparently
falls back to scikit-learn's ``GradientBoostingRegressor`` otherwise, so the
project has no hard dependency on an extra native library.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import GridSearchCV, cross_val_score
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor

warnings.filterwarnings("ignore")

RANDOM_STATE = 42

try:
    from xgboost import XGBRegressor

    _HAS_XGBOOST = True
except ImportError:  # pragma: no cover - environment dependent
    _HAS_XGBOOST = False


def build_models() -> dict[str, object]:
    """Instantiate every regressor used in the comparison."""
    if _HAS_XGBOOST:
        gradient_boosting = XGBRegressor(
            n_estimators=300, learning_rate=0.05, max_depth=4, random_state=RANDOM_STATE
        )
    else:
        gradient_boosting = GradientBoostingRegressor(
            n_estimators=300, learning_rate=0.05, max_depth=4, random_state=RANDOM_STATE
        )

    models = {
        "Linear Regression": LinearRegression(),
        "SVM (Polynomial)": SVR(kernel="poly", degree=2, C=10, coef0=1),
        "Decision Tree": DecisionTreeRegressor(
            max_depth=8, min_samples_split=10, min_samples_leaf=3, random_state=RANDOM_STATE
        ),
        "Random Forest": RandomForestRegressor(
            n_estimators=500,
            max_depth=12,
            min_samples_split=3,
            bootstrap=True,
            n_jobs=-1,
            random_state=RANDOM_STATE,
        ),
        "Gradient Boosting": gradient_boosting,
    }
    return models


def tune_random_forest(X_train, y_train, cv: int = 5, n_iter: int = 40) -> dict:
    """Small hyperparameter search for the Random Forest regressor."""
    from scipy.stats import randint
    from sklearn.model_selection import RandomizedSearchCV

    params = {
        "n_estimators": randint(100, 800),
        "max_depth": randint(4, 30),
        "min_samples_split": randint(2, 10),
        "bootstrap": [True, False],
    }
    search = RandomizedSearchCV(
        RandomForestRegressor(random_state=RANDOM_STATE, n_jobs=-1),
        params,
        n_iter=n_iter,
        cv=cv,
        scoring="neg_mean_squared_error",
        n_jobs=-1,
        random_state=RANDOM_STATE,
    )
    search.fit(X_train, y_train)
    return search.best_params_


def train_and_evaluate(
    models: dict[str, object],
    X_train,
    y_train,
    X_test=None,
    y_test=None,
    cv: int = 5,
) -> pd.DataFrame:
    """Fit every regressor, run k-fold cross-validated RMSE on the training
    set, and (optionally) score it on a held-out test set.

    Returns
    -------
    pd.DataFrame
        One row per model with columns: cv_mean_rmse, cv_std_rmse,
        test_rmse.
    """
    rows = []
    for name, model in models.items():
        model.fit(X_train, y_train)
        cv_scores = cross_val_score(
            model, X_train, y_train, cv=cv, scoring="neg_mean_squared_error"
        )
        rmse_scores = np.sqrt(-cv_scores)
        row = {
            "model": name,
            "cv_mean_rmse": np.round(np.mean(rmse_scores), 4),
            "cv_std_rmse": np.round(np.std(rmse_scores), 4),
        }
        if X_test is not None and y_test is not None:
            preds = model.predict(X_test)
            row["test_rmse"] = np.round(np.sqrt(mean_squared_error(y_test, preds)), 4)
        rows.append(row)
    return pd.DataFrame(rows).sort_values("cv_mean_rmse").reset_index(drop=True)
