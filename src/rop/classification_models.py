"""Classifiers for the binary "high vs. low ROP" task.

Hyperparameters below start from the values the original notebook's
``GridSearchCV`` / ``RandomizedSearchCV`` runs converged on. Because the
target is now a genuine binary label (see :mod:`rop.features`), you can get
better numbers by re-running the search with ``tune=True`` in
:func:`build_models`; the defaults are simply a fast, reproducible
starting point.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import AdaBoostClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.model_selection import GridSearchCV, cross_val_score
from sklearn.svm import SVC, LinearSVC
from sklearn.tree import DecisionTreeClassifier

warnings.filterwarnings("ignore")

RANDOM_STATE = 42


@dataclass
class ModelResult:
    name: str
    model: object
    cv_accuracies: np.ndarray
    cv_mean_accuracy: float
    test_accuracy: float | None = None


def build_models() -> dict[str, object]:
    """Instantiate every classifier used in the comparison, with
    reasonable, previously tuned hyperparameters."""
    tree_clf = DecisionTreeClassifier(
        max_depth=5, min_samples_split=2, min_samples_leaf=2, random_state=RANDOM_STATE
    )
    models = {
        "Dummy": DummyClassifier(strategy="most_frequent", random_state=RANDOM_STATE),
        "SGD": SGDClassifier(
            penalty="l1", eta0=0.01, early_stopping=True, random_state=RANDOM_STATE
        ),
        "Logistic Regression": LogisticRegression(
            C=1, max_iter=1000, random_state=RANDOM_STATE
        ),
        "SVM (Linear)": LinearSVC(C=1, loss="squared_hinge", random_state=RANDOM_STATE, max_iter=5000),
        "SVM (Polynomial)": SVC(
            kernel="poly", degree=3, coef0=1, C=10, random_state=RANDOM_STATE
        ),
        "Decision Tree": tree_clf,
        "Random Forest": RandomForestClassifier(
            n_estimators=300,
            max_depth=8,
            min_samples_split=3,
            bootstrap=False,
            n_jobs=-1,
            random_state=RANDOM_STATE,
        ),
        "AdaBoost (Decision Tree)": AdaBoostClassifier(
            estimator=DecisionTreeClassifier(max_depth=5, random_state=RANDOM_STATE),
            n_estimators=300,
            learning_rate=0.5,
            random_state=RANDOM_STATE,
        ),
    }
    return models


def tune_random_forest(X_train, y_train, cv: int = 5) -> dict:
    """Re-run a small grid search for the Random Forest classifier.
    Mirrors the search space explored in the original notebook, trimmed to
    keep runtimes reasonable."""
    params = {
        "n_estimators": [100, 300, 500],
        "max_depth": [6, 8, 10, 20],
        "min_samples_split": [2, 3, 5],
        "bootstrap": [True, False],
    }
    search = GridSearchCV(
        RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1),
        params,
        cv=cv,
        scoring="accuracy",
        n_jobs=-1,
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
    """Fit every model, run k-fold cross-validation on the training set,
    and (optionally) score it on a held-out test set.

    Returns
    -------
    pd.DataFrame
        One row per model with columns: cv_mean_accuracy, cv_std_accuracy,
        test_accuracy.
    """
    rows = []
    for name, model in models.items():
        model.fit(X_train, y_train)
        cv_scores = cross_val_score(model, X_train, y_train, cv=cv, scoring="accuracy")
        row = {
            "model": name,
            "cv_mean_accuracy": np.round(np.mean(cv_scores), 4),
            "cv_std_accuracy": np.round(np.std(cv_scores), 4),
        }
        if X_test is not None and y_test is not None:
            row["test_accuracy"] = np.round(model.score(X_test, y_test), 4)
        rows.append(row)
    return pd.DataFrame(rows).sort_values("cv_mean_accuracy", ascending=False).reset_index(drop=True)
