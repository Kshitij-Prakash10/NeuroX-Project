"""Baseline classifiers and metrics.

Hyperparameters are chosen by grouped cross-validation inside the training
split; the validation split is only scored. The test split is not used here.
"""
import warnings

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.data import SEED

warnings.filterwarnings("ignore", message=".*'C' was deprecated.*")


def fit_logreg(X, y, groups, Cs=(0.001, 0.003, 0.01, 0.03, 0.1)):
    pipe = make_pipeline(
        StandardScaler(), LogisticRegression(max_iter=1000, class_weight="balanced")
    )
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    grid = {"logisticregression__C": list(Cs)}
    return GridSearchCV(pipe, grid, scoring="f1_macro", cv=cv).fit(X, y, groups=groups)


def macro_f1(y, pred):
    return f1_score(y, pred, average="macro", zero_division=0)


def score(y, pred, n_boot=1000):
    """Macro F1 with a 95% bootstrap interval, plus accuracy."""
    y, pred = np.asarray(y), np.asarray(pred)
    rng = np.random.default_rng(SEED)
    draws = rng.integers(0, len(y), (n_boot, len(y)))
    lo, hi = np.percentile([macro_f1(y[i], pred[i]) for i in draws], [2.5, 97.5])
    return {"macro_f1": macro_f1(y, pred), "ci_low": lo, "ci_high": hi,
            "accuracy": accuracy_score(y, pred)}
