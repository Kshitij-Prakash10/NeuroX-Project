"""Metrics and the fixed cross-validation folds shared by every V3 experiment."""
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score,
                             precision_recall_fscore_support)
from sklearn.model_selection import StratifiedGroupKFold

from src.data import CLASSES, ROOT, SEED, load_splits

N_FOLDS = 5


def training_images():
    """The training split, with the stricter groups from src.lookalikes."""
    s = load_splits().drop(columns="group")
    strict = pd.read_csv(ROOT / "data" / "strict_groups.csv")[["path", "strict_group"]]
    s = s.merge(strict, on="path", validate="one_to_one").rename(columns={"strict_group": "group"})
    return s[s["split"] == "train"].reset_index(drop=True)


def folds(train=None, seed=SEED):
    """Five group-aware, stratified folds inside the training split only."""
    train = training_images() if train is None else train
    cv = StratifiedGroupKFold(N_FOLDS, shuffle=True, random_state=seed)
    return list(cv.split(train, train["label"], train["group"]))


def class_ids(labels):
    return pd.Series(labels).map({c: i for i, c in enumerate(CLASSES)}).to_numpy()


def macro_f1(y, pred):
    """Macro F1 over all six classes, accumulated over the whole set."""
    return f1_score(y, pred, labels=range(len(CLASSES)), average="macro", zero_division=0)


def summary(y, probs):
    y, pred = np.asarray(y), np.asarray(probs).argmax(1)
    p, r, f, _ = precision_recall_fscore_support(y, pred, labels=range(len(CLASSES)), zero_division=0, average=None)
    out = {"macro_f1": macro_f1(y, pred), "accuracy": accuracy_score(y, pred),
           "balanced_accuracy": balanced_accuracy_score(y, pred),
           "weighted_f1": f1_score(y, pred, average="weighted", zero_division=0), "errors": int((y != pred).sum())}
    for i, c in enumerate(CLASSES):
        out |= {f"{c}_precision": p[i], f"{c}_recall": r[i], f"{c}_f1": f[i]}
    return {k: v if k == "errors" else round(float(v), 4) for k, v in out.items()}


def group_draws(groups, n=1000, seed=SEED):
    """Bootstrap index sets that resample near-duplicate groups, not images."""
    rng = np.random.default_rng(seed)
    members = [np.flatnonzero(groups == g) for g in np.unique(groups)]
    for _ in range(n):
        yield np.concatenate([members[i] for i in rng.integers(0, len(members), len(members))])


def interval(y, probs, groups, n=1000):
    pred = probs.argmax(1)
    return np.percentile([macro_f1(y[i], pred[i]) for i in group_draws(groups, n)], [2.5, 97.5]).round(4).tolist()


def paired_interval(y, new, old, groups, n=1000):
    """95% interval for the macro F1 gain of `new` over `old`."""
    a, b = new.argmax(1), old.argmax(1)
    d = [macro_f1(y[i], a[i]) - macro_f1(y[i], b[i]) for i in group_draws(groups, n)]
    return np.percentile(d, [2.5, 97.5]).round(4).tolist()
