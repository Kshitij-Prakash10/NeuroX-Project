"""Choose the "unsure" threshold from out-of-fold training predictions.

Rule: the lowest threshold at which answered items are at least 97% correct.
Validation is only used to check the choice.
"""
import json

import numpy as np
import pandas as pd

from src.data import CLASSES
from src.predict import THRESHOLD_FILE
from src.train import N_FOLDS, RUNS

TARGET = 0.97


def coverage(df, t):
    conf = df[CLASSES].max(axis=1)
    use = conf >= t
    return float(use.mean()), float((df["label"] == df["pred"])[use].mean())


def main():
    oof = pd.concat([pd.read_csv(RUNS / f"efficientnetv2b0_aug_fold{i}.csv") for i in range(N_FOLDS)])
    t = next(t for t in np.arange(0.3, 1, 0.01).round(2) if coverage(oof, t)[1] >= TARGET)
    out = {"threshold": float(t), "target_accuracy": TARGET}
    for name, df in {"training_folds": oof, "validation": pd.read_csv(RUNS / "efficientnetv2b0_aug_val_seed42.csv")}.items():
        c, acc = coverage(df, t)
        out[name] = {"answered": round(c, 3), "accuracy_when_answered": round(acc, 3)}
    THRESHOLD_FILE.write_text(json.dumps(out, indent=1))
    print(out)


if __name__ == "__main__":
    main()
