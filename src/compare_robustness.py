"""Paired bootstrap of one robustness run against another.

    python -m src.compare_robustness backgrounds augmented
"""
import sys

import numpy as np
import pandas as pd

from src.baseline import macro_f1
from src.data import SEED
from src.robustness import OUT

GROUPS = {"clean": ["clean"], "lighting": ["dark", "overexposed", "warm light", "half shadow"],
          "image quality": ["blur", "noise", "jpeg"], "rotation": ["rotation"], "background": ["background"]}


def compare(new, old, n_boot=500):
    p = pd.concat([pd.read_csv(OUT / f"{m}_predictions.csv") for m in (new, old)])
    control = p[p["level"] == "plain (control)"].assign(family="cut-out control")
    p = pd.concat([p[~p["level"].isin(["plain (control)", "cut-out subset"])], control])
    rows = {}
    for name, families in {**GROUPS, "cut-out control": ["cut-out control"]}.items():
        q = p[p["family"].isin(families)].assign(cond=lambda x: x["family"] + x["level"])
        label = q.drop_duplicates("path").set_index("path")["label"]
        lab = label.to_numpy()
        wide = {m: g.pivot(index="path", columns="cond", values="pred").loc[label.index].to_numpy()
                for m, g in q.groupby("model")}

        def f(m, i):
            return np.mean([macro_f1(lab[i], wide[m][i, c]) for c in range(wide[m].shape[1])])

        rng, every = np.random.default_rng(SEED), np.arange(len(lab))
        diff = [f(new, i) - f(old, i) for i in rng.integers(0, len(lab), (n_boot, len(lab)))]
        rows[name] = {new: f(new, every), old: f(old, every), "difference": f(new, every) - f(old, every),
                      "ci_low": np.percentile(diff, 2.5), "ci_high": np.percentile(diff, 97.5)}
    return pd.DataFrame(rows).T.round(3)


if __name__ == "__main__":
    new, old = sys.argv[1:3]
    table = compare(new, old)
    table.to_csv(OUT / f"{new}_vs_{old}.csv", index_label="group")
    print(table.to_string())
