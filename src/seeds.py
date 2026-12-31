"""Repeat the chosen pair with three training seeds on the same folds.

    python -m src.seeds       # writes reports/v3/ensemble/seeds.csv
"""
import pandas as pd

from src.cross_validate import load_oof
from src.data import ROOT
from src.metrics import interval, paired_interval, summary

OUT = ROOT / "reports" / "v3" / "ensemble" / "seeds.csv"


def main():
    rows = []
    for seed in (42, 123, 2026):
        y, groups, v1 = load_oof(f"v1_b0_seed{seed}")
        conv = load_oof(f"v3_convnext_seed{seed}")[2]
        for name, p in {"V1 recipe": v1, "ConvNeXt": conv, "ConvNeXt + V1 (equal)": (v1 + conv) / 2}.items():
            s = summary(y, p)
            rows.append({"seed": seed, "model": name, **s, "interval": interval(y, p, groups),
                         "gain_over_v1": paired_interval(y, p, v1, groups)})
    d = pd.DataFrame(rows)
    d.to_csv(OUT, index=False)
    print(d[["seed", "model", "macro_f1", "accuracy", "errors", "trash_f1", "trash_recall", "interval", "gain_over_v1"]].to_string())
    print(d.groupby("model")[["macro_f1", "accuracy", "trash_f1", "trash_recall"]].agg(["mean", "std"]).round(4).to_string())


if __name__ == "__main__":
    main()
