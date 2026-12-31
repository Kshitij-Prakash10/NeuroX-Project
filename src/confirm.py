"""Full-training check of the ConvNeXt settings that looked best in the head-only screen.

    python -m src.confirm

A setting replaces the default only if its pooled out-of-fold macro F1 is higher
with a 95% paired bootstrap interval above zero (rule fixed in src.ensemble
before any of these runs finished). `lr1` is the original default (learning rate
1e-4). `lr2` passed, so configs/v3.json now uses 2e-4 and the untagged
v3_convnext runs were trained with it.
"""
import json

import pandas as pd

from src.data import CLASSES, ROOT
from src.metrics import class_ids, macro_f1, paired_interval, training_images

CV = ROOT / "reports" / "v3" / "cross_validation"


def main():
    train = training_images()
    y, groups = class_ids(train["label"]), train["group"].to_numpy()

    def oof(folder):
        return pd.read_csv(folder / "oof.csv").set_index("path").loc[train["path"], CLASSES].to_numpy()

    default = oof(CV / "v3_convnext_lr1_seed42")
    rows = []
    for folder in sorted(CV.glob("v3_convnext_*_seed42")):
        if not (folder / "oof.csv").exists():
            continue
        p, s = oof(folder), json.loads((folder / "summary.json").read_text())["pooled"]
        low, high = paired_interval(y, p, default, groups)
        rows.append({"run": folder.name, "macro_f1": s["macro_f1"], "accuracy": s["accuracy"], "errors": s["errors"],
                     "trash_f1": s["trash_f1"], "trash_recall": s["trash_recall"],
                     "gain": round(macro_f1(y, p.argmax(1)) - macro_f1(y, default.argmax(1)), 4),
                     "gain_low": low, "gain_high": high, "adopted": bool(low > 0)})
    out = pd.DataFrame(rows)
    out.to_csv(ROOT / "reports" / "v3" / "ablations" / "convnext_settings.csv", index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
