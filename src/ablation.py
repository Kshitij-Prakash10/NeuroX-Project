"""One table that shows what each step added, all on the same five folds.

    python -m src.cross_validate v1_noaug v1_backgrounds
    python -m src.ablation        # writes reports/v3/ablations/ablation.csv

Macro F1, accuracy and trash scores are pooled out-of-fold results on the 1,764
training photos. The background column is macro F1 on altered validation photos
and is filled in only for models that were scored that way.
"""
import json

import numpy as np
import pandas as pd

from src.baseline import fit_logreg
from src.cross_validate import OUT as CV
from src.data import CLASSES, ROOT, list_images
from src.features import colour_histograms, mobilenet_features
from src.metrics import class_ids, folds, interval, summary, training_images

OUT = ROOT / "reports" / "v3" / "ablations"
B0, B2, CONV = 5.93, 8.78, 87.6  # million parameters, whole network


def simple_models(train, y):
    """Out-of-fold probabilities of the three models without fine-tuning."""
    f = OUT / "simple_models_oof.npz"
    if f.exists():
        return dict(np.load(f))
    images = list_images()["path"]
    deep = pd.DataFrame(mobilenet_features(images), index=images).loc[train["path"]].to_numpy()
    colour, groups = colour_histograms(train["path"]), train["group"].to_numpy()
    out = {k: np.zeros((len(y), len(CLASSES))) for k in ("majority", "colour", "mobilenet")}
    for tr, te in folds(train):
        out["majority"][te, np.bincount(y[tr]).argmax()] = 1
        for k, X in (("colour", colour), ("mobilenet", deep)):
            out[k][te] = fit_logreg(X[tr], y[tr], groups[tr]).predict_proba(X[te])
    np.savez_compressed(f, **out)
    return out


def main():
    train = training_images()
    y, groups = class_ids(train["label"]), train["group"].to_numpy()
    simple = simple_models(train, y)

    def oof(name):
        return pd.read_csv(CV / name / "oof.csv").set_index("path").loc[train["path"], CLASSES].to_numpy()

    def minutes(*names):
        return round(sum(json.loads((CV / n / "summary.json").read_text())["train_seconds"] for n in names) / 60 / 5, 1)

    r = pd.read_csv(ROOT / "reports" / "v3" / "robustness" / "conditions.csv")
    r = r[(r["family"] == "background") & ~r["level"].str.contains("control")].groupby("version")["macro_f1"].mean()
    old = pd.read_csv(ROOT / "reports" / "robustness" / "backgrounds.csv")  # scored with the earlier V1 experiment
    old = old[(old["family"] == "background") & ~old["level"].str.contains("control")]["macro_f1"].mean()
    tta = pd.read_csv(ROOT / "reports" / "v3" / "calibration" / "tta.csv").query("model == 'main'").set_index("views")
    main4 = np.load(ROOT / "reports" / "v3" / "calibration" / "oof_main.npy")
    v1, conv, v2 = oof("v1_b0_seed42"), oof("v3_convnext_seed42"), (oof("v2_b0_seed42") + oof("v2_b2_seed42")) / 2
    c, v = "v3_convnext_seed42", "v1_b0_seed42"
    ce, sm = "cross-entropy", "cross-entropy, smoothing 0.1"
    rows = [
        ("Majority class", "none", "none", "none", 0, simple["majority"], None, 0),
        ("Colour histogram + logistic regression", "48 colour features", "none", ce, 0, simple["colour"], None, None),
        ("Frozen MobileNetV2 + logistic regression", "MobileNetV2", "none", ce, 2.26, simple["mobilenet"], None, None),
        ("Fine-tuned B0, no augmentation", "EfficientNetV2-B0", "none", sm, B0, oof("v1_noaug_seed42"), None, minutes("v1_noaug_seed42")),
        ("Version 1: + standard augmentation", "EfficientNetV2-B0", "flip, rotate, zoom, light", sm, B0, v1, r["V1"], minutes(v)),
        ("+ swapped backgrounds", "EfficientNetV2-B0", "standard + backgrounds", sm, B0, oof("v1_backgrounds_seed42"), old, minutes("v1_backgrounds_seed42")),
        ("Version 2: expanded set, B0 + B2", "EfficientNetV2-B0 + B2", "6,000 stored images", sm, B0 + B2, v2, r["V2"],
         minutes("v2_b0_seed42", "v2_b2_seed42")),
        ("V3 recipe, B0", "EfficientNetV2-B0", "V3 views", "cross-entropy, smoothing 0.05", B0, oof("v3_b0_seed42"), None, minutes("v3_b0_seed42")),
        ("V3 recipe, B2", "EfficientNetV2-B2", "V3 views", "cross-entropy, smoothing 0.05", B2, oof("v3_b2_seed42"), None, minutes("v3_b2_seed42")),
        ("ConvNeXt, first settings", "ConvNeXt-Base", "V3 views", "cross-entropy, smoothing 0.05", CONV, oof("v3_convnext_lr1_seed42"), None,
         minutes("v3_convnext_lr1_seed42")),
        ("ConvNeXt, higher learning rate", "ConvNeXt-Base", "V3 views", "cross-entropy, smoothing 0.05", CONV, conv, None, minutes(c)),
        ("ConvNeXt + version 1 (50/50)", "ConvNeXt-Base + B0", "both", "both", CONV + B0, (conv + v1) / 2, None, minutes(c, v)),
        ("Version 3: + four views and calibration", "ConvNeXt-Base + B0", "both", "both", CONV + B0, main4, r["V3"], minutes(c, v)),
    ]
    out = []
    for i, (name, net, aug, loss, params, p, bg, mins) in enumerate(rows, 1):
        s = summary(y, p)
        lo, hi = interval(y, p, groups)
        out.append({"step": i, "experiment": name, "architecture": net, "augmentation": aug, "loss": loss, "resolution": 224 if params else None,
                    "cv_macro_f1": s["macro_f1"], "ci_low": lo, "ci_high": hi, "cv_accuracy": s["accuracy"], "trash_f1": s["trash_f1"],
                    "trash_recall": s["trash_recall"], "new_backgrounds_macro_f1": None if bg is None else round(bg, 4),
                    "parameters_million": round(params, 2), "train_minutes_per_fold": mins})
    d = pd.DataFrame(out)
    assert abs(d["cv_macro_f1"].iloc[-1] - tta.loc[4, "macro_f1"]) < 1e-3
    d.to_csv(OUT / "ablation.csv", index=False)
    print(d.drop(columns=["architecture", "augmentation", "loss"]).to_string())


if __name__ == "__main__":
    main()
