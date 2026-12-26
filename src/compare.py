"""Compare setups on identical CV folds inside the training split.

Run after src.train has finished every fold: `python -m src.compare`
"""
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from src.baseline import fit_logreg, macro_f1
from src.data import ROOT, SEED, list_images, load_splits
from src.features import mobilenet_features
from src.train import N_FOLDS, RUNS

SETUPS = {
    "EfficientNetV2-B0 fine-tuned, augmentation + backgrounds": "efficientnetv2b0_aug_bg",
    "EfficientNetV2-B0 fine-tuned, augmentation": "efficientnetv2b0_aug",
    "EfficientNetV2-B0 fine-tuned, no augmentation": "efficientnetv2b0_plain",
    "MobileNetV2 fine-tuned, augmentation": "mobilenetv2_aug",
}


def main():
    s = load_splits()
    images = list_images()["path"]
    feats = mobilenet_features(images)[images.isin(s["path"]).to_numpy()]
    is_train = (s["split"] == "train").to_numpy()
    train, X = s[is_train].reset_index(drop=True), feats[is_train]
    y, groups = train["label"].to_numpy(), train["group"].to_numpy()

    rows = {"MobileNetV2 frozen + logistic regression": []}
    cv = StratifiedGroupKFold(N_FOLDS, shuffle=True, random_state=SEED)
    for i, (tr, te) in enumerate(cv.split(train, y, groups)):
        pred = fit_logreg(X[tr], y[tr], groups[tr]).predict(X[te])
        rows["MobileNetV2 frozen + logistic regression"].append(macro_f1(y[te], pred))
        for name, stem in SETUPS.items():
            run = pd.read_csv(RUNS / f"{stem}_fold{i}.csv")
            assert run["path"].tolist() == train["path"].iloc[te].tolist()
            rows.setdefault(name, []).append(macro_f1(run["label"], run["pred"]))
    table = pd.DataFrame(rows, index=[f"fold{i}" for i in range(N_FOLDS)]).T
    table["mean"] = table.mean(axis=1)
    table = table.sort_values("mean", ascending=False).round(3)
    table.to_csv(ROOT / "reports" / "cv_comparison.csv", index_label="setup")
    print(table.to_string())


if __name__ == "__main__":
    main()
