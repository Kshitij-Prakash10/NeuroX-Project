"""Score models on altered validation photos. The test split is not used.

    python -m src.robustness --model models/waste_classifier.keras --name augmented

Background swaps use only images whose cut-out was judged clean by eye
(data/background_cutouts.csv), chosen without looking at predictions.
"""
import argparse

import keras
import numpy as np
import pandas as pd
from PIL import Image

from src.baseline import macro_f1
from src.corruptions import CONDITIONS
from src.data import CLASSES, IMAGES, ROOT, SEED, load_splits
from src.train import SIZE

OUT = ROOT / "reports" / "robustness"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, nargs="+", help="several models are averaged")
    ap.add_argument("--name", required=True)
    a = ap.parse_args()

    s = load_splits()
    val = s[s["split"] == "val"].reset_index(drop=True)
    clean_cut = val["path"].isin(pd.read_csv(ROOT / "data" / "background_cutouts.csv")["path"]).to_numpy()
    photos = [np.asarray(Image.open(IMAGES / p).convert("RGB")) for p in val["path"]]
    models = [keras.models.load_model(m, compile=False) for m in a.model]

    everything = np.ones(len(val), bool)
    jobs = [("clean", "all images", None, everything), ("clean", "cut-out subset", None, clean_cut)]
    jobs += [(f, lv, fn, clean_cut if f == "background" else everything)
             for (f, lv), fn in CONDITIONS.items()]
    rows, preds = [], []
    for family, level, fn, use in jobs:
        rng = np.random.default_rng(SEED)
        idx = np.flatnonzero(use)
        X = np.stack([
            np.asarray(Image.fromarray(fn(photos[i], rng) if fn else photos[i]).resize((SIZE, SIZE), Image.BILINEAR))
            for i in idx])
        p = np.mean([m.predict(X, batch_size=64, verbose=0) for m in models], axis=0)
        d = val.loc[idx, ["path", "label"]].assign(
            model=a.name, family=family, level=level,
            pred=np.array(CLASSES)[p.argmax(1)], confidence=p.max(1).round(4))
        preds.append(d)
        rows.append({"model": a.name, "family": family, "level": level, "n": len(d),
                     "macro_f1": round(macro_f1(d["label"], d["pred"]), 4),
                     "accuracy": round((d["label"] == d["pred"]).mean(), 4),
                     "mean_confidence": round(d["confidence"].mean(), 4)})
        print(rows[-1], flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT / f"{a.name}.csv", index=False)
    pd.concat(preds).to_csv(OUT / f"{a.name}_predictions.csv", index=False)


if __name__ == "__main__":
    main()
