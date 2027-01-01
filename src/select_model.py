"""Compare candidates on TrashNet validation and the RealWaste dev half.

    python -m src.select_model            # compare candidates
    python -m src.select_model --final X  # score X once on the RealWaste final half

Rule, fixed before any results: take the highest mean of the two macro F1
scores. Replace the main model only if TrashNet validation falls by at most
0.01 and the RealWaste dev gain has a 95% interval above zero.
"""
import argparse
import hashlib
import json

import keras
import numpy as np
import pandas as pd
from PIL import Image

from src.baseline import macro_f1, score
from src.data import CLASSES, IMAGES, ROOT, SEED, load_splits
from src.external import OUT, PHOTOS
from src.predict import prepare

M = ROOT / "models"
FILES = {
    "main": M / "waste_classifier.keras",
    "backgrounds": M / "waste_classifier_backgrounds.keras",
    "expanded B0": M / "waste_classifier_v2_b0.keras",
    "expanded B2": M / "waste_classifier_v2_b2.keras",
}
# A candidate is one model, or several whose probabilities are averaged.
CANDIDATES = {**{k: [k] for k in FILES},
              "expanded B0 + B2": ["expanded B0", "expanded B2"],
              "main + expanded B2": ["main", "expanded B2"]}
CACHE = ROOT / "data" / "cache"


def photos(which):
    if which == "val":
        d = load_splits().query("split == 'val'")
        return d.reset_index(drop=True), IMAGES
    d = pd.read_csv(ROOT / "data" / "realwaste_split.csv").query("split == @which")
    return d.reset_index(drop=True), PHOTOS


def probabilities(members, which):
    d, folder = photos(which)
    X, out = None, []
    for m in members:
        version = hashlib.md5(FILES[m].read_bytes()).hexdigest()[:8]  # a changed model gets a new cache file
        f = CACHE / f"probs_{m.replace(' ', '_')}_{which}_{version}.npy"
        if not f.exists():
            if X is None:
                X = np.stack([prepare(Image.open(folder / p)) for p in d["path"]]).astype(np.uint8)
            np.save(f, keras.models.load_model(FILES[m], compile=False).predict(X, batch_size=64, verbose=0))
        out.append(np.load(f))
    return d["label"].to_numpy(), np.mean(out, axis=0)


def paired(y, new, old, n=500):
    rng = np.random.default_rng(SEED)
    d = [macro_f1(y[i], new[i]) - macro_f1(y[i], old[i]) for i in rng.integers(0, len(y), (n, len(y)))]
    return np.percentile(d, [2.5, 97.5]).round(3).tolist()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--final", choices=list(CANDIDATES))
    a = ap.parse_args()
    names = np.array(CLASSES)
    if a.final:
        f = OUT / "realwaste_final.json"
        if f.exists():
            raise SystemExit("The RealWaste final half has already been scored.")
        preds = {}
        for c in ("main", a.final):
            y, p = probabilities(CANDIDATES[c], "final")
            preds[c] = names[p.argmax(1)]
        out = {c: {k: round(float(v), 4) for k, v in score(y, p).items()} for c, p in preds.items()}
        out["gain_95_interval"] = paired(y, preds[a.final], preds["main"])
        f.write_text(json.dumps(out, indent=1))
        print(json.dumps(out, indent=1))
        return
    rows, base = {}, {}
    for c, members in CANDIDATES.items():
        r = {}
        for which in ("val", "dev"):
            y, p = probabilities(members, which)
            pred = names[p.argmax(1)]
            base.setdefault(which, pred)  # the first candidate is the main model
            r[f"{which}_f1"] = macro_f1(y, pred)
            r[f"{which}_gain_low"], r[f"{which}_gain_high"] = paired(y, pred, base[which])
        r["mean_f1"] = (r["val_f1"] + r["dev_f1"]) / 2
        rows[c] = r
    t = pd.DataFrame(rows).T.sort_values("mean_f1", ascending=False).round(3)
    t.to_csv(ROOT / "reports" / "model_selection.csv", index_label="candidate")
    print(t.to_string())


if __name__ == "__main__":
    main()
