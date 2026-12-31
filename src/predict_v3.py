"""Version 3 classifier: weighted members, optional TTA, calibrated confidence.

    python -m src.predict_v3 photo.jpg [more.jpg] [--tta 1|2|4|6] [--light] [--out folder]
    python -m src.predict_v3 folder/ --csv predictions.csv

Everything it needs is in models/v3/config.json. The six-class prediction is
always given; "decision" additionally says "unsure" when confidence is low.
"""
import argparse
import json
import time
from pathlib import Path

import keras
import numpy as np
import pandas as pd
import tensorflow as tf
from PIL import Image, ImageOps

from src.calibration import temper
from src.data import CLASSES, ROOT
from src.members import TTA, VIEWS, load_weights, predict

FOLDER = ROOT / "models" / "v3"
CONFIG = FOLDER / "config.json"
SIZE = 224


def open_photo(path):
    return ImageOps.exif_transpose(Image.open(path)).convert("RGB")


def prepare(im):
    return np.asarray(im.convert("RGB").resize((SIZE, SIZE), Image.BILINEAR), np.uint8)


def save_compact(model, path):
    """Weights as 16-bit floats: half the size, with no measurable change."""
    np.savez_compressed(path, **{f"w{i:04d}": w.astype(np.float16) for i, w in enumerate(model.get_weights())})


def load_member(m):
    path = FOLDER / m["file"]
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing. See 'Train version 3' in README.md.")
    if path.suffix == ".keras":  # a saved version 1 or 2 network
        return keras.models.load_model(path, compile=False)
    if path.suffix != ".npz":
        return load_weights(m["recipe"], path)
    from src import convnext

    convnext._upper.clear()
    model = convnext.build(convnext.CONFIG["convnext"])
    convnext._upper.clear()
    z = np.load(path)
    model.set_weights([z[k].astype(np.float32) for k in sorted(z.files)])
    return model


class ClassifierV3:
    def __init__(self, light=False, tta=None):
        self.config = json.loads(CONFIG.read_text())
        c = self.config["light"] if light else self.config["main"]
        self.members = [(m["recipe"], m["weight"], load_member(m)) for m in c["members"]]
        self.temperature, self.threshold = c["temperature"], c["threshold"]
        self.views = TTA[c["tta"] if tta is None else tta]

    def member_probabilities(self, X, views=None):
        """Shape (members, photos, classes), averaged over the views."""
        X = np.asarray(X, np.uint8)
        views = self.views if views is None else views
        batch = np.concatenate([VIEWS[v](X) for v in views])  # all views in one pass: faster than one by one
        return np.stack([predict(r, m, batch).reshape(len(views), len(X), -1).mean(0) for r, _, m in self.members])

    def predict(self, X):
        """Calibrated six-class probabilities. Calibration never changes the top class."""
        P = self.member_probabilities(X)
        return temper(np.tensordot([w for _, w, _ in self.members], P, 1), self.temperature)

    def decide(self, p):
        return CLASSES[int(p.argmax())] if p.max() >= self.threshold else "unsure"

    def heatmaps(self, X, classes):
        """Weighted average of the members' Grad-CAM maps, scaled to 0-1."""
        maps = [w * gradcam(r, m, X, classes) for r, w, m in self.members]
        size = max(m.shape[1] for m in maps)
        cam = np.sum([tf.image.resize(m[..., None], (size, size)).numpy()[..., 0] for m in maps], 0)
        return cam / (cam.max((1, 2), keepdims=True) + 1e-9)


def gradcam(recipe, model, X, classes):
    """Grad-CAM on the last feature map, for the class score before softmax."""
    if recipe == "v3_convnext":
        from src.bank import lower_features
        from src.members import convnext_lower

        x = tf.cast(lower_features(np.asarray(X, np.uint8), convnext_lower()), tf.float32)
    else:
        x = tf.cast(np.asarray(X), tf.float32)
    body = next(i for i, l in enumerate(model.layers) if isinstance(l, keras.Model) and not isinstance(l, keras.Sequential))
    for layer in model.layers[1:body + 1]:
        x = layer(x, training=False)
    dense = model.layers[-1]
    with tf.GradientTape() as tape:
        tape.watch(x)
        h = x
        for layer in model.layers[body + 1:-1]:
            h = layer(h, training=False)
        logit = tf.gather(tf.matmul(h, dense.kernel) + dense.bias, classes, axis=1, batch_dims=1)
    g = tape.gradient(logit, x)
    cam = tf.nn.relu(tf.reduce_sum(x * tf.reduce_mean(g, (1, 2), keepdims=True), -1)).numpy()
    return cam / (cam.max((1, 2), keepdims=True) + 1e-9)


def table(clf, paths, ids=None):
    """Predictions in the submission layout, plus a separate decision column."""
    p = np.concatenate([clf.predict(np.stack([prepare(open_photo(f)) for f in paths[i:i + 64]])) for i in range(0, len(paths), 64)])
    d = pd.DataFrame({"image_id": [Path(f).name for f in paths] if ids is None else ids,
                      "predicted_class": np.array(CLASSES)[p.argmax(1)], "confidence": p.max(1).round(6)})
    for i, c in enumerate(CLASSES):
        d[f"{c}_probability"] = p[:, i].round(6)
    d["decision"] = [clf.decide(q) for q in p]
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("photos", nargs="+", help="image files or folders")
    ap.add_argument("--tta", type=int, choices=list(TTA), help="number of test-time views (default: from the config)")
    ap.add_argument("--light", action="store_true", help="use the small single model")
    ap.add_argument("--out", help="folder for Grad-CAM images")
    ap.add_argument("--csv", help="write predictions to this file")
    a = ap.parse_args()
    paths = []
    for p in map(Path, a.photos):
        paths += sorted(f for f in p.iterdir() if f.suffix.lower() in {".jpg", ".jpeg", ".png"}) if p.is_dir() else [p]
    clf = ClassifierV3(a.light, a.tta)
    start = time.time()
    d = table(clf, paths)
    seconds = time.time() - start
    for r in d.itertuples(index=False):
        note = " (send to manual sorting)" if r.decision == "unsure" else ""
        print(f"{r.image_id}: {r.predicted_class} {r.confidence:.0%}; decision: {r.decision}{note}")
    print(f"{len(d)} photos in {seconds:.1f} s")
    if a.csv:
        d.to_csv(a.csv, index=False)
    if a.out:
        from src.predict import overlay

        Path(a.out).mkdir(parents=True, exist_ok=True)
        ids = d["predicted_class"].map({c: i for i, c in enumerate(CLASSES)}).to_numpy()
        for p, k in zip(paths, ids):
            im = open_photo(p)
            overlay(im, clf.heatmaps(prepare(im)[None], np.array([k]))[0]).save(Path(a.out) / f"{p.stem}_heatmap.jpg")


if __name__ == "__main__":
    main()
