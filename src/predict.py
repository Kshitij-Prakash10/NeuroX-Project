"""Classify photos, say "unsure" when confidence is low, and show the evidence.

    python -m src.predict photo.jpg [more.jpg ...] [--out folder]
"""
import argparse
import json
from pathlib import Path

import keras
import matplotlib
import numpy as np
from PIL import Image

from src.data import CLASSES, ROOT

MODEL = ROOT / "models" / "waste_classifier.keras"
THRESHOLD_FILE = ROOT / "reports" / "unsure_threshold.json"
# Version 2: two models trained on the expanded set, probabilities averaged.
V2_MODELS = [ROOT / "models" / "waste_classifier_v2_b0.keras", ROOT / "models" / "waste_classifier_v2_b2.keras"]
V2_THRESHOLD_FILE = ROOT / "reports" / "unsure_threshold_v2.json"
SIZE = 224


def prepare(im):
    return np.asarray(im.convert("RGB").resize((SIZE, SIZE), Image.BILINEAR), np.float32)


class Classifier:
    """One trained model. The default is version 1, used in notebooks 02 to 06."""

    def __init__(self, path=MODEL, threshold_file=THRESHOLD_FILE):
        self.model = keras.models.load_model(path, compile=False)
        self.threshold = json.loads(threshold_file.read_text())["threshold"]
        self.backbone = next(l for l in self.model.layers if l.name.startswith("efficientnet"))
        self.kernel = self.model.layers[-1].get_weights()[0]

    def predict(self, X, classes=None):
        """Probabilities and heatmaps for a batch of 0-255 images.

        The head is average pooling plus one dense layer, so Grad-CAM on the
        class score reduces to the feature maps weighted by the dense weights. `classes` picks which class to explain (default: the top one).
        """
        X = np.asarray(X, np.float32)
        probs = self.model.predict(X, batch_size=64, verbose=0)
        maps = self.backbone.predict(X, batch_size=64, verbose=0)
        cams = np.einsum("nhwc,cn->nhw", maps, self.kernel[:, probs.argmax(1) if classes is None else classes])
        cams = np.maximum(cams, 0)
        return probs, cams / (cams.max((1, 2), keepdims=True) + 1e-9)

    def decide(self, p):
        return CLASSES[p.argmax()] if p.max() >= self.threshold else "unsure"


class ClassifierV2:
    """Average of the version 2 models: the recommended classifier."""

    def __init__(self):
        self.members = [Classifier(p, V2_THRESHOLD_FILE) for p in V2_MODELS]
        self.threshold = self.members[0].threshold
        self.decide = self.members[0].decide

    def predict(self, X):
        X = np.asarray(X, np.float32)
        probs = np.mean([m.model.predict(X, batch_size=64, verbose=0) for m in self.members], axis=0)
        cams = np.mean([m.predict(X, probs.argmax(1))[1] for m in self.members], axis=0)
        return probs, cams / (cams.max((1, 2), keepdims=True) + 1e-9)


def overlay(im, cam, strength=0.45):
    im = im.convert("RGB")
    heat = Image.fromarray((cam * 255).astype(np.uint8)).resize(im.size, Image.BICUBIC)
    colour = matplotlib.colormaps["inferno"](np.asarray(heat))[..., :3] * 255
    return Image.fromarray((np.asarray(im) * (1 - strength) + colour * strength).astype(np.uint8))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("photos", nargs="+")
    ap.add_argument("--out", help="folder for heatmap images")
    a = ap.parse_args()
    clf = ClassifierV2()
    ims = [Image.open(p).convert("RGB") for p in a.photos]
    probs, cams = clf.predict([prepare(im) for im in ims])
    for path, im, p, cam in zip(a.photos, ims, probs, cams):
        top = ", ".join(f"{CLASSES[i]} {p[i]:.0%}" for i in np.argsort(-p)[:3])
        answer = clf.decide(p)
        print(f"{path}: {answer}{' (send to manual sorting)' if answer == 'unsure' else ''}  [{top}]")
        if a.out:
            Path(a.out).mkdir(parents=True, exist_ok=True)
            overlay(im, cam).save(Path(a.out) / f"{Path(path).stem}_heatmap.jpg")


if __name__ == "__main__":
    main()
