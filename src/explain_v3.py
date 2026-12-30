"""Grad-CAM for versions 1, 2 and 3 on TrashNet validation photos.

    python -m src.explain_v3       # writes reports/v3/gradcam/

Also measures how much of each heatmap lies on the item, using the 209
hand-checked cut-outs. Test photos are not used.
"""
import matplotlib
import numpy as np
import pandas as pd
import tensorflow as tf
from PIL import Image

from src.corruptions import item_mask
from src.data import CLASSES, IMAGES, ROOT
from src.evaluate_v3 import M, VERSIONS, split_rows
from src.metrics import class_ids
from src.predict import overlay
from src.predict_v3 import ClassifierV3, gradcam, prepare

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

OUT = ROOT / "reports" / "v3" / "gradcam"


def grid(X, d, P, maps, rows, title, file):
    """One line per photo: the photo, then each version's heatmap and answer."""
    fig, ax = plt.subplots(len(rows), 4, figsize=(9, 2.05 * len(rows) + 0.4), squeeze=False)
    for r, i in enumerate(rows):
        ax[r, 0].imshow(Image.fromarray(X[i]).resize((256, 192)))
        ax[r, 0].set_title(f"{d['path'][i].split('/')[1][:-4]} (true: {d['label'][i]})", fontsize=8.5)
        for k, v in enumerate(("V1", "V2", "V3"), 1):
            p = P[v][i]
            right = CLASSES[p.argmax()] == d["label"][i]
            ax[r, k].imshow(overlay(Image.fromarray(X[i]).resize((256, 192)), maps[v][i]))
            ax[r, k].set_title(f"{v}: {CLASSES[p.argmax()]} {p.max():.0%}", fontsize=8.5, color="#1b6b45" if right else "#b5311f")
    for a in ax.flat:
        a.axis("off")
    fig.suptitle(title, fontsize=11)
    plt.tight_layout()
    plt.savefig(OUT / file, dpi=150)
    plt.close()


def main():
    import keras

    OUT.mkdir(parents=True, exist_ok=True)
    d = split_rows("val")
    y = class_ids(d["label"])
    photos = [Image.open(IMAGES / p).convert("RGB") for p in d["path"]]
    X = np.stack([prepare(im) for im in photos])
    P, maps, v3 = {}, {}, ClassifierV3()
    for v, files in VERSIONS.items():
        nets = [keras.models.load_model(M / f, compile=False) for f in files]
        P[v] = np.mean([m.predict(X.astype(np.float32), batch_size=64, verbose=0) for m in nets], 0)
        cls = P[v].argmax(1)
        maps[v] = np.mean([np.concatenate([gradcam("v1", m, X[i:i + 64], cls[i:i + 64]) for i in range(0, len(X), 64)]) for m in nets], 0)
    P["V3"] = v3.predict(X)
    cls = P["V3"].argmax(1)
    maps["V3"] = np.concatenate([v3.heatmaps(X[i:i + 32], cls[i:i + 32]) for i in range(0, len(X), 32)])

    ok, conf = {v: p.argmax(1) == y for v, p in P.items()}, P["V3"].max(1)
    wrong = np.flatnonzero(~ok["V3"])
    grid(X, d, P, maps, wrong[np.argsort(-conf[wrong])][:5], "Version 3: most confident mistakes", "confident_mistakes.png")
    good = np.flatnonzero(ok["V3"])
    grid(X, d, P, maps, good[np.argsort(conf[good])][:5], "Version 3: right but least confident", "uncertain_but_right.png")
    grid(X, d, P, maps, [good[(y[good] == c)][3] for c in range(6)], "One correct photo per class", "correct_by_class.png")
    differ = np.flatnonzero((P["V1"].argmax(1) != cls) | (P["V2"].argmax(1) != cls))
    grid(X, d, P, maps, differ[np.argsort(-conf[differ])][:6], "Photos on which the versions disagree", "disagreements.png")

    usable = d["path"].isin(pd.read_csv(ROOT / "data" / "background_cutouts.csv")["path"]).to_numpy()
    share = []
    for i in np.flatnonzero(usable):
        m = item_mask(np.asarray(photos[i]))
        if m is None:
            continue
        m = np.asarray(Image.fromarray((np.asarray(m, float) * 255).astype(np.uint8)).resize((224, 224)), float) / 255
        r = {"path": d["path"][i], "item_area": m.mean()}
        for v in maps:
            h = tf.image.resize(maps[v][i][..., None], (224, 224)).numpy()[..., 0]
            r[v] = float((h * m).sum() / (h.sum() + 1e-9))
        share.append(r)
    t = pd.DataFrame(share).round(4)
    t.to_csv(OUT / "heat_on_item.csv", index=False)
    print(len(t), "photos; mean share of heat on the item:\n", t.drop(columns="path").mean().round(3).to_string())


if __name__ == "__main__":
    main()
