"""Score versions 1, 2 and 3 on identical images.

    python -m src.evaluate_v3 val robustness      # development data
    python -m src.evaluate_v3 external            # RealWaste, frozen models only
    python -m src.evaluate_v3 test                # TrashNet test, once per frozen V3 config

Nothing here changes a model, a weight or a threshold.
"""
import argparse
import hashlib
import json

import numpy as np
import pandas as pd
from PIL import Image

from src import corruptions as c
from src.data import CLASSES, IMAGES, ROOT, SEED, load_splits
from src.metrics import class_ids, interval, paired_interval, summary
from src.predict_v3 import CONFIG, ClassifierV3, prepare, table
from src.views import perspective

OUT = ROOT / "reports" / "v3"
M = ROOT / "models"
VERSIONS = {"V1": ["waste_classifier.keras"], "V2": ["waste_classifier_v2_b0.keras", "waste_classifier_v2_b2.keras"]}


def motion_blur(im, length):
    from scipy import ndimage

    k = np.zeros((length, length))
    k[np.arange(length), np.arange(length)] = 1 / length
    return c._u8(np.stack([ndimage.convolve(im[..., i].astype(float), k, mode="reflect") for i in range(3)], -1))


def occlude(im, share, rng):
    """A plain hand- or object-sized block over part of the photo."""
    h, w = im.shape[:2]
    bh, bw = int(h * share**0.5), int(w * share**0.5)
    y, x = rng.integers(h // 8, h - bh - h // 8 + 1), rng.integers(w // 8, w - bw - w // 8 + 1)
    out = im.copy()
    out[y:y + bh, x:x + bw] = (110, 95, 85)
    return out


def crop(im, share):
    h, w = im.shape[:2]
    a, b = int(h * share), int(w * share)
    return im[(h - a) // 2:(h + a) // 2, (w - b) // 2:(w + b) // 2]


def viewpoint(im, rng, amount):
    n = 384
    return perspective(np.asarray(Image.fromarray(im).resize((n, n), Image.BILINEAR)), rng, amount)


EXTRA = {
    ("cold light", "mild"): lambda im, r: c.colour_cast(im, (0.78, 0.92, 1.0)),
    ("cold light", "strong"): lambda im, r: c.colour_cast(im, (0.55, 0.82, 1.0)),
    ("motion blur", "mild"): lambda im, r: motion_blur(im, 9),
    ("motion blur", "strong"): lambda im, r: motion_blur(im, 23),
    ("viewpoint", "mild"): lambda im, r: viewpoint(im, r, 0.08),
    ("viewpoint", "strong"): lambda im, r: viewpoint(im, r, 0.18),
    ("occlusion", "10%"): lambda im, r: occlude(im, 0.10, r),
    ("occlusion", "25%"): lambda im, r: occlude(im, 0.25, r),
    ("crop", "80%"): lambda im, r: crop(im, 0.8),
    ("crop", "60%"): lambda im, r: crop(im, 0.6),
}
GROUPS = {"lighting": ["dark", "overexposed", "warm light", "cold light", "half shadow"],
          "image quality": ["blur", "motion blur", "noise", "jpeg"], "geometry": ["rotation", "viewpoint", "crop"],
          "occlusion": ["occlusion"], "background": ["background"]}


def load_versions():
    import keras

    old = {v: [keras.models.load_model(M / f, compile=False) for f in fs] for v, fs in VERSIONS.items()}
    v3 = ClassifierV3()

    def score(name, X):
        if name == "V3":
            return v3.predict(X)
        return np.mean([m.predict(np.asarray(X, np.float32), batch_size=64, verbose=0) for m in old[name]], 0)

    return score, v3


def frame(d, p, **extra):
    return d[["path", "label"]].assign(pred=np.array(CLASSES)[p.argmax(1)], confidence=p.max(1).round(5), **extra,
                                       **{k: p[:, i].round(5) for i, k in enumerate(CLASSES)})


def split_rows(which):
    s = load_splits()
    strict = pd.read_csv(ROOT / "data" / "strict_groups.csv")[["path", "strict_group", "lookalike_in_train"]]
    return s[s["split"] == which].merge(strict, on="path").reset_index(drop=True)


def report(d, P, groups, folder, name):
    y = class_ids(d["label"])
    folder.mkdir(parents=True, exist_ok=True)
    rows = []
    for v, p in P.items():
        rows.append({"version": v, "n": len(y), **summary(y, p), "interval": interval(y, p, groups),
                     "gain_over_v2": paired_interval(y, p, P["V2"], groups)})
        frame(d, p).to_csv(folder / f"{name}_{v}.csv", index=False)
    t = pd.DataFrame(rows)
    t.to_csv(folder / f"{name}_summary.csv", index=False)
    print(name, "\n", t[["version", "n", "macro_f1", "accuracy", "trash_f1", "trash_recall", "errors", "interval", "gain_over_v2"]].to_string(), flush=True)
    return t


def split_score(which, score):
    d = split_rows(which)
    X = np.stack([prepare(Image.open(IMAGES / p)) for p in d["path"]])
    P = {v: score(v, X) for v in ("V1", "V2", "V3")}
    report(d, P, d["strict_group"].to_numpy(), OUT / "final", which)
    k = ~d["lookalike_in_train"].to_numpy()
    report(d[k], {v: p[k] for v, p in P.items()}, d["strict_group"].to_numpy()[k], OUT / "final", f"{which}_strict")


def robustness(score):
    d = split_rows("val")
    cut = d["path"].isin(pd.read_csv(ROOT / "data" / "background_cutouts.csv")["path"]).to_numpy()
    photos = [np.asarray(Image.open(IMAGES / p).convert("RGB")) for p in d["path"]]
    jobs = [("clean", "all photos", None), ("clean", "cut-out subset", None)] + [(*k, f) for k, f in {**c.CONDITIONS, **EXTRA}.items()]
    rows, preds = [], []
    # finished conditions are kept per frozen config, so an interrupted run resumes
    cache = ROOT / "data" / "cache" / "v3_robustness" / hashlib.md5(CONFIG.read_bytes()).hexdigest()
    cache.mkdir(parents=True, exist_ok=True)
    for family, level, fn in jobs:
        idx = np.flatnonzero(cut) if family == "background" or level == "cut-out subset" else np.arange(len(d))
        rng = np.random.default_rng(SEED)
        X = np.stack([prepare(Image.fromarray(fn(photos[i], rng) if fn else photos[i])) for i in idx])
        y = class_ids(d["label"].iloc[idx])
        for v in ("V1", "V2", "V3"):
            f = cache / f"{family}_{level}_{v}.npy".replace(" ", "-")
            if not f.exists():
                np.save(f, score(v, X))
            p = np.load(f)
            rows.append({"version": v, "family": family, "level": level, "n": len(idx), **summary(y, p)})
            preds.append(frame(d.iloc[idx], p, version=v, family=family, level=level))
        print(family, level, [r["macro_f1"] for r in rows[-3:]], flush=True)
    (OUT / "robustness").mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT / "robustness" / "conditions.csv", index=False)
    pd.concat(preds).to_csv(OUT / "robustness" / "predictions.csv", index=False)


def external(score, v3):
    """RealWaste as five disjoint evaluation subsets of the same frozen models."""
    from sklearn.model_selection import StratifiedKFold

    from src.external import PHOTOS

    d = pd.read_csv(ROOT / "data" / "realwaste_split.csv")
    X = np.stack([prepare(Image.open(PHOTOS / p)) for p in d["path"]])
    P = {v: score(v, X) for v in ("V1", "V2", "V3")}
    # neighbouring file numbers may show the same item, so resample blocks of ten
    block = (d["label"] + (d["path"].str.extract(r"(\d+)\.jpg")[0].astype(int) // 10).astype(str)).to_numpy()
    out = OUT / "external"
    report(d, P, block, out, "realwaste")
    y, rows = class_ids(d["label"]), []
    for i, (_, te) in enumerate(StratifiedKFold(5, shuffle=True, random_state=SEED).split(y, y)):
        rows += [{"subset": i, "version": v, **summary(y[te], p[te])} for v, p in P.items()]
    pd.DataFrame(rows).to_csv(out / "realwaste_subsets.csv", index=False)
    half = {h: (d["split"] == h).to_numpy() for h in ("dev", "final")}
    pd.DataFrame([{"half": h, "version": v, **summary(y[k], p[k])} for h, k in half.items() for v, p in P.items()]
                 ).to_csv(out / "realwaste_halves.csv", index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", nargs="+", choices=["val", "robustness", "external", "test"])
    a = ap.parse_args()
    score, v3 = load_versions()
    for w in a.what:
        if w == "val":
            split_score("val", score)
        elif w == "robustness":
            robustness(score)
        elif w == "external":
            external(score, v3)
        else:
            stamp = OUT / "final" / "test_run.json"
            if stamp.exists():
                raise SystemExit("The test split has already been scored for version 3; see reports/v3/final/.")
            split_score("test", score)
            d = split_rows("test")
            table(v3, [IMAGES / p for p in d["path"]], d["path"]).to_csv(OUT / "final" / "submission_v3.csv", index=False)
            stamp.write_text(json.dumps({"config_sha256": hashlib.sha256(CONFIG.read_bytes()).hexdigest(),
                                         "note": "The test split was scored earlier for versions 1 and 2."}, indent=1))


if __name__ == "__main__":
    main()
