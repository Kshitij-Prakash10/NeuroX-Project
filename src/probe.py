"""Cheap screening: ConvNeXt fully frozen, only the classifier head is trained.

    python -m src.probe

Each setting takes seconds, so losses, class balancing, augmentation streams
and mixing can be compared on all five folds and three seeds. The findings
are only a screen; the best ideas are confirmed with the last stage trained.
"""
import json

import keras
import numpy as np
import pandas as pd

from src.bank import BANK, lower_features, split_convnext
from src.convnext import CONFIG, load_bank
from src.data import CLASSES, ROOT
from src.losses import WarmupCosine, class_weights, make_loss
from src.metrics import class_ids, folds, group_draws, macro_f1, summary, training_images
from src.sampler import Sampler, mix
from src.views import KINDS

OUT = ROOT / "reports" / "v3" / "ablations"
BASE = {"loss": "ce", "class_weight": 0.0, "label_smoothing": 0.05, "dropout": 0.3, "mix": "none", "lr": 1e-3,
        "weight_decay": 1e-4, "epochs": 20, "hard": 0.0}
CLEAN = {"A": 0, "B": 0, "S": 0, "clean": 1}
TRIALS = {  # name: (settings, sampler)
    "base": ({}, {}),
    "balance 0 (natural)": ({}, {"balance": 0.0}),
    "balance 1 (full)": ({}, {"balance": 1.0}),
    "sqrt class weights, natural": ({"class_weight": 0.5}, {"balance": 0.0}),
    "full class weights, natural": ({"class_weight": 1.0}, {"balance": 0.0}),
    "focal gamma 1": ({"loss": "focal1"}, {}),
    "focal gamma 2": ({"loss": "focal2"}, {}),
    "label smoothing 0": ({"label_smoothing": 0.0}, {}),
    "label smoothing 0.1": ({"label_smoothing": 0.1}, {}),
    "hard-example sampling": ({"hard": 1.0}, {}),
    "clean photos only": ({}, CLEAN),
    "clean + A": ({}, {"clean": 0.5, "A": 0.5, "B": 0, "S": 0}),
    "clean + A + B": ({}, {"clean": 0.34, "A": 0.33, "B": 0.33, "S": 0}),
    "mixup": ({"mix": "mixup"}, {}),
    "dropout 0.2": ({"dropout": 0.2}, {}),
    "dropout 0.4": ({"dropout": 0.4}, {}),
    "weight decay 1e-5": ({"weight_decay": 1e-5}, {}),
    "weight decay 1e-3": ({"weight_decay": 1e-3}, {}),
    "learning rate 3e-4": ({"lr": 3e-4}, {}),
    "learning rate 3e-3": ({"lr": 3e-3}, {}),
}


def pooled_features():
    """Average-pooled output of the untouched network for every view."""
    f = BANK / "pooled.npy"
    if not f.exists():
        upper = split_convnext()[1]
        x = keras.Model(upper.input, keras.layers.GlobalAveragePooling2D()(upper.output))
        np.save(f, np.stack([lower_features(b, x, 64).astype(np.float32) for b in load_bank()]))
    return np.load(f)


def fit_head(F, rows, y, seed, cfg, sampler):
    keras.utils.set_random_seed(seed)
    rng = np.random.default_rng(seed)
    draw = Sampler(rows, y, CONFIG["sampler"] | sampler, rng)
    n, eye, bs = int(draw.quota.sum()), np.eye(len(CLASSES), dtype=np.float32), 64
    model = keras.Sequential([keras.Input((F.shape[-1],)), keras.layers.LayerNormalization(epsilon=1e-6),
                              keras.layers.Dropout(cfg["dropout"]), keras.layers.Dense(len(CLASSES), activation="softmax")])
    steps = -(-n // bs)
    model.compile(keras.optimizers.AdamW(WarmupCosine(cfg["lr"], steps * cfg["epochs"]), weight_decay=cfg["weight_decay"]),
                  make_loss(cfg["loss"], cfg["label_smoothing"]))
    w = np.array(list(class_weights(y[rows], cfg["class_weight"]).values()), np.float32)
    hard = np.zeros(len(y))
    for epoch in range(cfg["epochs"]):
        e = draw.epoch()
        if cfg["hard"] and epoch >= 5:  # replace a fifth of the draws with currently hard training photos
            p = model.predict(F[0, rows], batch_size=512, verbose=0)[np.arange(len(rows)), y[rows]]
            hard = (1 - p) / (1 - p).sum()
            e[: n // 5, 0], e[: n // 5, 1] = rng.choice(rows, n // 5, p=hard), rng.integers(0, 4, n // 5)
            e = rng.permutation(e)
        for k in range(0, n, bs):
            b = e[k:k + bs]
            x, t = mix(F[b[:, 1], b[:, 0]], eye[y[b[:, 0]]], cfg["mix"], rng)
            model.train_on_batch(x, t, sample_weight=w[y[b[:, 0]]])
    return model


def main(seeds=(42, 123, 2026)):
    OUT.mkdir(parents=True, exist_ok=True)
    F, t = pooled_features(), training_images()
    y, groups = class_ids(t["label"]), t["group"].to_numpy()
    f = OUT / "head_screening.csv"
    rows = pd.read_csv(f).to_dict("records") if f.exists() else []
    probs = {}
    for name, (cfg, sampler) in TRIALS.items():
        p = OUT / "probs" / (name.replace(" ", "_").replace(",", "") + ".npy")
        p.parent.mkdir(exist_ok=True)
        if not p.exists():
            out = np.zeros((len(seeds), len(y), len(CLASSES)), np.float32)
            for s, seed in enumerate(seeds):
                for tr, te in folds(t):
                    out[s, te] = fit_head(F, tr, y, seed, BASE | cfg, sampler).predict(F[0, te], batch_size=512, verbose=0)
                keras.backend.clear_session()
            np.save(p, out)
        probs[name] = np.load(p)
    draws, rows = list(group_draws(groups, 400)), []
    base = [q.argmax(1) for q in probs["base"]]
    for name, q in probs.items():
        pred = [x.argmax(1) for x in q]
        gain = [np.mean([macro_f1(y[i], a[i]) - macro_f1(y[i], b[i]) for a, b in zip(pred, base)]) for i in draws]
        m = pd.DataFrame([summary(y, x) for x in q])
        rows.append({"trial": name, "macro_f1": m["macro_f1"].mean(), "seed_sd": m["macro_f1"].std(), "accuracy": m["accuracy"].mean(),
                     "trash_f1": m["trash_f1"].mean(), "trash_recall": m["trash_recall"].mean(),
                     "gain": m["macro_f1"].mean() - np.mean([macro_f1(y, b) for b in base]),
                     "gain_low": np.percentile(gain, 2.5), "gain_high": np.percentile(gain, 97.5),
                     "settings": json.dumps(TRIALS[name])})
    d = pd.DataFrame(rows).round(4)
    d.to_csv(f, index=False)
    print(d.drop(columns="settings").to_string())


if __name__ == "__main__":
    main()
