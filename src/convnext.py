"""Train the last stage of ConvNeXt-Base on cached lower-layer features."""
import json

import keras
import numpy as np
import tensorflow as tf

from src.bank import BANK, CUT, split_convnext
from src.data import CLASSES, ROOT
from src.losses import MacroF1Checkpoint, WarmupCosine, class_weights, make_loss
from src.sampler import Sampler, mix
from src.views import KINDS

CONFIG = json.loads((ROOT / "configs" / "v3.json").read_text())
_upper = []


def load_bank():
    return [np.load(BANK / f"{k}.npy", mmap_mode="r") for k in KINDS]


def build(cfg):
    if not _upper:
        m = split_convnext()[1]
        _upper.append((m, m.get_weights()))
    upper, start = _upper[0]
    upper.set_weights(start)  # every run starts from the ImageNet weights
    upper.trainable = cfg["train_stage"]
    x = keras.Input(CUT)
    h = keras.layers.GlobalAveragePooling2D()(upper(x))
    h = keras.layers.LayerNormalization(epsilon=1e-6)(h)
    h = keras.layers.Dropout(cfg["dropout"])(h)
    return keras.Model(x, keras.layers.Dense(len(CLASSES), activation="softmax", name="head")(h))


def train(bank, rows, y, seed, cfg=None, sampler=None, inner=None):
    """Fit on `rows` only. `inner` rows, if given, choose the best epoch."""
    cfg = CONFIG["convnext"] | (cfg or {})
    keras.utils.set_random_seed(seed)
    rng = np.random.default_rng(seed)
    model = build(cfg)
    draw = Sampler(rows, y, CONFIG["sampler"] | (sampler or {}), rng)
    n = int(draw.quota.sum())
    steps = -(-n // cfg["batch"])
    eye = np.eye(len(CLASSES), dtype=np.float32)

    def batches():
        e = draw.epoch()
        for k in range(0, n, cfg["batch"]):
            b = e[k:k + cfg["batch"]]
            x = np.stack([bank[v][i] for i, v in b]).astype(np.float32)
            yield mix(x, eye[y[b[:, 0]]], cfg["mix"], rng)

    spec = (tf.TensorSpec((None, *CUT), tf.float32), tf.TensorSpec((None, len(CLASSES)), tf.float32))
    ds = tf.data.Dataset.from_generator(batches, output_signature=spec)
    ds = ds.apply(tf.data.experimental.assert_cardinality(steps)).prefetch(4)
    opt = keras.optimizers.AdamW(WarmupCosine(cfg["lr"], steps * cfg["epochs"], cfg["warmup"]),
                                 weight_decay=cfg["weight_decay"], clipnorm=1.0)
    model.compile(opt, make_loss(cfg["loss"], cfg["label_smoothing"]))
    calls = [] if inner is None else [MacroF1Checkpoint(np.asarray(bank[0][inner], np.float32), y[inner])]
    w = class_weights(y[rows], cfg["class_weight"]) if cfg["class_weight"] and cfg["mix"] == "none" else None
    h = model.fit(ds, epochs=cfg["epochs"], class_weight=w, callbacks=calls, verbose=0)
    return model, {"loss": h.history["loss"], "inner_macro_f1": calls[0].scores if calls else None}
