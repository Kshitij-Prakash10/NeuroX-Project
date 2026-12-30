"""Fine-tune an ImageNet backbone on TrashNet.

    python -m src.train --backbone mobilenetv2 --fold 0   # CV inside training split
    python -m src.train --backbone mobilenetv2            # train split -> val split

The number of epochs is fixed in advance, so the scored images never decide
when to stop. The test split is not read by this script.
"""
import argparse
import json
import time

import keras
import numpy as np
import pandas as pd
import tensorflow as tf
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.utils.class_weight import compute_class_weight

from src.backgrounds import BackgroundSwapper
from src.baseline import macro_f1
from src.data import CLASSES, IMAGES, ROOT, SEED, load_splits

SIZE = 224
BATCH = 32
N_FOLDS = 3
RUNS = ROOT / "reports" / "runs"
MODELS = ROOT / "models"
EXPANDED = ROOT / "data" / "augmented"
# Fine-tune from this layer onward; earlier layers hold generic edges/textures.
FIRST_TRAINABLE = {"mobilenetv2": "block_6_expand", "efficientnetv2b0": "block4a_expand_conv",
                   "efficientnetv2b2": "block4a_expand_conv"}


def load_images(paths):
    out = np.empty((len(paths), SIZE, SIZE, 3), np.uint8)
    for i, p in enumerate(paths):
        with Image.open(IMAGES / p) as im:
            out[i] = im.convert("RGB").resize((SIZE, SIZE), Image.BILINEAR)
    return out


def augmenter():
    """Items are photographed from above, so any orientation is plausible."""
    return keras.Sequential([
        keras.layers.RandomFlip("horizontal_and_vertical"),
        keras.layers.RandomRotation(0.25, fill_mode="reflect"),
        keras.layers.RandomZoom((-0.25, 0.1), fill_mode="reflect"),
        keras.layers.RandomBrightness(0.2, value_range=(0, 255)),
        keras.layers.RandomContrast(0.2, value_range=(0, 255)),
    ], name="augment")


def build(backbone, augment, dropout=0.3):
    """Model takes raw 0-255 RGB images. Returns (model, backbone layer)."""
    args = {"include_top": False, "weights": "imagenet", "input_shape": (SIZE, SIZE, 3)}
    inputs = keras.Input((SIZE, SIZE, 3))
    x = augmenter()(inputs) if augment else inputs
    if backbone == "mobilenetv2":
        base = keras.applications.MobileNetV2(**args)
        x = keras.layers.Rescaling(1 / 127.5, offset=-1)(x)
    else:
        family = {"efficientnetv2b0": keras.applications.EfficientNetV2B0,
                  "efficientnetv2b2": keras.applications.EfficientNetV2B2}
        base = family[backbone](**args)  # rescales internally
    # training=False keeps BatchNorm statistics fixed; batches are small.
    x = base(x, training=False)
    x = keras.layers.GlobalAveragePooling2D()(x)
    x = keras.layers.Dropout(dropout)(x)
    outputs = keras.layers.Dense(len(CLASSES), activation="softmax", dtype="float32")(x)
    return keras.Model(inputs, outputs), base


def fit(X, y, backbone, augment, head_epochs, epochs, lr, seed, swapper=None):
    """Train the new head, then also the later backbone layers, with a decaying rate."""
    keras.utils.set_random_seed(seed)
    model, base = build(backbone, augment)
    weights = dict(enumerate(compute_class_weight("balanced", classes=np.arange(len(CLASSES)), y=y)))
    Y = keras.utils.to_categorical(y, len(CLASSES))
    if swapper is None:
        ds = tf.data.Dataset.from_tensor_slices((X, Y)).shuffle(len(X), seed=seed).batch(BATCH).prefetch(2)
    else:
        rng = np.random.default_rng(seed)

        def batches():  # called once per epoch, so every epoch gets new surfaces
            Xe, order = swapper.epoch(rng), rng.permutation(len(X))
            for k in range(0, len(X), BATCH):
                yield Xe[order[k:k + BATCH]], Y[order[k:k + BATCH]]

        spec = (tf.TensorSpec((None, SIZE, SIZE, 3), tf.uint8), tf.TensorSpec((None, len(CLASSES)), tf.float32))
        ds = tf.data.Dataset.from_generator(batches, output_signature=spec)
        ds = ds.apply(tf.data.experimental.assert_cardinality(-(-len(X) // BATCH))).prefetch(2)
    loss = keras.losses.CategoricalCrossentropy(label_smoothing=0.1)
    history = []
    for trainable, n, rate in ((False, head_epochs, 1e-3), (True, epochs, None)):
        base.trainable = trainable
        if trainable:
            first = [l.name for l in base.layers].index(FIRST_TRAINABLE[backbone])
            for layer in base.layers[:first]:
                layer.trainable = False
        rate = rate or keras.optimizers.schedules.CosineDecay(lr, n * len(ds))
        model.compile(keras.optimizers.Adam(rate), loss, metrics=["accuracy"])
        h = model.fit(ds, epochs=n, class_weight=weights, verbose=2)
        history += h.history["loss"]
    return model, history


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", choices=list(FIRST_TRAINABLE), default="mobilenetv2")
    ap.add_argument("--no-augment", action="store_true")
    ap.add_argument("--backgrounds", action="store_true", help="swap backgrounds during training")
    ap.add_argument("--expanded", action="store_true",
                    help="train on the larger set from src.augment (not with --fold)")
    ap.add_argument("--fold", type=int, help="CV fold inside the training split")
    ap.add_argument("--head-epochs", type=int, default=2)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--threads", type=int, default=0, help="CPU threads, 0 = all")
    a = ap.parse_args()
    if a.expanded and (a.fold is not None or a.backgrounds):
        ap.error("--expanded cannot be combined with --fold or --backgrounds")
    if a.threads:
        tf.config.threading.set_intra_op_parallelism_threads(a.threads)

    s = load_splits()
    train = s[s["split"] == "train"].reset_index(drop=True)
    if a.fold is None:
        held = s[s["split"] == "val"].reset_index(drop=True)
    else:
        cv = StratifiedGroupKFold(N_FOLDS, shuffle=True, random_state=SEED)
        tr, te = list(cv.split(train, train["label"], train["group"]))[a.fold]
        train, held = train.iloc[tr], train.iloc[te]
    code = {c: i for i, c in enumerate(CLASSES)}

    start = time.time()
    if a.expanded:
        train = pd.read_csv(ROOT / "data" / "augmented_index.csv")
        assert set(train["source"]) <= set(s.loc[s["split"] == "train", "path"])  # training photos only
        X = np.stack([np.asarray(Image.open(EXPANDED / f)) for f in train["file"]])
    else:
        X = load_images(train["path"])
    y = train["label"].map(code).to_numpy()
    swapper = BackgroundSwapper(train["path"], y, X) if a.backgrounds else None
    model, history = fit(X, y, a.backbone, not a.no_augment, a.head_epochs, a.epochs, a.lr, a.seed, swapper)
    probs = model.predict(load_images(held["path"]), batch_size=64, verbose=0)
    pred = np.array(CLASSES)[probs.argmax(1)]

    name = f"{a.backbone}_{'plain' if a.no_augment else 'aug'}{'_bg' if a.backgrounds else ''}{'_expanded' if a.expanded else ''}_" + (
        f"fold{a.fold}" if a.fold is not None else f"val_seed{a.seed}")
    RUNS.mkdir(parents=True, exist_ok=True)
    held[["path", "label"]].assign(pred=pred, **{c: probs[:, i].round(5) for i, c in enumerate(CLASSES)}
                                   ).to_csv(RUNS / f"{name}.csv", index=False)
    result = {**vars(a), "macro_f1": macro_f1(held["label"], pred),
              "accuracy": float((pred == held["label"]).mean()),
              "train_loss": history, "seconds": round(time.time() - start)}
    (RUNS / f"{name}.json").write_text(json.dumps(result, indent=1))
    if a.fold is None:
        MODELS.mkdir(exist_ok=True)
        model.save(MODELS / f"{name}.keras")
    print(name, "macro F1", round(result["macro_f1"], 3), "acc", round(result["accuracy"], 3), result["seconds"], "s")


if __name__ == "__main__":
    main()
