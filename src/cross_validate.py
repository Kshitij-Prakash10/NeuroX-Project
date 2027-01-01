"""Five-fold grouped cross-validation inside the TrashNet training split.

    python -m src.cross_validate v1_b0 v3_convnext --seed 42
    python -m src.cross_validate v3_convnext --set convnext.loss=focal2 --tag focal2

Every fold trains a fresh model on its own training photos and predicts the
held-out ones, giving one out-of-fold (OOF) prediction per training photo.
Epoch counts are fixed, so held-out photos never pick a checkpoint. Finished
folds are saved and skipped on a re-run. Validation and test are not read.
"""
import argparse
import gc
import json
import shutil
import subprocess
import time

import keras
import numpy as np
import pandas as pd
from PIL import Image

from src.bank import view_images
from src.data import CLASSES, ROOT, SEED
from src.metrics import class_ids, folds, summary, training_images
from src.views import KINDS

OUT = ROOT / "reports" / "v3" / "cross_validation"
WORK = ROOT / "data" / "cache" / "v3_folds"
WEIGHTS = ROOT / "data" / "cache" / "v3_weights"  # fold weights, kept for test-time augmentation
RECIPES = ["v1_noaug", "v1_backgrounds", "v1_b0", "v2_b0", "v2_b2", "v3_b0", "v3_b2", "v3_convnext"]


def fit_v3_efficientnet(backbone, rows, y, seed, cfg, sampler):
    """EfficientNetV2 on the V3 views with AdamW, warm-up and cosine decay."""
    import tensorflow as tf

    from src.losses import WarmupCosine, class_weights, make_loss
    from src.sampler import Sampler, mix
    from src.train import FIRST_TRAINABLE, build

    keras.utils.set_random_seed(seed)
    rng = np.random.default_rng(seed)
    views = [view_images(k) for k in KINDS]
    model, base = build(backbone, augment=False, dropout=cfg["dropout"])
    draw = Sampler(rows, y, sampler, rng)
    n, eye = int(draw.quota.sum()), np.eye(len(CLASSES), dtype=np.float32)
    steps = -(-n // cfg["batch"])

    def batches():
        e = draw.epoch()
        for k in range(0, n, cfg["batch"]):
            b = e[k:k + cfg["batch"]]
            x = np.stack([views[v][i] for i, v in b]).astype(np.float32)
            yield mix(x, eye[y[b[:, 0]]], cfg["mix"], rng)

    spec = (tf.TensorSpec((None, 224, 224, 3), tf.float32), tf.TensorSpec((None, len(CLASSES)), tf.float32))
    ds = tf.data.Dataset.from_generator(batches, output_signature=spec)
    ds = ds.apply(tf.data.experimental.assert_cardinality(steps)).prefetch(4)
    w = class_weights(y[rows], cfg["class_weight"]) if cfg["class_weight"] and cfg["mix"] == "none" else None
    history = []
    for stage, epochs in (("head", cfg["head_epochs"]), ("tune", cfg["epochs"])):
        base.trainable = stage == "tune"
        if base.trainable:
            for layer in base.layers[:[l.name for l in base.layers].index(FIRST_TRAINABLE[backbone])]:
                layer.trainable = False
        rate = 1e-3 if stage == "head" else WarmupCosine(cfg["lr"], steps * epochs, cfg["warmup"])
        model.compile(keras.optimizers.AdamW(rate, weight_decay=cfg["weight_decay"], clipnorm=1.0),
                      make_loss(cfg["loss"], cfg["label_smoothing"]))
        history += model.fit(ds, epochs=epochs, class_weight=w, verbose=0).history["loss"]
    return model, {"loss": history}


def run_fold(recipe, train, y, tr, te, seed, cfg, sampler, fold):
    if recipe == "v3_convnext":
        from src import convnext

        bank = convnext.load_bank()
        model, info = convnext.train(bank, tr, y, seed, cfg, sampler)
        return model.predict(np.asarray(bank[0][te], np.float32), batch_size=64, verbose=0), info, model
    clean = view_images("clean")
    backbone = "efficientnetv2" + (recipe[-2:] if recipe[-2:] in ("b0", "b2") else "b0")
    if recipe.startswith("v3"):
        model, info = fit_v3_efficientnet(backbone, tr, y, seed, cfg, sampler)
    else:
        from src.train import fit

        swapper = None
        if recipe.startswith("v1"):
            X, target = np.asarray(clean[tr]), y[tr]
            if recipe == "v1_backgrounds":
                from src.backgrounds import BackgroundSwapper

                swapper = BackgroundSwapper(train["path"].iloc[tr].tolist(), target, X)
        else:  # version 2: expand this fold's own training photos
            folder = WORK / f"expanded_fold{fold}"
            if not (folder / "index.csv").exists():
                from src.augment import expand

                shutil.rmtree(folder, ignore_errors=True)
                expand(train.iloc[tr], folder).to_csv(folder / "index.csv", index=False)
            index = pd.read_csv(folder / "index.csv")
            assert set(index["source"]) <= set(train["path"].iloc[tr])
            X, target = np.stack([np.asarray(Image.open(folder / f)) for f in index["file"]]), class_ids(index["label"])
        model, loss = fit(X, target, backbone, recipe != "v1_noaug", 2, 8, 3e-4, seed, swapper)
        info = {"loss": loss}
    return model.predict(np.asarray(clean[te]), batch_size=64, verbose=0), info, model


def load_oof(name):
    """(labels, groups, probabilities) in training-split order."""
    d = pd.read_csv(OUT / name / "oof.csv")
    t = training_images()
    assert d["path"].tolist() == t["path"].tolist()
    return class_ids(d["label"]), t["group"].to_numpy(), d[CLASSES].to_numpy()


def run(recipe, seed=SEED, tag="", overrides=None, sampler=None, only=None):
    config = json.loads((ROOT / "configs" / "v3.json").read_text())
    cfg = (config["convnext" if recipe == "v3_convnext" else "efficientnet"] | (overrides or {})) if recipe.startswith("v3") else {}
    sampler = config["sampler"] | (sampler or {})
    name = f"{recipe}{'_' + tag if tag else ''}_seed{seed}"
    folder = OUT / name
    folder.mkdir(parents=True, exist_ok=True)
    train = training_images()
    y = class_ids(train["label"])
    meta = {"recipe": recipe, "seed": seed, "fold_seed": SEED, "config": cfg,
            "sampler": sampler if recipe.startswith("v3") else None}
    f = folder / "config.json"
    if f.exists() and json.loads(f.read_text())["config"] != cfg:
        raise SystemExit(f"{name} exists with different settings; choose another --tag")
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=ROOT).stdout.strip()
    f.write_text(json.dumps(meta | {"git_commit": commit}, indent=1))
    for i, (tr, te) in enumerate(folds(train)):
        out = folder / f"fold{i}.csv"
        if out.exists() or (only is not None and i not in only):
            continue
        assert not set(train["group"].iloc[tr]) & set(train["group"].iloc[te])
        start = time.time()
        probs, info, model = run_fold(recipe, train, y, tr, te, seed, cfg, sampler, i)
        r = {"fold": i, "seconds": round(time.time() - start), "parameters": model.count_params(),
             **summary(y[te], probs), **info}
        (folder / f"fold{i}.json").write_text(json.dumps(r, indent=1))
        train.iloc[te][["path", "label"]].assign(fold=i, **{c: probs[:, k].round(6) for k, c in enumerate(CLASSES)}
                                                 ).to_csv(out, index=False)
        print(name, i, r["macro_f1"], r["accuracy"], "trash", r["trash_f1"], r["seconds"], "s", flush=True)
        if not tag:
            (WEIGHTS / name).mkdir(parents=True, exist_ok=True)
            model.save_weights(WEIGHTS / name / f"fold{i}.weights.h5")
        if recipe != "v3_convnext":
            del model
            keras.backend.clear_session()
        gc.collect()
    parts = [folder / f"fold{i}.csv" for i in range(len(folds(train)))]
    if all(p.exists() for p in parts):
        d = pd.concat([pd.read_csv(p) for p in parts]).set_index("path").loc[train["path"]].reset_index()
        d.to_csv(folder / "oof.csv", index=False)
        per = [json.loads((folder / f"fold{i}.json").read_text()) for i in range(len(parts))]
        s = {"pooled": summary(y, d[CLASSES].to_numpy()),
             "fold_macro_f1": [p["macro_f1"] for p in per],
             "mean_macro_f1": round(float(np.mean([p["macro_f1"] for p in per])), 4),
             "sd_macro_f1": round(float(np.std([p["macro_f1"] for p in per], ddof=1)), 4),
             "mean_accuracy": round(float(np.mean([p["accuracy"] for p in per])), 4),
             "train_seconds": sum(p["seconds"] for p in per), "parameters": per[0]["parameters"]}
        (folder / "summary.json").write_text(json.dumps(s, indent=1))
        print(name, "POOLED", s["pooled"]["macro_f1"], s["pooled"]["accuracy"], "trash", s["pooled"]["trash_f1"], flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("recipes", nargs="+", choices=RECIPES)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--tag", default="")
    ap.add_argument("--set", nargs="*", default=[], help="e.g. loss=focal2 lr=5e-5 sampler.S=0")
    ap.add_argument("--folds", type=int, nargs="*")
    ap.add_argument("--threads", type=int, default=0)
    a = ap.parse_args()
    if a.threads:
        import tensorflow as tf

        tf.config.threading.set_intra_op_parallelism_threads(a.threads)
    cfg, sampler = {}, {}
    for item in a.set:
        k, v = item.split("=")
        try:
            v = json.loads(v)
        except json.JSONDecodeError:
            pass
        (sampler if k.startswith("sampler.") else cfg)[k.removeprefix("sampler.")] = v
    for r in a.recipes:
        run(r, a.seed, a.tag, cfg, sampler, a.folds)


if __name__ == "__main__":
    main()
