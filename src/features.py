"""Image features for the baselines. Nothing here is fitted to TrashNet."""
import hashlib

import numpy as np
from PIL import Image

from src.data import IMAGES, ROOT

CACHE = ROOT / "data" / "cache"


def colour_histograms(paths, bins=16):
    """Normalised RGB histogram: colour only, no shape or texture."""
    out = []
    for p in paths:
        with Image.open(IMAGES / p) as im:
            px = np.asarray(im.convert("RGB").resize((128, 96)))
        out.append(np.concatenate([
            np.histogram(px[..., c], bins=bins, range=(0, 256))[0] for c in range(3)
        ]) / (128 * 96))
    return np.array(out)


def mobilenet_features(paths):
    """Frozen ImageNet MobileNetV2 embeddings (1280-d), cached on disk."""
    paths = list(paths)
    key = hashlib.md5("\n".join(paths).encode()).hexdigest()[:12]
    cache = CACHE / f"mobilenetv2_{key}.npy"
    if cache.exists():
        return np.load(cache)

    import tensorflow as tf

    def load(p):
        im = tf.io.decode_jpeg(tf.io.read_file(p), channels=3)
        return tf.image.resize(im, (224, 224)) / 127.5 - 1.0

    model = tf.keras.applications.MobileNetV2(
        weights="imagenet", include_top=False, pooling="avg", input_shape=(224, 224, 3)
    )
    ds = tf.data.Dataset.from_tensor_slices([str(IMAGES / p) for p in paths])
    ds = ds.map(load, num_parallel_calls=tf.data.AUTOTUNE).batch(64).prefetch(2)
    feats = model.predict(ds, verbose=0)
    CACHE.mkdir(parents=True, exist_ok=True)
    np.save(cache, feats)
    return feats
