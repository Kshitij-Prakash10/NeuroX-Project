"""Cache the frozen lower layers of ConvNeXt-Base for every training view.

    python -m src.bank

The lower layers keep their ImageNet-21k weights and never see a waste label,
so their outputs can be computed once and reused by every fold.
"""
from concurrent.futures import ProcessPoolExecutor

import keras
import numpy as np

from src.data import ROOT
from src.metrics import training_images
from src.views import KINDS, SIZE, make_view

VIEWS = ROOT / "data" / "cache" / "v3_views"
BANK = ROOT / "data" / "cache" / "v3_bank"
CUT = (14, 14, 512)


@keras.saving.register_keras_serializable(package="neurox")
class LayerScale(keras.layers.Layer):
    """Multiply each channel by a learned factor."""

    def build(self, shape):
        self.gamma = self.add_weight(shape=(shape[-1],), initializer="ones", name="gamma")

    def call(self, x):
        return x * self.gamma


def split_convnext():
    """(lower, upper): lower maps 0-255 images to CUT; upper is the last stage.

    Keras builds the depthwise layers as grouped convolutions, which are slow
    on a CPU. The same weights are loaded into real depthwise layers here;
    tests/test_models.py checks that the outputs agree.
    """
    from keras import layers

    ref = keras.applications.ConvNeXtBase(include_top=False, weights="imagenet", input_shape=(SIZE, SIZE, 3))
    p, weights = "convnext_base", []

    def copy(layer, name, depthwise=False):
        w = ref.get_layer(name).get_weights()
        if depthwise:
            w[0] = w[0].transpose(0, 1, 3, 2)
        weights.append((layer, w))
        return layer

    def block(x, stage, i, dim):
        n = f"{p}_stage_{stage}_block_{i}"
        h = copy(layers.DepthwiseConv2D(7, padding="same"), f"{n}_depthwise_conv", True)(x)
        h = copy(layers.LayerNormalization(epsilon=1e-6), f"{n}_layernorm")(h)
        h = copy(layers.Dense(4 * dim), f"{n}_pointwise_conv_1")(h)
        h = layers.Activation("gelu")(h)
        h = copy(layers.Dense(dim), f"{n}_pointwise_conv_2")(h)
        gamma = ref.get_layer(f"{n}_layer_scale").get_weights()
        scale = LayerScale()
        weights.append((scale, gamma))
        return layers.Add()([x, scale(h)])

    def down(x, i, dim):
        norm, conv = ref.get_layer(f"{p}_downsampling_block_{i}").layers[-2:]
        a, b = layers.LayerNormalization(epsilon=1e-6), layers.Conv2D(dim, 2, strides=2)
        weights.extend([(a, norm.get_weights()), (b, conv.get_weights())])
        return b(a(x))

    dims, depths = (128, 256, 512, 1024), (3, 3, 27, 3)
    inp = keras.Input((SIZE, SIZE, 3))
    x = layers.Normalization(mean=[123.675, 116.28, 103.53], variance=[58.395**2, 57.12**2, 57.375**2])(inp)
    conv, norm = [l for l in ref.get_layer(f"{p}_stem").layers if l.weights]
    stem, stem_norm = layers.Conv2D(dims[0], 4, strides=4), layers.LayerNormalization(epsilon=1e-6)
    weights.extend([(stem, conv.get_weights()), (stem_norm, norm.get_weights())])
    x = stem_norm(stem(x))
    for s in range(3):
        x = down(x, s - 1, dims[s]) if s else x
        for i in range(depths[s]):
            x = block(x, s, i, dims[s])
    lower = keras.Model(inp, x, name="lower")
    cut = keras.Input(CUT)
    x = down(cut, 2, dims[3])
    for i in range(depths[3]):
        x = block(x, 3, i, dims[3])
    upper = keras.Model(cut, x, name="upper")
    for layer, w in weights:
        layer.set_weights(w)
    return lower, upper


def _view(job):
    im = make_view(*job)
    return np.zeros((SIZE, SIZE, 3), np.uint8) if im is None else im


def view_images(kind):
    """All training photos in one view. Missing surface views are all zero."""
    f = VIEWS / f"{kind}.npy"
    if not f.exists():
        VIEWS.mkdir(parents=True, exist_ok=True)
        paths = training_images()["path"]
        with ProcessPoolExecutor() as pool:
            np.save(f, np.stack(list(pool.map(_view, [(p, kind) for p in paths], chunksize=16))))
    return np.load(f, mmap_mode="r")


def available(kind):
    return view_images(kind).reshape(len(training_images()), -1).any(1)


_compiled = {}


def lower_features(images, lower, batch=32):
    import tensorflow as tf

    if id(lower) not in _compiled:  # compile once; a new graph per call costs seconds
        _compiled[id(lower)] = (lower, tf.function(lambda x: lower(x, training=False), reduce_retracing=True))
    f = _compiled[id(lower)][1]
    return np.concatenate([f(tf.cast(images[i:i + batch], tf.float32)).numpy().astype(np.float16)
                           for i in range(0, len(images), batch)])


def main():
    lower = split_convnext()[0]
    BANK.mkdir(parents=True, exist_ok=True)
    for kind in KINDS:
        f = BANK / f"{kind}.npy"
        if f.exists():
            continue
        X, ok = view_images(kind), available(kind)
        out = np.zeros((len(X), *CUT), np.float16)
        out[ok] = lower_features(X[ok], lower)
        np.save(f, out)
        print(kind, int(ok.sum()), flush=True)


if __name__ == "__main__":
    main()
