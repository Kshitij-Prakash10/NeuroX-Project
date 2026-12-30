"""Load trained V3 members and predict, with optional test-time augmentation."""
import keras
import numpy as np

from src.bank import lower_features, split_convnext

# Waste is photographed from above, so every orientation is a natural photo.
VIEWS = {
    "original": lambda x: x, "hflip": lambda x: x[:, :, ::-1], "rot180": lambda x: x[:, ::-1, ::-1],
    "vflip": lambda x: x[:, ::-1], "rot90": lambda x: np.rot90(x, 1, (1, 2)), "rot270": lambda x: np.rot90(x, 3, (1, 2)),
}
TTA = {1: ["original"], 2: ["original", "hflip"], 4: ["original", "hflip", "vflip", "rot180"], 6: list(VIEWS)}
_lower = []


def convnext_lower():
    if not _lower:
        _lower.append(split_convnext()[0])
    return _lower[0]


def load_weights(recipe, path):
    """The Keras model of a member. For ConvNeXt this is the trained upper part."""
    if recipe == "v3_convnext":
        from src import convnext

        convnext._upper.clear()  # a fresh copy, so several members can coexist
        model = convnext.build(convnext.CONFIG["convnext"])
        convnext._upper.clear()
    else:
        from src.train import build

        model = build("efficientnetv2" + recipe[-2:], augment=recipe[:2] != "v3")[0]
    model.load_weights(path)
    return model


def predict(recipe, model, images, lower=None):
    """Probabilities for uint8 images; `lower` may hold precomputed ConvNeXt features."""
    if recipe == "v3_convnext":
        images = lower_features(images, convnext_lower()) if lower is None else lower
    return model.predict(np.asarray(images, np.float32), batch_size=64, verbose=0)


def load_keras(path):
    return keras.models.load_model(path, compile=False)
