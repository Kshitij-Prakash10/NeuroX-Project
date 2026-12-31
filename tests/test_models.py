"""Model checks. Slower: loads the saved networks (about a minute on a CPU)."""
import json

import numpy as np
import pytest

from src.data import CLASSES, ROOT

M = ROOT / "models"
rng = np.random.default_rng(0)
X = np.repeat(np.repeat(rng.integers(0, 255, (3, 28, 28, 3), np.uint8), 8, 1), 8, 2)
needs_v3 = pytest.mark.skipif(not (M / "v3" / "config.json").exists(), reason="version 3 is not trained")


@pytest.fixture(scope="module")
def v3():
    from src.predict_v3 import ClassifierV3

    return ClassifierV3()


@pytest.mark.parametrize("name", ["Classifier", "ClassifierV2"])
def test_versions_1_and_2_still_work(name):
    from src import predict

    p, heat = getattr(predict, name)().predict(X.astype(np.float32))
    assert p.shape == (3, 6) and np.allclose(p.sum(1), 1, atol=1e-4)
    assert len(heat) == 3


def test_convnext_rebuild_equals_keras_original():
    import keras

    from src.bank import split_convnext

    ref = keras.applications.ConvNeXtBase(include_top=False, weights="imagenet", input_shape=(224, 224, 3))
    lower, upper = split_convnext()
    a = ref.predict(X.astype(np.float32), verbose=0)
    b = upper.predict(lower.predict(X.astype(np.float32), verbose=0), verbose=0)
    b = np.asarray(ref.layers[-1](b))  # the rebuild leaves out the original's last normalisation
    assert np.abs(a - b).max() < 1e-3 * np.abs(a).max()


def test_test_time_views_are_permutations_of_the_photo():
    from src.members import TTA, VIEWS

    assert TTA[1] == ["original"]
    for f in VIEWS.values():
        v = f(X)
        assert v.shape == X.shape and (np.sort(v.ravel()) == np.sort(X.ravel())).all()


@needs_v3
def test_v3_probabilities_and_repeatability(v3):
    p = v3.predict(X)
    assert p.shape == (3, 6) and np.allclose(p.sum(1), 1, atol=1e-4) and (p >= 0).all()
    assert np.allclose(p, v3.predict(X), atol=1e-5)
    c = json.loads((M / "v3" / "config.json").read_text())
    assert c["classes"] == CLASSES
    assert sum(m["weight"] for m in c["main"]["members"]) == pytest.approx(1)


@needs_v3
def test_tta_is_the_mean_of_its_views(v3):
    from src.members import VIEWS

    two = v3.member_probabilities(X, ["original", "hflip"])
    one = [v3.member_probabilities(VIEWS[k](X), ["original"]) for k in ("original", "hflip")]
    assert np.allclose(two, np.mean(one, 0), atol=1e-5)


@needs_v3
def test_compact_weights_survive_save_and_reload(v3, tmp_path):
    from src.predict_v3 import save_compact

    model = v3.members[0][2]
    save_compact(model, tmp_path / "m.npz")
    z = np.load(tmp_path / "m.npz")
    for k, w in zip(sorted(z.files), model.get_weights()):
        assert np.allclose(z[k], w, rtol=2e-3, atol=1e-6)


@needs_v3
def test_threshold_and_submission_layout(v3, tmp_path):
    from PIL import Image

    from src.predict_v3 import table

    assert v3.decide(np.full(6, 1 / 6)) == "unsure" and v3.decide(np.eye(6)[2]) == "metal"
    f = tmp_path / "a.jpg"
    Image.fromarray(X[0]).save(f)
    d = table(v3, [f])
    assert list(d.columns) == ["image_id", "predicted_class", "confidence", *[f"{c}_probability" for c in CLASSES], "decision"]
    assert d["predicted_class"][0] in CLASSES


@needs_v3
def test_heatmap_range(v3):
    h = v3.heatmaps(X[:1], np.array([0]))
    assert h.ndim == 3 and h.min() >= 0 and h.max() <= 1
