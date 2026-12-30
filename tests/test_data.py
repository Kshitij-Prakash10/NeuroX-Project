"""Data, split and metric checks. Fast: no neural network is loaded.

Tests that need the TrashNet photos are skipped until `python -m src.data` has run.
"""
import json

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import f1_score

from src.calibration import choose_threshold, ece, fit_temperature, nll, temper
from src.data import CLASSES, IMAGES, MISLABELLED_DUPLICATES, ROOT, load_splits
from src.ensemble import best_weights, simplex
from src.metrics import class_ids, folds, macro_f1, summary, training_images

photos = pytest.mark.skipif(not IMAGES.exists(), reason="TrashNet is not downloaded")


def random_probs(n=400, seed=0):
    r = np.random.default_rng(seed)
    y = r.integers(0, 6, n)
    return y, r.dirichlet(np.ones(6), n) * 0.6 + np.eye(6)[y] * 0.4


def test_class_order_and_split_counts():
    s = load_splits()
    assert CLASSES == ["cardboard", "glass", "metal", "paper", "plastic", "trash"]
    assert set(s["label"]) == set(CLASSES) and s["path"].is_unique and len(s) == 2524
    assert s["split"].value_counts().to_dict() == {"train": 1764, "val": 381, "test": 379}
    assert not set(s["path"]) & set(MISLABELLED_DUPLICATES)


def test_no_group_crosses_the_original_splits():
    assert load_splits().groupby("group")["split"].nunique().max() == 1


def test_folds_are_grouped_complete_and_training_only():
    t = training_images()
    held = []
    for tr, te in folds(t):
        assert not set(t["group"].iloc[tr]) & set(t["group"].iloc[te])
        assert not set(tr) & set(te)
        assert set(t["label"].iloc[te]) == set(CLASSES)
        held += list(te)
    assert sorted(held) == list(range(1764))
    s = load_splits().set_index("path")["split"]
    assert set(s[t["path"]]) == {"train"}


def test_augmentation_sources_are_training_photos():
    train = set(training_images()["path"])
    assert set(pd.read_csv(ROOT / "data" / "augmented_index.csv")["source"]) <= train


def test_external_photos_never_reach_training():
    r = pd.read_csv(ROOT / "data" / "realwaste_split.csv")
    assert not set(r["path"]) & set(load_splits()["path"])
    use = ("src.external", "realwaste_split", "realwaste/", "external/")  # importing or opening it, not naming it
    readers = {f.name for f in (ROOT / "src").glob("*.py") if any(u in f.read_text() for u in use)}
    trainers = {"train.py", "convnext.py", "cross_validate.py", "sampler.py", "bank.py", "views.py", "final_v3.py",
                "augment.py", "backgrounds.py", "probe.py", "ensemble.py", "calibrate_v3.py", "metrics.py", "lookalikes.py"}
    assert readers and not readers & trainers


def test_macro_f1_matches_sklearn_and_keeps_missing_classes():
    y, p = random_probs()
    assert macro_f1(y, p.argmax(1)) == pytest.approx(f1_score(y, p.argmax(1), average="macro"))
    assert macro_f1(np.zeros(5, int), np.zeros(5, int)) == pytest.approx(1 / 6)
    assert summary(y, p)["macro_f1"] == pytest.approx(macro_f1(y, p.argmax(1)), abs=1e-4)


def test_class_weights():
    from src.losses import class_weights

    y = class_ids(training_images()["label"])
    w = class_weights(y, 1.0)
    total = np.array([w[i] for i in range(6)]) * np.bincount(y)
    assert np.allclose(total, total[0]) and w[5] == max(w.values())
    assert np.allclose(list(class_weights(y, 0.0).values()), 1)


def test_sampler_uses_only_given_rows():
    from src.sampler import Sampler

    y = class_ids(training_images()["label"])
    cfg = json.loads((ROOT / "configs" / "v3.json").read_text())["sampler"]
    tr, te = folds()[0]
    e = Sampler(tr, y, cfg, np.random.default_rng(0)).epoch()
    assert not set(e[:, 0]) & set(te)
    n = np.bincount(y[e[:, 0]], minlength=6)
    assert n[5] > np.bincount(y[tr])[5]  # trash is drawn more often than it occurs


def test_ensemble_weights():
    y, p = random_probs()
    assert all(w.sum() == pytest.approx(1) for w in simplex(3, 0.1))
    w = best_weights(np.stack([p, random_probs(seed=5)[1]]), y)
    assert w.sum() == pytest.approx(1) and w[0] > w[1]


def test_calibration_and_threshold():
    y, p = random_probs(3000)
    t = fit_temperature(y, p)
    q = temper(p, t)
    assert np.allclose(q.sum(1), 1) and (q.argmax(1) == p.argmax(1)).all()
    assert nll(y, q) <= nll(y, p) and 0 <= ece(y, q) <= 1
    cut = choose_threshold(y, p, 0.99)
    k = p.max(1) >= cut
    assert (p[k].argmax(1) == y[k]).mean() >= 0.99


@photos
def test_images_are_intact():
    from PIL import Image

    s = load_splits()
    for p in s["path"]:
        with Image.open(IMAGES / p) as im:
            assert im.size == (512, 384)
            im.verify()


@photos
def test_views_are_repeatable_and_have_the_right_size():
    from src.views import make_view

    p = training_images()["path"].iloc[0]
    for kind in ("clean", "A0", "B0"):
        a, b = make_view(p, kind), make_view(p, kind)
        assert a.shape == (224, 224, 3) and a.dtype == np.uint8 and (a == b).all()
