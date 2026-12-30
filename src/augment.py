"""Build a larger, class-balanced training set from the training photos only.

    python -m src.augment      # writes data/augmented/ and its index

Each class is topped up to PER_CLASS images. Originals are kept. Validation,
test and RealWaste photos are never read. Wood, concrete and grass surfaces
are left out so the background robustness test still uses unseen surfaces.
"""
from multiprocessing import Pool

import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage

from src import corruptions as c
from src.backgrounds import clean_cutout, surface
from src.data import CLASSES, IMAGES, ROOT, SEED, load_splits

OUT = ROOT / "data" / "augmented"
PER_CLASS = 1000
NEW_SURFACES = 250  # per class, equal so the surface is no clue to the class
SIZE = 224
WORK = 320  # working resolution before the final random crop


def load(path):
    return np.asarray(Image.open(IMAGES / path).convert("RGB"))


def cutout(path):
    im = load(path)
    m = c.item_mask(im)
    return path, (m * 255).astype(np.uint8) if clean_cutout(im, m) else None


def crumple(im, rng):
    """Smooth random warp, a rough stand-in for bent or crushed items."""
    h, w = im.shape[:2]
    s = rng.uniform(12, 30)
    dy, dx = (ndimage.gaussian_filter(rng.normal(size=(h, w)), s) for _ in range(2))
    a = rng.uniform(4, 12)
    yy, xx = np.mgrid[:h, :w]
    at = [yy + a * dy / np.abs(dy).max(), xx + a * dx / np.abs(dx).max()]
    return np.stack([ndimage.map_coordinates(im[..., k], at, order=1, mode="reflect") for k in range(3)], -1)


def stains(im, rng):
    """Uneven dirty patches, like a used sorting surface."""
    n = ndimage.gaussian_filter(rng.normal(size=im.shape[:2]), rng.uniform(4, 25))
    n = np.clip(n / n.std() - 0.3, 0, 2)[..., None] * rng.uniform(0.05, 0.2)
    return c._u8(im * (1 - n) + np.array([95, 80, 60]) * n)


def variant(im, mask, rng):
    im = np.asarray(Image.fromarray(im).resize((WORK, WORK), Image.BILINEAR))
    if mask is not None:
        m = np.asarray(Image.fromarray(mask).resize((WORK, WORK), Image.BILINEAR))[..., None] / 255
        im = c._u8(im * m + surface(WORK, rng) * (1 - m))
    if rng.random() < 0.3:
        im = crumple(im, rng)
    if rng.random() < 0.3:
        im = stains(im, rng)
    im = c.rotate(im, rng.uniform(0, 360))
    if rng.random() < 0.5:
        im = im[:, ::-1]
    side = int(WORK * rng.uniform(0.72, 1.0))
    y, x = rng.integers(0, WORK - side + 1, 2)
    im = np.asarray(Image.fromarray(im[y:y + side, x:x + side]).resize((SIZE, SIZE), Image.BILINEAR))
    if rng.random() < 0.6:
        im = c.exposure(im, np.exp(rng.uniform(np.log(0.35), np.log(1.8))))
    if rng.random() < 0.6:
        im = c.colour_cast(im, rng.uniform(0.75, 1.1, 3))
    if rng.random() < 0.2:
        im = c.half_shadow(im, rng.uniform(0.2, 0.6))
    if rng.random() < 0.25:
        im = c.blur(im, rng.uniform(0.5, 1.5))
    if rng.random() < 0.25:
        im = c.noise(im, rng.uniform(4, 18), rng)
    return im


def make(job):
    out, name, path, mask, seed = job
    im = load(path)
    if seed is None:
        im = np.asarray(Image.fromarray(im).resize((SIZE, SIZE), Image.BILINEAR))
    else:
        im = variant(im, mask, np.random.default_rng([SEED, seed]))
    Image.fromarray(im).save(out / name, quality=95)


def expand(train, out):
    """Expand `train` (columns path, label) into the folder `out`; return the index.

    Everything, cut-outs included, comes from the rows passed in, so a
    cross-validation fold can be expanded without touching its held-out photos.
    """
    out.mkdir(parents=True, exist_ok=True)
    jobs, rows, rng, k = [], [], np.random.default_rng(SEED), 0
    with Pool() as pool:
        masks = {p: m for p, m in pool.imap_unordered(cutout, train["path"], 16) if m is not None}
        for label in CLASSES:
            paths = train.loc[train["label"] == label, "path"].tolist()
            usable = [p for p in paths if p in masks]
            for i in range(PER_CLASS):
                original = i < len(paths)
                swap = i >= PER_CLASS - NEW_SURFACES
                src = paths[i] if original else rng.choice(usable) if swap else paths[i % len(paths)]
                name = f"{label}_{i:04d}.jpg"
                jobs.append((out, name, src, masks[src] if swap else None, None if original else k))
                rows.append((name, label, src, "original" if original else "new surface" if swap else "variant"))
                k += 1
        list(pool.imap_unordered(make, jobs, 16))
    return pd.DataFrame(rows, columns=["file", "label", "source", "kind"])


def main():
    index = expand(load_splits().query("split == 'train'"), OUT)
    index.to_csv(ROOT / "data" / "augmented_index.csv", index=False)
    print(pd.crosstab(index["label"], index["kind"], margins=True))


if __name__ == "__main__":
    main()
