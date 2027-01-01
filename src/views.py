"""Augmented views for V3. Every view is made from exactly one training photo.

Because a view never mixes photos, a cross-validation fold can use the views
of its own training photos without any leakage from the held-out ones.

Kinds: clean (0), moderate (A), environmental (B) and new surface (S). Surface
views exist only for photos that cut out cleanly, so the sampler draws them
per class to keep the surface from hinting at the class.
"""
import zlib

import numpy as np
from PIL import Image

from src import corruptions as c
from src.augment import crumple, stains
from src.backgrounds import clean_cutout, surface
from src.data import IMAGES, SEED

SIZE, WORK = 224, 320
KINDS = ["clean", "A0", "A1", "A2", "B0", "B1", "B2", "S0", "S1", "S2"]


def resize(im, size=SIZE):
    return np.asarray(Image.fromarray(im).resize((size, size), Image.BILINEAR))


def perspective(im, rng, amount=0.12):
    """Mild change of viewpoint: move the four corners a little."""
    n = im.shape[0]
    src = np.array([[0, 0], [n, 0], [n, n], [0, n]], float)
    dst = src + rng.uniform(-amount, amount, (4, 2)) * n
    rows, rhs = [], []
    for (x, y), (u, v) in zip(src, dst):
        rows += [[x, y, 1, 0, 0, 0, -u * x, -u * y], [0, 0, 0, x, y, 1, -v * x, -v * y]]
        rhs += [u, v]
    k = np.linalg.solve(np.array(rows), np.array(rhs))
    pad = n // 4
    big = Image.fromarray(np.pad(im, ((pad, pad), (pad, pad), (0, 0)), mode="reflect"))
    shift = np.array([[1, 0, pad], [0, 1, pad], [0, 0, 1.0]])
    h = shift @ np.append(k, 1).reshape(3, 3)
    return np.asarray(big.transform((n, n), Image.PERSPECTIVE, (h / h[2, 2]).ravel()[:8], Image.BILINEAR))


def geometry(im, rng, zoom=0.8):
    im = c.rotate(im, rng.uniform(0, 360))
    if rng.random() < 0.5:
        im = im[:, ::-1]
    side = int(len(im) * rng.uniform(zoom, 1))
    y, x = rng.integers(0, len(im) - side + 1, 2)
    return resize(im[y:y + side, x:x + side])


def light(im, rng, strength):
    im = c.exposure(im, np.exp(rng.uniform(-strength, strength * 0.7)))
    im = c.colour_cast(im, 1 + rng.uniform(-0.35, 0.12, 3) * strength)
    m = im.mean()
    return c._u8((im - m) * rng.uniform(1 - 0.35 * strength, 1 + 0.35 * strength) + m)


def make_view(path, kind):
    """The uint8 view, or None when a surface view is impossible."""
    im = np.asarray(Image.open(IMAGES / path).convert("RGB"))
    if kind == "clean":
        return resize(im)
    rng = np.random.default_rng([SEED, zlib.crc32(f"{path}|{kind}".encode())])
    if kind[0] == "S":
        m = c.item_mask(im)
        if not clean_cutout(im, m):
            return None
        m = resize((m * 255).astype(np.uint8), WORK)[..., None] / 255
        im = c._u8(resize(im, WORK) * m + surface(WORK, rng) * (1 - m))
        return light(geometry(im, rng), rng, 0.4)
    im = resize(im, WORK)
    if kind[0] == "A":
        return light(geometry(im, rng), rng, 0.4)
    if rng.random() < 0.6:
        im = perspective(im, rng)
    if rng.random() < 0.3:
        im = crumple(im, rng)
    if rng.random() < 0.3:
        im = stains(im, rng)
    im = light(geometry(im, rng, 0.72), rng, 0.9)
    if rng.random() < 0.3:
        im = c.half_shadow(im, rng.uniform(0.2, 0.6))
    if rng.random() < 0.35:
        im = c.blur(im, rng.uniform(0.5, 1.5))
    if rng.random() < 0.35:
        im = c.noise(im, rng.uniform(4, 18), rng)
    if rng.random() < 0.3:
        im = c.jpeg(im, int(rng.integers(20, 80)))
    return im
