"""Background-swap augmentation for training images.

The surfaces here are deliberately different from the wood, concrete and grass
in src/corruptions.py, which are kept for testing only.

Pale or transparent items often cut out badly, and that varies by class. If
only easy classes got new backgrounds, "textured surface" would become a hint
about the class. So every image has the same chance of being replaced by a
cut-out of the *same class* on a random surface.
"""
import numpy as np
from PIL import Image
from scipy import ndimage
from scipy.spatial import ConvexHull, QhullError

from src.corruptions import item_mask
from src.data import IMAGES

SWAP_RATE = 0.4


def clean_cutout(im, mask):
    """Keep compact masks that leave little detail behind outside the item.

    Thresholds were set against the hand-checked validation cut-outs, where
    about 90% of the images they accept had been judged clean.
    """
    m = np.asarray(Image.fromarray((mask * 255).astype(np.uint8)).resize((128, 96))) > 127
    if not 0.04 < m.mean() < 0.75:
        return False
    border = np.concatenate([m[1], m[-2], m[:, 1], m[:, -2]]).mean()
    pts = np.argwhere(m)
    try:
        solidity = len(pts) / ConvexHull(pts).volume
    except QhullError:
        return False
    grey = np.asarray(Image.fromarray(im).convert("L").resize((128, 96)), float)
    outside = ndimage.gaussian_gradient_magnitude(grey, 1)[~ndimage.binary_dilation(m, iterations=5)]
    return bool(solidity > 0.93 and border < 0.4 and outside.size > 50
                and np.percentile(outside, 97) < 5)


def surface(size, rng):
    """A random training surface: plain, gradient, tiles, stripes, blobs or weave."""
    yy, xx = np.mgrid[:size, :size]
    a, b = rng.uniform(20, 235, 3), rng.uniform(20, 235, 3)
    kind = rng.integers(7)
    if kind == 0:  # pale, like the original photos, so pasting itself is no clue
        return np.full((size, size, 3), rng.uniform(165, 215) + rng.uniform(-10, 10, 3))
    if kind == 1:
        return np.full((size, size, 3), a)
    t = rng.uniform(0, np.pi)
    u, v = xx * np.cos(t) + yy * np.sin(t), -xx * np.sin(t) + yy * np.cos(t)
    if kind == 2:
        w = (u - u.min()) / np.ptp(u)
    elif kind == 3:  # tiles with grout lines
        s = rng.uniform(25, 80)
        w = ((u % s < s * 0.07) | (v % s < s * 0.07)).astype(float)
    elif kind == 4:  # checked cloth
        s = rng.uniform(15, 60)
        w = 0.5 * (u % s < s / 2) + 0.5 * (v % s < s / 2)
    elif kind == 5:  # large irregular blobs of two or more shades
        n = ndimage.gaussian_filter(rng.normal(size=(size, size)), rng.uniform(8, 20))
        w = np.digitize(n / n.std(), [-0.7, 0.2, 0.9]) / 3
    else:  # basket weave
        s = rng.uniform(10, 24)
        w = np.where((u // s + v // s) % 2 == 0, np.sin(u % s / s * np.pi), np.sin(v % s / s * np.pi))
    return a + (b - a) * w[..., None]


class BackgroundSwapper:
    def __init__(self, paths, y, X):
        """X holds the resized uint8 training images matching `paths`."""
        self.X, self.y, size = X, np.asarray(y), X.shape[1]
        self.masks = {}
        for i, p in enumerate(paths):
            im = np.asarray(Image.open(IMAGES / p).convert("RGB"))
            m = item_mask(im)
            if clean_cutout(im, m):
                m = Image.fromarray((m * 255).astype(np.uint8)).resize((size, size), Image.BILINEAR)
                self.masks[i] = np.asarray(m)
        self.pool = {c: [i for i in self.masks if self.y[i] == c] for c in np.unique(self.y)}

    def epoch(self, rng):
        """A fresh copy of the images with SWAP_RATE of them replaced."""
        out = self.X.copy()
        for i in np.flatnonzero(rng.random(len(out)) < SWAP_RATE):
            j = rng.choice(self.pool[self.y[i]])
            m = self.masks[j][..., None] / 255.0
            bg = surface(out.shape[1], rng) + rng.normal(0, rng.uniform(0, 6), out.shape[1:])
            out[i] = np.clip(self.X[j] * m + bg * (1 - m), 0, 255).astype(np.uint8)
        return out
