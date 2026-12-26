"""Synthetic photo conditions for robustness tests.

Each function takes and returns a uint8 RGB array. Settings are fixed by hand
to look like plausible phone photos, not tuned to any model's score.
"""
import io

import numpy as np
from PIL import Image, ImageFilter
from scipy import ndimage


def _u8(x):
    return np.clip(np.rint(x), 0, 255).astype(np.uint8)


def exposure(im, gain):
    """Under- or over-exposure applied in linear light."""
    return _u8(255 * np.clip((im / 255.0) ** 2.2 * gain, 0, 1) ** (1 / 2.2))


def colour_cast(im, gains):
    return _u8(im * np.array(gains))


def half_shadow(im, darkness):
    """A soft-edged shadow over the right-hand side."""
    ramp = 1 / (1 + np.exp(-(np.linspace(0, 1, im.shape[1]) - 0.5) * 25))
    return _u8(im * (1 - darkness * ramp)[None, :, None])


def blur(im, radius):
    return np.asarray(Image.fromarray(im).filter(ImageFilter.GaussianBlur(radius)))


def noise(im, sigma, rng):
    return _u8(im + rng.normal(0, sigma, im.shape))


def jpeg(im, quality):
    buf = io.BytesIO()
    Image.fromarray(im).save(buf, "JPEG", quality=quality)
    return np.asarray(Image.open(buf).convert("RGB"))


def rotate(im, degrees):
    """Rotate the camera; edges are filled by reflection, not black corners."""
    if degrees % 90 == 0:
        return np.rot90(im, degrees // 90).copy()
    h, w = im.shape[:2]
    pad = max(h, w) // 2
    big = Image.fromarray(np.pad(im, ((pad, pad), (pad, pad), (0, 0)), mode="reflect"))
    big = big.rotate(degrees, Image.BICUBIC)
    return np.asarray(big.crop((pad, pad, pad + w, pad + h)))


def item_mask(im):
    """Rough foreground mask: pixels unlike a smooth fit to the image border."""
    small = np.asarray(Image.fromarray(im).resize((128, 96)), float)
    yy, xx = np.mgrid[-1:1:96j, -1:1:128j]
    A = np.stack([np.ones_like(xx), xx, yy, xx * yy, xx**2, yy**2], -1).reshape(-1, 6)
    chroma = small - small.mean(-1, keepdims=True)
    feat = np.concatenate([small.mean(-1, keepdims=True) * 0.6, chroma * 2], -1).reshape(-1, 4)
    edge = np.zeros((96, 128), bool)
    edge[:8], edge[-8:], edge[:, :8], edge[:, -8:] = True, True, True, True
    use = edge.ravel()
    for _ in range(4):  # drop border pixels that belong to the item
        coef = np.linalg.lstsq(A[use], feat[use], rcond=None)[0]
        dist = np.linalg.norm(feat - A @ coef, axis=1)
        use = edge.ravel() & (dist < max(12, 1.5 * np.median(dist[use])))
    mask = ndimage.binary_closing((dist > 22).reshape(96, 128), iterations=3)
    mask = ndimage.binary_opening(ndimage.binary_fill_holes(mask), iterations=1)
    lab, n = ndimage.label(mask)
    if n > 1:
        size = ndimage.sum(mask, lab, range(1, n + 1))
        mask = np.isin(lab, 1 + np.flatnonzero(size > 0.1 * size.max()))
    big = Image.fromarray((mask * 255).astype(np.uint8)).resize(im.shape[1::-1], Image.BILINEAR)
    return np.asarray(big.filter(ImageFilter.GaussianBlur(2)), float) / 255


def texture(kind, shape, rng):
    h, w = shape
    if kind == "plain (control)":  # similar to the original photos
        return np.full((h, w, 3), [190.0, 185.0, 178.0])
    if kind == "wood":
        grain = ndimage.gaussian_filter(rng.normal(size=(h, w)), (1.2, 45))
        grain = grain / grain.std()
        return np.array([150, 105, 65]) + grain[..., None] * np.array([17, 14, 10])
    if kind == "concrete":
        n = sum(ndimage.gaussian_filter(rng.normal(size=(h, w)), s) * s for s in (1, 4, 16))
        return 125 + (n / n.std())[..., None] * 16 * np.ones(3)
    n = np.stack([ndimage.gaussian_filter(rng.normal(size=(h, w)), 3) for _ in range(2)], -1)
    n = n / n.std()
    return np.array([75, 110, 50]) + n[..., :1] * np.array([22, 25, 16]) + n[..., 1:] * np.array([10, 14, 6])


def background(im, kind, rng):
    """Paste the item onto a synthetic surface. Rough for transparent items."""
    m = item_mask(im)[..., None]
    return _u8(im * m + texture(kind, im.shape[:2], rng) * (1 - m))


# (family, level) -> function(image, rng)
CONDITIONS = {
    ("dark", "mild"): lambda im, r: exposure(im, 0.4),
    ("dark", "strong"): lambda im, r: exposure(im, 0.12),
    ("overexposed", "mild"): lambda im, r: exposure(im, 1.7),
    ("overexposed", "strong"): lambda im, r: exposure(im, 3.0),
    ("warm light", "mild"): lambda im, r: colour_cast(im, (1.0, 0.88, 0.68)),
    ("warm light", "strong"): lambda im, r: colour_cast(im, (1.0, 0.75, 0.42)),
    ("half shadow", "mild"): lambda im, r: half_shadow(im, 0.4),
    ("half shadow", "strong"): lambda im, r: half_shadow(im, 0.7),
    ("blur", "mild"): lambda im, r: blur(im, 2.5),
    ("blur", "strong"): lambda im, r: blur(im, 6),
    ("noise", "mild"): lambda im, r: noise(im, 20, r),
    ("noise", "strong"): lambda im, r: noise(im, 50, r),
    ("jpeg", "mild"): lambda im, r: jpeg(im, 25),
    ("jpeg", "strong"): lambda im, r: jpeg(im, 8),
    ("rotation", "45 deg"): lambda im, r: rotate(im, 45),
    ("rotation", "90 deg"): lambda im, r: rotate(im, 90),
    ("rotation", "180 deg"): lambda im, r: rotate(im, 180),
    ("background", "plain (control)"): lambda im, r: background(im, "plain (control)", r),
    ("background", "wood"): lambda im, r: background(im, "wood", r),
    ("background", "concrete"): lambda im, r: background(im, "concrete", r),
    ("background", "grass"): lambda im, r: background(im, "grass", r),
}
