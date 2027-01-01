"""Temperature scaling, calibration error and the "unsure" rule."""
import numpy as np
from scipy.optimize import minimize_scalar


def temper(p, t):
    q = np.clip(p, 1e-7, 1) ** (1 / t)
    return q / q.sum(1, keepdims=True)


def nll(y, p):
    return float(-np.log(np.clip(p[np.arange(len(y)), y], 1e-7, 1)).mean())


def fit_temperature(y, p):
    return float(minimize_scalar(lambda t: nll(y, temper(p, t)), bounds=(0.2, 5), method="bounded").x)


def brier(y, p):
    return float(((p - np.eye(p.shape[1])[y]) ** 2).sum(1).mean())


def ece(y, p, bins=10):
    """Expected calibration error with equal-width confidence bins."""
    conf, ok = p.max(1), p.argmax(1) == y
    b = np.minimum((conf * bins).astype(int), bins - 1)
    return float(sum((b == i).mean() * abs(ok[b == i].mean() - conf[b == i].mean()) for i in range(bins) if (b == i).any()))


def certainty(p, kind="confidence", members=None):
    """Higher means more certain."""
    if kind == "confidence":
        return p.max(1)
    if kind == "margin":
        s = np.sort(p, 1)
        return s[:, -1] - s[:, -2]
    if kind == "entropy":
        return 1 + (p * np.log(np.clip(p, 1e-9, 1))).sum(1) / np.log(p.shape[1])
    if kind == "agreement":  # minus the mean distance of members from their average
        return 1 - np.abs(members - members.mean(0)).sum(-1).mean(0)
    raise ValueError(kind)


def risk_coverage(y, p, score):
    """Coverage, selective accuracy, and the area under the risk curve (lower is better)."""
    ok = (p.argmax(1) == y)[np.argsort(-score, kind="stable")]
    n = np.arange(1, len(y) + 1)
    acc = np.cumsum(ok) / n
    return n / len(y), acc, float((1 - acc).mean())


def choose_threshold(y, p, target):
    """Lowest confidence cut-off at which answered photos reach `target` accuracy."""
    conf, ok = p.max(1), p.argmax(1) == y
    for t in np.arange(0.2, 1.0, 0.01).round(2):
        if (conf >= t).any() and ok[conf >= t].mean() >= target:
            return float(t)
    return 1.0
