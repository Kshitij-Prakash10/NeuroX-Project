"""Choose which photo and which view each training step sees."""
import numpy as np

from src.bank import available
from src.data import CLASSES
from src.views import KINDS

STREAMS = {s: [k for k in KINDS if k == s or (s != "clean" and k.startswith(s))] for s in ("clean", "A", "B", "S")}


def surface_ok():
    return {k: available(k) for k in STREAMS["S"]}


class Sampler:
    """One epoch is len(rows) draws.

    `balance` sets how class shares are flattened: 0 keeps the natural shares,
    1 gives every class the same share. Photos within a class are used in
    turn, so none is repeated more than the others. The view stream is drawn
    independently of the class, so a new surface is no clue to the class.
    """

    def __init__(self, rows, y, cfg, rng):
        self.rng, self.cfg = rng, cfg
        self.members = [rows[y[rows] == c] for c in range(len(CLASSES))]
        ok = surface_ok()["S0"] if cfg["S"] else None
        self.surface = [m[ok[m]] if ok is not None else m for m in self.members]
        n = np.array([len(m) for m in self.members], float)
        share = n ** (1 - cfg["balance"])
        self.quota = np.maximum(1, np.round(share / share.sum() * len(rows))).astype(int)
        self.queue = [[] for _ in CLASSES]

    def _next(self, c):
        if not self.queue[c]:
            self.queue[c] = list(self.rng.permutation(self.members[c]))
        return self.queue[c].pop()

    def epoch(self):
        names = list(STREAMS)
        p = np.array([self.cfg[s] for s in names], float)
        out = []
        for c, q in enumerate(self.quota):
            for s in self.rng.choice(names, q, p=p / p.sum()):
                i = self.rng.choice(self.surface[c]) if s == "S" else self._next(c)
                out.append((int(i), KINDS.index(self.rng.choice(STREAMS[s]))))
        return self.rng.permutation(np.array(out))


def mix(x, y, kind, rng, alpha=0.2):
    """MixUp or CutMix on a batch (on images, or on cached feature maps)."""
    if kind == "none" or rng.random() < 0.5:
        return x, y
    o = rng.permutation(len(x))
    lam = rng.beta(alpha, alpha) if kind == "mixup" else rng.beta(1, 1)
    if kind == "mixup":
        return (x * lam + x[o] * (1 - lam)).astype(np.float32), y * lam + y[o] * (1 - lam)
    n = x.shape[1]
    s = int(round(n * np.sqrt(1 - lam)))
    r, c = rng.integers(0, n - s + 1, 2)
    x = x.copy()
    x[:, r:r + s, c:c + s] = x[o][:, r:r + s, c:c + s]
    lam = 1 - (s / n) ** 2
    return x, y * lam + y[o] * (1 - lam)
