"""Size and single-photo CPU speed of every version.

    python -m src.benchmark       # writes reports/v3/final/benchmark.csv

Times one resized photo at a time, after a warm-up, on an otherwise idle computer.
"""
import os
import platform
import time
from pathlib import Path

import keras
import numpy as np
import pandas as pd
import tensorflow as tf

from src.data import ROOT
from src.evaluate_v3 import M, VERSIONS
from src.members import convnext_lower
from src.predict_v3 import FOLDER, ClassifierV3

X = np.random.default_rng(0).integers(0, 255, (1, 224, 224, 3), np.uint8)


def timed(fn, n=20):
    for _ in range(3):
        fn()
    t = []
    for _ in range(n):
        start = time.perf_counter()
        fn()
        t.append((time.perf_counter() - start) * 1000)
    return round(float(np.median(t)), 1), round(float(np.percentile(t, 90)), 1)


def main():
    rows = []
    for v, files in VERSIONS.items():
        nets = [keras.models.load_model(M / f, compile=False) for f in files]
        mid, high = timed(lambda: [n.predict(X.astype(np.float32), verbose=0) for n in nets])
        rows.append({"model": v, "views": 1, "median_ms": mid, "p90_ms": high, "parameters": sum(n.count_params() for n in nets),
                     "files_mb": round(sum((M / f).stat().st_size for f in files) / 1e6, 1), "extra_download_mb": 0})
    for light in (False, True):
        for views in (1, 4):
            c = ClassifierV3(light=light, tta=views)
            mid, high = timed(lambda: c.predict(X))
            conv = any(r == "v3_convnext" for r, _, _ in c.members)
            frozen = convnext_lower().count_params() if conv else 0
            part = c.config["light" if light else "main"]["members"]
            rows.append({"model": "V3 light" if light else "V3", "views": views, "median_ms": mid, "p90_ms": high,
                         "parameters": sum(m.count_params() for _, _, m in c.members) + frozen,
                         "files_mb": round(sum((FOLDER / m["file"]).stat().st_size for m in part) / 1e6, 1),
                         # the full ImageNet file that Keras fetches once
                         "extra_download_mb": round(sum(f.stat().st_size for f in (
                             Path(keras.config.keras_home()) / "models").glob("convnext_base_notop*")) / 1e6) if conv else 0})
    d = pd.DataFrame(rows).assign(cpu_threads=os.cpu_count(), processor=platform.processor() or platform.machine(), tensorflow=tf.__version__)
    d.to_csv(ROOT / "reports" / "v3" / "final" / "benchmark.csv", index=False)
    print(d.to_string())


if __name__ == "__main__":
    main()
