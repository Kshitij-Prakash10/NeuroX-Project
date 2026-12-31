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


def main(rounds=5, repeats=6):
    """Models take turns, so a slow moment on the computer hits all of them."""
    jobs, rows = {}, {}
    for v, files in VERSIONS.items():
        nets = [keras.models.load_model(M / f, compile=False) for f in files]
        jobs[v, 1] = lambda nets=nets: [n.predict(X.astype(np.float32), verbose=0) for n in nets]
        rows[v, 1] = {"parameters": sum(n.count_params() for n in nets),
                      "files_mb": round(sum((M / f).stat().st_size for f in files) / 1e6, 1), "extra_download_mb": 0}
    # the full ImageNet file that Keras fetches once
    fetched = sum(f.stat().st_size for f in (Path.home() / ".keras" / "models").glob("convnext_base_notop*"))
    for light in (False, True):
        for views in (1, 4):
            c = ClassifierV3(light=light, tta=views)
            conv = any(r == "v3_convnext" for r, _, _ in c.members)
            key = ("V3 light" if light else "V3", views)
            jobs[key] = lambda c=c: c.predict(X)
            rows[key] = {"parameters": sum(m.count_params() for _, _, m in c.members) + (convnext_lower().count_params() if conv else 0),
                         "files_mb": round(sum((FOLDER / m["file"]).stat().st_size for m in c.config["light" if light else "main"]["members"]) / 1e6, 1),
                         "extra_download_mb": round(fetched / 1e6) if conv else 0}
    times = {k: [] for k in jobs}
    for i in range(rounds + 1):
        for k, fn in jobs.items():
            for _ in range(repeats):
                start = time.perf_counter()
                fn()
                if i:  # the first round is a warm-up
                    times[k].append((time.perf_counter() - start) * 1000)
    d = pd.DataFrame([{"model": k[0], "views": k[1], "median_ms": round(float(np.median(t)), 1),
                       "p90_ms": round(float(np.percentile(t, 90)), 1), **rows[k]} for k, t in times.items()])
    d = d.assign(cpu_threads=os.cpu_count(), processor=platform.processor() or platform.machine(), tensorflow=tf.__version__)
    d.to_csv(ROOT / "reports" / "v3" / "final" / "benchmark.csv", index=False)
    print(d.to_string())


if __name__ == "__main__":
    main()
