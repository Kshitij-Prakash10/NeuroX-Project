"""Train the chosen V3 members on the whole training split.

    python -m src.final_v3 v3_convnext v3_b0

Same settings and epoch counts as in cross-validation. Validation and test
photos are not read.
"""
import argparse
import json
import time

import numpy as np

from src.cross_validate import fit_v3_efficientnet
from src.data import ROOT, SEED
from src.metrics import class_ids, training_images
from src.predict_v3 import FOLDER, save_compact


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("recipes", nargs="+")
    ap.add_argument("--seed", type=int, default=SEED)
    a = ap.parse_args()
    config = json.loads((ROOT / "configs" / "v3.json").read_text())
    y = class_ids(training_images()["label"])
    rows = np.arange(len(y))
    FOLDER.mkdir(parents=True, exist_ok=True)
    for r in a.recipes:
        start = time.time()
        if r == "v3_convnext":
            from src import convnext

            model, info = convnext.train(convnext.load_bank(), rows, y, a.seed)
            save_compact(model, FOLDER / f"{r}.npz")
        elif r.startswith("v3"):
            model, info = fit_v3_efficientnet("efficientnetv2" + r[-2:], rows, y, a.seed, config["efficientnet"], config["sampler"])
            model.save_weights(FOLDER / f"{r}.weights.h5")
        else:
            raise SystemExit(f"{r} already has a trained model in models/")
        (FOLDER / f"{r}.json").write_text(json.dumps({"recipe": r, "seed": a.seed, "images": len(y),
                                                      "seconds": round(time.time() - start), **info}, indent=1))
        print(r, "done", round(time.time() - start), "s", flush=True)


if __name__ == "__main__":
    main()
