"""Score a frozen model once on the test split. Refuses to run twice.

    python -m src.final_test        # version 1
    python -m src.final_test --v2   # version 2, chosen without using the test split
"""
import json
import sys

import numpy as np
import pandas as pd
from PIL import Image

from src.baseline import score
from src.data import CLASSES, IMAGES, ROOT, load_splits
from src.predict import Classifier, ClassifierV2, prepare

V2 = "--v2" in sys.argv
OUT = ROOT / "reports" / f"test_predictions{'_v2' if V2 else ''}.csv"
RESULTS = ROOT / "reports" / f"test_results{'_v2' if V2 else ''}.json"


def main():
    if OUT.exists():
        raise SystemExit(f"The test split has already been scored; see {RESULTS.name}")
    s = load_splits()
    test = s[s["split"] == "test"].reset_index(drop=True)
    clf = ClassifierV2() if V2 else Classifier()
    probs, _ = clf.predict([prepare(Image.open(IMAGES / p)) for p in test["path"]])
    pred = np.array(CLASSES)[probs.argmax(1)]
    sure = probs.max(1) >= clf.threshold
    ok = pred == test["label"].to_numpy()
    out = {"n": len(test), **{k: round(float(v), 4) for k, v in score(test["label"], pred).items()},
           "threshold": clf.threshold, "answered": round(float(sure.mean()), 4),
           "accuracy_when_answered": round(float(ok[sure].mean()), 4)}
    test[["path", "label"]].assign(pred=pred, decision=np.where(sure, pred, "unsure"),
                                   **{c: probs[:, i].round(5) for i, c in enumerate(CLASSES)}).to_csv(OUT, index=False)
    RESULTS.write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
