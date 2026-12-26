"""Check both frozen models on RealWaste, a separate landfill photo set.

    git clone https://github.com/sam-single/realwaste data/raw/external/realwaste
    python -m src.external

Evaluation only: nothing is trained or tuned on RealWaste, and TrashNet
remains the official evaluation data. RealWaste is CC BY-NC-SA 4.0
(Single, Iranmanesh and Raad, 2023), so its photos are not committed.
"""
import numpy as np
import pandas as pd
from PIL import Image

from src.baseline import score
from src.data import CLASSES, ROOT
from src.predict import MODEL, Classifier, prepare

PHOTOS = ROOT / "data" / "raw" / "external" / "realwaste" / "RealWaste"
OUT = ROOT / "reports" / "external"
# Food, textiles and vegetation have no TrashNet equivalent and are left out.
FOLDERS = {"Cardboard": "cardboard", "Glass": "glass", "Metal": "metal",
           "Paper": "paper", "Plastic": "plastic", "Miscellaneous Trash": "trash"}
MODELS = {"main": MODEL, "backgrounds": ROOT / "models" / "waste_classifier_backgrounds.keras"}


def main():
    files = [(p, label) for folder, label in FOLDERS.items() for p in sorted((PHOTOS / folder).glob("*.jpg"))]
    X = np.stack([prepare(Image.open(p)) for p, _ in files]).astype(np.uint8)
    base = pd.DataFrame({"path": [f"{p.parent.name}/{p.name}" for p, _ in files], "label": [l for _, l in files]})
    OUT.mkdir(parents=True, exist_ok=True)
    rows = {}
    for name, path in MODELS.items():
        clf = Classifier(path)
        probs = clf.model.predict(X, batch_size=64, verbose=0)
        d = base.assign(pred=np.array(CLASSES)[probs.argmax(1)], confidence=probs.max(1).round(4))
        ok, sure = d["label"] == d["pred"], d["confidence"] >= clf.threshold
        rows[name] = {"n": len(d), **score(d["label"], d["pred"]),
                      "answered": sure.mean(), "accuracy_when_answered": ok[sure].mean()}
        d.to_csv(OUT / f"realwaste_{name}.csv", index=False)
    table = pd.DataFrame(rows).T.round(3)
    table.to_csv(OUT / "realwaste_results.csv", index_label="model")
    print(table.to_string())


if __name__ == "__main__":
    main()
