"""Download TrashNet and build the leakage-aware train/val/test split.

Run `python -m src.data` to regenerate data/splits.csv.
"""
import hashlib
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
IMAGES = RAW / "dataset-resized"
SPLITS = ROOT / "data" / "splits.csv"
URL = "https://raw.githubusercontent.com/garythung/trashnet/master/data/dataset-resized.zip"

CLASSES = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]
SEED = 42
TWIN_THRESHOLD = 0.90  # cosine similarity; chosen by looking at image pairs

# Byte-identical to a glass image but filed under another class. All three
# visibly show glass, so the glass copy is kept and these are removed.
MISLABELLED_DUPLICATES = {
    "metal/metal91.jpg": "glass/glass115.jpg",
    "plastic/plastic152.jpg": "glass/glass176.jpg",
    "plastic/plastic332.jpg": "glass/glass389.jpg",
}


def download():
    """Fetch and unpack the official resized images (about 43 MB) once."""
    if IMAGES.exists():
        return
    RAW.mkdir(parents=True, exist_ok=True)
    archive = RAW / "dataset-resized.zip"
    urllib.request.urlretrieve(URL, archive)
    with zipfile.ZipFile(archive) as z:
        z.extractall(RAW)


def list_images():
    """One row per original image: relative path, label and content hash."""
    download()
    rows = [
        {
            "path": f"{label}/{p.name}",
            "label": label,
            "md5": hashlib.md5(p.read_bytes()).hexdigest(),
        }
        for label in CLASSES
        for p in sorted((IMAGES / label).glob("*.jpg"))
    ]
    return pd.DataFrame(rows)


def twin_groups(features, threshold=TWIN_THRESHOLD):
    """Give images linked by high feature similarity the same group id."""
    unit = features / np.linalg.norm(features, axis=1, keepdims=True)
    parent = list(range(len(unit)))

    def find(i):
        while parent[i] != i:
            i = parent[i]
        return i

    for a, b in np.argwhere(np.triu(unit @ unit.T, 1) > threshold):
        ra, rb = find(a), find(b)
        parent[max(ra, rb)] = min(ra, rb)
    return np.array([find(i) for i in range(len(unit))])


def make_splits(df, features):
    """Stratified 70/15/15 split that never separates near-duplicates."""
    keep = ~df["path"].isin(MISLABELLED_DUPLICATES).to_numpy()
    out = df.loc[keep, ["path", "label"]].reset_index(drop=True)
    out["group"] = twin_groups(features[keep])
    out["split"] = "train"
    folds = StratifiedGroupKFold(n_splits=20, shuffle=True, random_state=SEED)
    for i, (_, idx) in enumerate(folds.split(out, out["label"], out["group"])):
        if i < 6:
            out.loc[idx, "split"] = "test" if i < 3 else "val"
    return out


def load_splits():
    download()
    return pd.read_csv(SPLITS)


if __name__ == "__main__":
    from src.features import mobilenet_features

    images = list_images()
    splits = make_splits(images, mobilenet_features(images["path"]))
    splits.to_csv(SPLITS, index=False)
    print(pd.crosstab(splits["label"], splits["split"], margins=True))
