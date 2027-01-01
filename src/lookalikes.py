"""Stricter near-duplicate groups, found by the V3 audit.

    python -m src.lookalikes      # writes data/strict_groups.csv

The original split groups photos above 0.90 MobileNetV2 similarity. Between
0.80 and 0.90 there are still repeat photos of the same item in a new pose, so
some validation and test photos have a lookalike in training. The split is
kept for comparability; this file (a) gives V3 cross-validation stricter
groups and (b) marks photos for a strict score without lookalikes.
"""
import numpy as np
import pandas as pd

from src.data import ROOT, list_images, load_splits, twin_groups
from src.features import mobilenet_features

FILE = ROOT / "data" / "strict_groups.csv"
THRESHOLD = 0.80


def main():
    images, s = list_images(), load_splits()
    F = mobilenet_features(images["path"])[images["path"].isin(s["path"]).to_numpy()]
    group = np.empty(len(s), int)
    for label in s["label"].unique():  # only photos of the same class are linked
        i = np.flatnonzero(s["label"] == label)
        group[i] = i[twin_groups(F[i], THRESHOLD)]
    unit = F / np.linalg.norm(F, axis=1, keepdims=True)
    sim = unit @ unit.T * (s["label"].to_numpy()[:, None] == s["label"].to_numpy()[None])
    np.fill_diagonal(sim, 0)
    s["strict_group"] = group
    s["max_similarity_to_train"] = sim[:, (s["split"] == "train").to_numpy()].max(1).round(4)
    s["lookalike_in_train"] = (s["split"] != "train") & (s["max_similarity_to_train"] > THRESHOLD)
    s[["path", "split", "strict_group", "max_similarity_to_train", "lookalike_in_train"]].to_csv(FILE, index=False)
    print(s[s["split"] != "train"].groupby("split")["lookalike_in_train"].agg(["sum", "size"]))


if __name__ == "__main__":
    main()
