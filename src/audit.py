"""Data audit: integrity, duplicates, leakage and image statistics.

    python -m src.audit     # writes reports/v3/eda/
"""
import json

import matplotlib
import numpy as np
import pandas as pd
from PIL import Image

from src.data import CLASSES, IMAGES, MISLABELLED_DUPLICATES, ROOT, TWIN_THRESHOLD, list_images, load_splits

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from scipy import ndimage  # noqa: E402

OUT = ROOT / "reports" / "v3" / "eda"
BLUE = "#1f5f7f"


def dhash(im, n=8):
    """64-bit difference hash: robust to small changes in size and brightness."""
    g = np.asarray(im.convert("L").resize((n + 1, n), Image.LANCZOS), int)
    return (g[:, 1:] > g[:, :-1]).ravel()


def measure(path):
    with Image.open(IMAGES / path) as im:
        im.load()
        size, mode, h, rgb = im.size, im.mode, dhash(im), np.asarray(im.convert("RGB").resize((256, 192)), float)
    grey = rgb.mean(-1)
    edge = np.concatenate([rgb[:12].reshape(-1, 3), rgb[-12:].reshape(-1, 3), rgb[:, :12].reshape(-1, 3), rgb[:, -12:].reshape(-1, 3)])
    top, low = rgb.max(-1), rgb.min(-1)
    return h, {"width": size[0], "height": size[1], "mode": mode, "brightness": grey.mean(), "contrast": grey.std(),
               "saturation": ((top - low) / np.maximum(top, 1)).mean(), "sharpness": ndimage.laplace(grey).var(),
               "border_r": np.median(edge[:, 0]), "border_g": np.median(edge[:, 1]), "border_b": np.median(edge[:, 2])}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    images, splits = list_images(), load_splits()
    hashes, stats, bad = [], [], []
    for p in images["path"]:
        try:
            h, s = measure(p)
        except OSError:
            bad.append(p)
            h, s = np.zeros(64, bool), {}
        hashes.append(h)
        stats.append(s)
    d = pd.concat([images, pd.DataFrame(stats)], axis=1).merge(splits[["path", "split", "group"]], on="path", how="left")
    d["split"] = d["split"].fillna("removed")

    H = np.array(hashes).astype(np.int16)
    dist = H @ (1 - H.T) + (1 - H) @ H.T
    a, b = np.where(np.triu(dist <= 4, 1))
    pairs = pd.DataFrame({"a": d["path"].to_numpy()[a], "b": d["path"].to_numpy()[b], "distance": dist[a, b],
                          "split_a": d["split"].to_numpy()[a], "split_b": d["split"].to_numpy()[b],
                          "group_a": d["group"].to_numpy()[a], "group_b": d["group"].to_numpy()[b]})
    kept = pairs[(pairs["split_a"] != "removed") & (pairs["split_b"] != "removed")]
    cross = kept[kept["split_a"] != kept["split_b"]]
    pairs.to_csv(OUT / "perceptual_hash_pairs.csv", index=False)
    d.drop(columns="md5").round(2).to_csv(OUT / "image_statistics.csv", index=False)

    expanded = pd.read_csv(ROOT / "data" / "augmented_index.csv")
    reuse = expanded.groupby(["label", "source"]).size()
    train = set(splits.loc[splits["split"] == "train", "path"])
    exact = images[images.duplicated("md5", keep=False)]
    report = {
        "images": len(images), "unreadable": bad,
        "sizes": d.groupby(["width", "height"]).size().rename(lambda x: x).pipe(lambda s: {f"{w}x{h}": int(n) for (w, h), n in s.items()}),
        "exact_duplicate_groups": int(exact["md5"].nunique()),
        "exact_duplicates_with_conflicting_labels": int((exact.groupby("md5")["label"].nunique() > 1).sum()),
        "removed": sorted(MISLABELLED_DUPLICATES), "usable_images": len(splits),
        "class_counts": {c: int(n) for c, n in splits["label"].value_counts().reindex(CLASSES).items()},
        "split_counts": pd.crosstab(splits["split"], splits["label"]).to_dict("index"),
        "embedding_twin_threshold": TWIN_THRESHOLD,
        "groups_spanning_splits": int((splits.groupby("group")["split"].nunique() > 1).sum()),
        "paths_in_several_splits": int(splits["path"].duplicated().sum()),
        "perceptual_hash_pairs_within_4_bits": len(kept),
        "perceptual_hash_pairs_across_splits": len(cross),
        "v2_expansion_sources_outside_training": len(set(expanded["source"]) - train),
        "v2_expansion_copies_per_photo": {c: {"mean": round(float(reuse[c].mean()), 1), "max": int(reuse[c].max())} for c in CLASSES},
    }
    (OUT / "data_integrity.json").write_text(json.dumps(report, indent=1))

    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "font.size": 10})
    t = d[d["split"] == "train"]
    fig, ax = plt.subplots(2, 3, figsize=(12, 6.4))
    n = splits["label"].value_counts().reindex(CLASSES)
    bars = ax[0, 0].bar(CLASSES, n, color=BLUE)
    ax[0, 0].bar_label(bars)
    ax[0, 0].set_title("Images per class (all splits)")
    for x, (col, title) in zip(ax.flat[1:], {"brightness": "Brightness", "contrast": "Contrast", "saturation": "Colour saturation",
                                             "sharpness": "Sharpness (log scale)"}.items()):
        x.boxplot([t.loc[t["label"] == c, col] for c in CLASSES], tick_labels=CLASSES, showfliers=False,
                  medianprops={"color": "#b5482f"})
        x.set_title(title + ", training images")
    ax[1, 1].set_yscale("log")
    cols = t[["border_r", "border_g", "border_b"]].to_numpy()
    ax[1, 2].scatter(cols[:, 0] - cols[:, 2], cols.mean(1), c=np.clip(cols / 255, 0, 1), s=9)
    ax[1, 2].set(title="Background colour, training images", xlabel="red minus blue (cool to warm)", ylabel="brightness")
    for x in ax.flat[:5]:
        x.tick_params(axis="x", rotation=30)
    plt.tight_layout()
    plt.savefig(OUT / "eda_overview.png", dpi=170)
    plt.close()

    fig, ax = plt.subplots(figsize=(7, 3.4))
    ax.boxplot([reuse[c] for c in CLASSES], tick_labels=CLASSES, medianprops={"color": "#b5482f"})
    ax.set(title="Version 2: copies made from each training photo", ylabel="copies in the 6,000-image set")
    plt.tight_layout()
    plt.savefig(OUT / "v2_source_reuse.png", dpi=170)
    plt.close()

    if len(cross):
        q = cross.sort_values("distance").head(12)
        fig, ax = plt.subplots(4, 6, figsize=(12, 7), squeeze=False)
        for x in ax.flat:
            x.axis("off")
        for k, r in enumerate(q.itertuples()):
            for j, (p, s) in enumerate(((r.a, r.split_a), (r.b, r.split_b))):
                x = ax[k // 3, (k % 3) * 2 + j]
                x.imshow(Image.open(IMAGES / p))
                x.set_title(f"{p.split('/')[1][:-4]} ({s})", fontsize=8)
        plt.tight_layout()
        plt.savefig(OUT / "hash_pairs_across_splits.png", dpi=110)
        plt.close()
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
