"""Version 3 result figures, drawn from the saved result files only.

    python -m src.figures_v3      # writes reports/v3/figures/
"""
import json

import matplotlib
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

from src.calibration import risk_coverage
from src.data import CLASSES, ROOT
from src.metrics import class_ids, training_images

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

R = ROOT / "reports" / "v3"
OUT = R / "figures"
SHIFT = {"V1": 0.2, "V2": 0, "V3": -0.2}  # keeps equal scores visible
COLOUR = {"V1": "#2a78d6", "V2": "#eb6834", "V3": "#1baf7a"}
MARK = {"V1": "o", "V2": "s", "V3": "D"}
BLUES = LinearSegmentedColormap.from_list("b", ["#ffffff", "#cde2fb", "#6da7ec", "#256abf", "#0d366b"])
INK, SOFT, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams |= {"font.size": 9.5, "text.color": INK, "axes.labelcolor": SOFT, "xtick.color": SOFT, "ytick.color": INK,
                 "axes.edgecolor": "#cccccc", "axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 10.5,
                 "axes.titleweight": "bold", "axes.titlelocation": "left", "legend.frameon": False, "savefig.dpi": 200}


def save(fig, name):
    fig.savefig(OUT / f"{name}.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def cells(ax, M, text, low=0.0, high=1.0, cmap=BLUES):
    ax.pcolormesh(np.clip(M, low, high), cmap=cmap, vmin=low, vmax=high, edgecolors="white", linewidth=1.5)
    for (i, j), v in np.ndenumerate(M):
        ax.text(j + 0.5, i + 0.5, text(i, j), ha="center", va="center", fontsize=8.5,
                color="white" if (v - low) / (high - low) > 0.6 else INK)
    ax.invert_yaxis()
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)


def confusion(folder, name, title, versions=("V2", "V3")):
    fig, axes = plt.subplots(1, len(versions), figsize=(4.6 * len(versions), 3.9), squeeze=False)
    for ax, v in zip(axes[0], versions):
        d = pd.read_csv(R / folder / f"{name}_{v}.csv")
        C = pd.crosstab(d["label"], d["pred"]).reindex(index=CLASSES, columns=CLASSES, fill_value=0).to_numpy()
        N = C / C.sum(1, keepdims=True)
        cells(ax, N, lambda i, j: f"{C[i, j]}\n{N[i, j]:.0%}" if C[i, j] else "")
        ax.set_xticks(np.arange(6) + 0.5, CLASSES, rotation=30, ha="right")
        ax.set_yticks(np.arange(6) + 0.5, CLASSES)
        ax.set_xlabel("predicted")
        ax.set_title(f"{v}: {(d['label'] == d['pred']).mean():.1%} correct")
    axes[0][0].set_ylabel("true class")
    fig.suptitle(title, x=0.02, ha="left", fontsize=11)
    fig.tight_layout()
    save(fig, f"confusion_{name}")


def per_class(folder, name, title):
    d = pd.read_csv(R / folder / f"{name}_summary.csv").set_index("version")
    fig, axes = plt.subplots(1, 3, figsize=(9.6, 3.0), sharey=True)
    y = np.arange(6)[::-1]
    for ax, metric in zip(axes, ("precision", "recall", "f1")):
        M = d[[f"{c}_{metric}" for c in CLASSES]]
        ax.hlines(y, M.min(), M.max(), color="#d5d5d5", lw=2, zorder=1)
        for v in COLOUR:
            ax.scatter(M.loc[v], y + SHIFT[v], s=42, color=COLOUR[v], marker=MARK[v], label=v, edgecolor="white", linewidth=1, zorder=3)
        ax.set_title({"f1": "F1"}.get(metric, metric.capitalize()))
        ax.grid(axis="x", color=GRID)
        ax.set_axisbelow(True)
        ax.set_xlim(max(0, np.floor(d[[f"{c}_{m}" for c in CLASSES for m in ("precision", "recall", "f1")]].min().min() * 10) / 10 - 0.02), 1.02)
    axes[0].set_yticks(y, CLASSES)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper right", ncol=3)
    fig.suptitle(title, x=0.02, ha="left", fontsize=11)
    fig.tight_layout()
    save(fig, f"per_class_{name}")


def robustness():
    d = pd.read_csv(R / "robustness" / "conditions.csv")
    d["name"] = np.where(d["family"] == "clean", "unchanged (" + d["level"] + ")", d["family"] + ", " + d["level"])
    t = d.pivot_table(index="name", columns="version", values="macro_f1", sort=False)
    half = (len(t) + 1) // 2
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 5.6))
    for ax, part in zip(axes, (t[:half], t[half:])):
        cells(ax, part.to_numpy(), lambda i, j: f"{part.iloc[i, j]:.2f}", 0.45, 1.0)
        ax.set_yticks(np.arange(len(part)) + 0.5, part.index)
        ax.set_xticks(np.arange(3) + 0.5, part.columns)
        ax.xaxis.tick_top()
        ax.set_ylim(half, 0)
    fig.suptitle("Macro F1 on altered validation photos (darker is better)", x=0.02, ha="left", fontsize=11)
    fig.tight_layout()
    save(fig, "robustness_heatmap")

    m = d[(d["family"] != "clean") & ~d["level"].str.contains("control")].groupby(["family", "version"], sort=False)["macro_f1"].mean().unstack()
    m = m.sort_values("V3")
    fig, ax = plt.subplots(figsize=(7.2, 4.3))
    y = np.arange(len(m))
    ax.hlines(y, m.min(axis=1), m.max(axis=1), color="#d5d5d5", lw=2)
    for v in COLOUR:
        ax.scatter(m[v], y + SHIFT[v], s=48, color=COLOUR[v], marker=MARK[v], label=v, edgecolor="white", linewidth=1, zorder=3)
    ax.set_yticks(y, m.index)
    ax.grid(axis="x", color=GRID)
    ax.set_axisbelow(True)
    ax.set_xlabel("macro F1, average of the levels tested")
    ax.legend(ncol=3, loc="lower right", bbox_to_anchor=(1, 1))
    ax.set_title("Robustness by type of change")
    save(fig, "robustness_summary")


def confidence():
    y = class_ids(training_images()["label"])
    p = np.load(R / "calibration" / "oof_main.npy")
    raw = p ** json.loads((ROOT / "models" / "v3" / "config.json").read_text())["main"]["temperature"]
    raw /= raw.sum(1, keepdims=True)  # undo the temperature, to show the effect of calibration
    cut = json.loads((ROOT / "models" / "v3" / "config.json").read_text())["main"]["threshold"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(9.2, 3.6))
    a.plot([0.3, 1], [0.3, 1], color="#999999", lw=1, ls="--")
    for q, name, col, mk in ((raw, "before calibration", COLOUR["V2"], "s"), (p, "after calibration", COLOUR["V3"], "D")):
        conf, ok = q.max(1), q.argmax(1) == y
        k = np.minimum((conf * 10).astype(int), 9)
        use = [i for i in range(10) if (k == i).sum() >= 10]
        a.plot([conf[k == i].mean() for i in use], [ok[k == i].mean() for i in use], color=col, marker=mk, lw=2, ms=6, label=name)
    a.set(xlabel="stated confidence", ylabel="share really correct", title="Confidence before and after calibration")
    a.legend(loc="lower right")
    coverage, acc, _ = risk_coverage(y, p, p.max(1))
    n = coverage > 0.3
    b.plot(coverage[n], acc[n], color=COLOUR["V3"], lw=2)
    k = p.max(1) >= cut
    b.scatter([k.mean()], [(p[k].argmax(1) == y[k]).mean()], color=INK, zorder=3, s=36)
    b.annotate(f"cut-off {cut}: answers {k.mean():.0%},\n{(p[k].argmax(1) == y[k]).mean():.0%} of them right",
               (k.mean(), (p[k].argmax(1) == y[k]).mean()), (0.36, 0.9665), arrowprops={"arrowstyle": "-", "color": SOFT})
    b.set(xlabel="share of photos answered", ylabel="accuracy on answered photos", title="Answering less makes it more accurate")
    for ax in (a, b):
        ax.grid(color=GRID)
        ax.set_axisbelow(True)
    fig.tight_layout()
    save(fig, "calibration")


def candidates():
    d = pd.read_csv(R / "ensemble" / "candidates.csv").sort_values("crossfit_macro_f1")
    ci = np.array([json.loads(i) for i in d["interval"]])
    fig, ax = plt.subplots(figsize=(7.4, 4.1))
    y = np.arange(len(d))
    col = np.where(d["chosen"], COLOUR["V3"], "#8a8a8a")
    ax.hlines(y, ci[:, 0], ci[:, 1], color=col, lw=2)
    ax.scatter(d["crossfit_macro_f1"], y, color=col, s=40, zorder=3)
    for i, v in enumerate(d["crossfit_macro_f1"]):
        ax.text(ci[i, 1] + 0.001, i, f"{v:.3f}", va="center", fontsize=8.5)
    ax.set_yticks(y, [n.split(": ")[-1] + (" (chosen)" if c else "") for n, c in zip(d["candidate"], d["chosen"])])
    ax.set_xlabel("5-fold macro F1 on training photos, 95% interval")
    ax.grid(axis="x", color=GRID)
    ax.set_axisbelow(True)
    ax.set_title("Models and combinations compared")
    save(fig, "candidates")


def ablation():
    d = pd.read_csv(R / "ablations" / "ablation.csv").iloc[::-1]
    fig, ax = plt.subplots(figsize=(7.4, 4.4))
    y = np.arange(len(d))
    ax.barh(y, d["cv_macro_f1"], color=[COLOUR["V3"] if s == 13 else "#9ec5f4" for s in d["step"]], height=0.66)
    for i, v in enumerate(d["cv_macro_f1"]):
        ax.text(v + 0.008, i, f"{v:.3f}", va="center", fontsize=8.5)
    ax.set_yticks(y, d["experiment"])
    ax.set_xlim(0, 1.05)
    ax.set_xlabel("5-fold macro F1 on training photos")
    ax.set_title("What each step added")
    save(fig, "ablation")


def mistakes():
    """Every test photo that version 3 got wrong."""
    from PIL import Image

    from src.data import IMAGES

    d = pd.read_csv(R / "final" / "test_V3.csv").query("label != pred").sort_values(["label", "pred"])
    fig, axes = plt.subplots(-(-len(d) // 5), 5, figsize=(9.6, 1.95 * -(-len(d) // 5)))
    for ax in axes.flat:
        ax.axis("off")
    for ax, r in zip(axes.flat, d.itertuples()):
        ax.imshow(Image.open(IMAGES / r.path))
        ax.set_title(f"{r.label}, called {r.pred} ({r.confidence:.0%})", fontsize=7.6, fontweight="normal")
    fig.tight_layout()
    save(fig, "test_mistakes")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    confusion("final", "test", "TrashNet test split, 379 photos")
    per_class("final", "test", "TrashNet test split, by class")
    confusion("final", "val", "TrashNet validation split, 381 photos")
    robustness()
    confidence()
    mistakes()
    candidates()
    if (R / "ablations" / "ablation.csv").exists():
        ablation()
    if (R / "external" / "realwaste_summary.csv").exists():
        confusion("external", "realwaste", "RealWaste landfill photos, external check")
        per_class("external", "realwaste", "RealWaste landfill photos, by class")


if __name__ == "__main__":
    main()
