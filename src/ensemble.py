"""Choose the V3 model from out-of-fold (OOF) predictions on training photos.

    python -m src.ensemble

Rule, written before any V3 cross-validation result existed:
1. Every candidate is scored by pooled OOF macro F1. Ensemble weights are
   cross-fitted: weights used on one fold are chosen on the other four.
2. The highest score wins. If a candidate with fewer members is within 0.003
   of it, the one with fewer members is taken.
Validation, test and RealWaste play no part.

ConvNeXt settings: a changed setting replaces configs/v3.json only if its
pooled OOF macro F1 beats the default with a 95% paired interval above zero.
(Added before any of those runs existed.)
"""
import itertools
import json

import numpy as np
import pandas as pd

from src.cross_validate import OUT as CV
from src.cross_validate import load_oof
from src.data import CLASSES, ROOT
from src.metrics import folds, interval, macro_f1, paired_interval, summary

OUT = ROOT / "reports" / "v3" / "ensemble"
MARGIN = 0.003
CANDIDATES = {
    "V1 recipe (B0)": ["v1_b0"], "V2 recipe (B0 + B2)": ["v2_b0", "v2_b2"], "A: V1 B0 + V2 B2": ["v1_b0", "v2_b2"],
    "C: V1 B0 + V2 B0 + V2 B2": ["v1_b0", "v2_b0", "v2_b2"], "V3 B0": ["v3_b0"], "V3 B2": ["v3_b2"],
    "V3 ConvNeXt": ["v3_convnext"], "D: V3 B0 + V3 B2": ["v3_b0", "v3_b2"], "V3 ConvNeXt + V3 B0": ["v3_convnext", "v3_b0"],
    "V3 ConvNeXt + V3 B2": ["v3_convnext", "v3_b2"], "V3 ConvNeXt + V1 B0": ["v3_convnext", "v1_b0"],
    "E: V3 B0 + V3 B2 + ConvNeXt": ["v3_b0", "v3_b2", "v3_convnext"],
}


def simplex(k, step):
    n = round(1 / step)
    return [np.array(c) / n for c in itertools.product(range(n + 1), repeat=k) if sum(c) == n]


def best_weights(P, y):
    """Grid search; near-ties are broken towards equal weights for stability."""
    k = len(P)
    if k == 1:
        return np.ones(1)
    grid = simplex(k, 0.05 if k == 2 else 0.1)
    s = np.array([macro_f1(y, np.tensordot(w, P, 1).argmax(1)) for w in grid])
    near = [w for w, v in zip(grid, s) if v >= s.max() - 0.002]
    return min(near, key=lambda w: np.abs(w - 1 / k).sum())


def crossfit(P, y):
    out = np.zeros_like(P[0])
    for tr, te in folds():
        out[te] = np.tensordot(best_weights(P[:, tr], y[tr]), P[:, te], 1)
    return out


def main(seed=42):
    OUT.mkdir(parents=True, exist_ok=True)
    have = {r: load_oof(f"{r}_seed{seed}") for r in sorted({m for c in CANDIDATES.values() for m in c})
            if (CV / f"{r}_seed{seed}" / "oof.csv").exists()}
    y, groups = next(iter(have.values()))[:2]
    P = {r: v[2] for r, v in have.items()}
    scored, rows = {}, []
    for name, members in CANDIDATES.items():
        if not set(members) <= set(P):
            print("not available:", name)
            continue
        X = np.stack([P[m] for m in members])
        scored[name] = (X.mean(0), crossfit(X, y), best_weights(X, y))
    base = scored["V1 recipe (B0)"][0]
    for name, (equal, fitted, w) in scored.items():
        s = summary(y, fitted)
        rows.append({"candidate": name, "members": len(CANDIDATES[name]), "equal_macro_f1": summary(y, equal)["macro_f1"],
                     "crossfit_macro_f1": s["macro_f1"], "accuracy": s["accuracy"], "trash_f1": s["trash_f1"],
                     "trash_recall": s["trash_recall"], "errors": s["errors"], "interval": interval(y, fitted, groups),
                     "gain_over_v1": paired_interval(y, fitted, base, groups), "weights_all_folds": w.round(2).tolist()})
    d = pd.DataFrame(rows).sort_values("crossfit_macro_f1", ascending=False)
    top = d["crossfit_macro_f1"].max()
    pick = d[d["crossfit_macro_f1"] >= top - MARGIN].sort_values(["members", "crossfit_macro_f1"], ascending=[True, False]).iloc[0]
    d["chosen"] = d["candidate"] == pick["candidate"]
    d.to_csv(OUT / "candidates.csv", index=False)
    wrong = {r: p.argmax(1) != y for r, p in P.items()}
    pairs = [{"a": a, "b": b, "both_wrong": int((wrong[a] & wrong[b]).sum()), "only_a_wrong": int((wrong[a] & ~wrong[b]).sum()),
              "only_b_wrong": int((~wrong[a] & wrong[b]).sum()), "disagree": round(float((P[a].argmax(1) != P[b].argmax(1)).mean()), 4)}
             for a, b in itertools.combinations(P, 2)]
    pd.DataFrame(pairs).to_csv(OUT / "error_overlap.csv", index=False)
    choice = {"candidate": pick["candidate"], "members": CANDIDATES[pick["candidate"]], "weights": pick["weights_all_folds"],
              "classes": CLASSES, "selected_on": "pooled out-of-fold predictions, TrashNet training split", "seed": seed}
    (OUT / "choice.json").write_text(json.dumps(choice, indent=1))
    print(d.drop(columns="interval").to_string(), "\n", choice)


if __name__ == "__main__":
    main()
