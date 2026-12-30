"""Choose test-time augmentation, temperature and the "unsure" cut-off.

    python -m src.calibrate_v3

Uses only out-of-fold predictions on TrashNet training photos, from the saved
fold weights. Rules, written before the results:
* Views: the fewest whose OOF macro F1 is within 0.003 of the best option.
* Temperature: the value with the lowest OOF log loss.
* Cut-off: the lowest confidence at which answered OOF photos are 97% correct.
Writes models/v3/config.json.
"""
import json

import numpy as np
import pandas as pd

from src.bank import view_images
from src.calibration import brier, certainty, choose_threshold, ece, fit_temperature, nll, risk_coverage, temper
from src.cross_validate import OUT as CV
from src.cross_validate import WEIGHTS, load_oof
from src.data import CLASSES, ROOT
from src.ensemble import OUT as ENSEMBLE
from src.members import TTA, VIEWS, convnext_lower, load_weights, predict
from src.metrics import folds, macro_f1, summary
from src.predict_v3 import CONFIG

OUT = ROOT / "reports" / "v3" / "calibration"
TARGET, MARGIN = 0.97, 0.003
OLD = {"v1_b0": "../waste_classifier.keras", "v2_b0": "../waste_classifier_v2_b0.keras", "v2_b2": "../waste_classifier_v2_b2.keras"}
SMALL = ["v3_b0", "v1_b0"]  # candidates for the lightweight model


def oof_views(recipe, seed=42):
    """OOF probabilities for each of the six orientations: (view, photo, class)."""
    f = CV / f"{recipe}_seed{seed}" / "oof_views.npy"
    if f.exists():
        return np.load(f)
    from src.bank import lower_features

    clean = np.asarray(view_images("clean"))
    lower = {v: lower_features(fn(clean), convnext_lower()) for v, fn in VIEWS.items()} if recipe == "v3_convnext" else {}
    out = np.zeros((len(VIEWS), len(clean), len(CLASSES)), np.float32)
    for i, (_, te) in enumerate(folds()):
        model = load_weights(recipe, WEIGHTS / f"{recipe}_seed{seed}" / f"fold{i}.weights.h5")
        for k, (v, fn) in enumerate(VIEWS.items()):
            out[k, te] = predict(recipe, model, fn(clean[te]), lower[v][te] if lower else None)
    assert np.abs(out[0] - load_oof(f"{recipe}_seed{seed}")[2]).max() < 0.02  # same models as in cross-validation
    np.save(f, out)
    return out


def settle(members, weights, y, label):
    """Apply the rules to one model and return its config entry plus report rows."""
    V = np.tensordot(weights, np.stack([oof_views(m) for m in members]), 1)
    names = list(VIEWS)
    options = {n: V[[names.index(v) for v in vs]].mean(0) for n, vs in TTA.items()}
    tta = [{"model": label, "views": n, **summary(y, p), "log_loss": round(nll(y, p), 4)} for n, p in options.items()]
    best = max(macro_f1(y, p.argmax(1)) for p in options.values())
    n = min(k for k, p in options.items() if macro_f1(y, p.argmax(1)) >= best - MARGIN)
    p = options[n]
    crossed = np.zeros_like(p)  # honest calibration scores: temperature from the other four folds
    for tr, te in folds():
        crossed[te] = temper(p[te], fit_temperature(y[tr], p[tr]))
    t = fit_temperature(y, p)
    q = temper(p, t)
    cut = choose_threshold(y, q, TARGET)
    k = crossed.max(1) >= cut
    cal = {"model": label, "views": n, "temperature": round(t, 4), "threshold": cut,
           "ece_before": round(ece(y, p), 4), "ece_after": round(ece(y, crossed), 4), "log_loss_before": round(nll(y, p), 4),
           "log_loss_after": round(nll(y, crossed), 4), "brier_before": round(brier(y, p), 4), "brier_after": round(brier(y, crossed), 4),
           "oof_answered": round(float(k.mean()), 4), "oof_answered_accuracy": round(float((crossed[k].argmax(1) == y[k]).mean()), 4)}
    P = np.stack([oof_views(m)[[names.index(v) for v in TTA[n]]].mean(0) for m in members])
    kinds = ["confidence", "margin", "entropy"] + (["agreement"] if len(members) > 1 else [])
    risk = [{"model": label, "signal": s, "risk_curve_area": round(risk_coverage(y, crossed, certainty(crossed, s, P))[2], 5)} for s in kinds]
    entry = {"members": [{"recipe": m, "weight": float(w), "file": OLD.get(m, f"{m}.npz" if m == "v3_convnext" else f"{m}.weights.h5")}
                         for m, w in zip(members, weights) if w > 0],
             "tta": n, "temperature": round(t, 4), "threshold": cut}
    np.save(OUT / f"oof_{label}.npy", crossed.astype(np.float32))
    return entry, tta, cal, risk


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    CONFIG.parent.mkdir(parents=True, exist_ok=True)
    choice = json.loads((ENSEMBLE / "choice.json").read_text())
    y = load_oof("v1_b0_seed42")[0]
    small = max(SMALL, key=lambda r: macro_f1(y, load_oof(f"{r}_seed42")[2].argmax(1)))
    main_, a, b, c = settle(choice["members"], np.array(choice["weights"]), y, "main")
    light, a2, b2, c2 = settle([small], np.ones(1), y, "light")
    pd.DataFrame(a + a2).to_csv(OUT / "tta.csv", index=False)
    pd.DataFrame([b, b2]).to_csv(OUT / "calibration.csv", index=False)
    pd.DataFrame(c + c2).to_csv(OUT / "uncertainty_signals.csv", index=False)
    CONFIG.write_text(json.dumps({"name": "NeuroX version 3", "candidate": choice["candidate"], "classes": CLASSES,
                                  "selected_on": "out-of-fold predictions, TrashNet training split only",
                                  "target_answered_accuracy": TARGET, "main": main_, "light": light}, indent=1))
    print(pd.DataFrame(a + a2)[["model", "views", "macro_f1", "accuracy", "trash_f1", "log_loss"]].to_string(), "\n",
          pd.DataFrame([b, b2]).T.to_string(), "\n", pd.DataFrame(c + c2).to_string(), "\n", CONFIG.read_text())


if __name__ == "__main__":
    main()
