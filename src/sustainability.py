"""Campus impact ESTIMATES. Every input is an assumption, not a measurement.

    python -m src.sustainability [--accuracy 0.9]

accepted        = daily waste x days x participation x items the system answers
correct before  = accepted x share people sort correctly today
correct after   = accepted x model accuracy on answered items x share who follow the advice
                  + accepted x share who do not follow x share sorted correctly today
extra correct   = after - before
recovered       = extra correct x recyclable share x share actually recycled downstream
CO2e avoided    = recovered x factor - device energy x grid factor
"""
import argparse
import json

import matplotlib
import pandas as pd

from src.data import ROOT

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

OUT = ROOT / "reports" / "v3" / "sustainability"
#                      low, central, high, unit and reason
ASSUMPTIONS = {
    "daily_waste_kg": (300, 600, 1000, "kg/day passing the equipped bins; to be replaced by a one-week campus weighing"),
    "days": (180, 220, 250, "teaching days a year"),
    "participation": (0.15, 0.30, 0.50, "share of waste whose owner uses the assistant"),
    "sorted_today": (0.40, 0.50, 0.65, "share placed in the right bin without help; to be measured by a bin audit"),
    "answered": (0.60, 0.80, 0.90, "share of items the model answers instead of saying unsure"),
    "accuracy": (0.60, 0.80, 0.95, "accuracy on answered items in campus photos; lower than on TrashNet"),
    "follow": (0.60, 0.80, 0.90, "share of users who follow the advice"),
    "recyclable": (0.40, 0.55, 0.70, "recyclable share of the weight"),
    "recycled": (0.50, 0.70, 0.85, "share of correctly binned recyclables that is really recycled"),
    "co2_factor": (0.5, 1.0, 2.0, "kg CO2e avoided per kg recycled; mixed materials, illustrative"),
    "device_kwh": (150, 60, 25, "kWh a year for all kiosks (low = pessimistic)"),
    "grid_factor": (0.8, 0.7, 0.5, "kg CO2e per kWh (low = pessimistic)"),
}


def impact(a):
    accepted = a["daily_waste_kg"] * a["days"] * a["participation"] * a["answered"]
    before = accepted * a["sorted_today"]
    after = accepted * (a["follow"] * a["accuracy"] + (1 - a["follow"]) * a["sorted_today"])
    recovered = (after - before) * a["recyclable"] * a["recycled"]
    return {"assisted_kg": accepted, "extra_correct_kg": after - before, "recovered_kg": recovered,
            "co2e_kg": recovered * a["co2_factor"] - a["device_kwh"] * a["grid_factor"]}


def main():
    ap = argparse.ArgumentParser()
    for k, v in ASSUMPTIONS.items():
        ap.add_argument(f"--{k}", type=float, default=v[1])
    central = vars(ap.parse_args())
    OUT.mkdir(parents=True, exist_ok=True)
    base = impact(central)
    rows = []
    for k, (low, _, high, why) in ASSUMPTIONS.items():
        r = [impact(central | {k: v})["recovered_kg" if k not in ("co2_factor", "device_kwh", "grid_factor") else "co2e_kg"] for v in (low, high)]
        rows.append({"assumption": k, "low": low, "central": central[k], "high": high, "meaning": why,
                     "output": "recovered_kg" if k not in ("co2_factor", "device_kwh", "grid_factor") else "co2e_kg",
                     "result_at_low": round(r[0]), "result_at_high": round(r[1])})
    d = pd.DataFrame(rows)
    d.to_csv(OUT / "sensitivity.csv", index=False)
    # accuracy at which the assistant stops helping: it must beat people's own sorting
    note = {"status": "ESTIMATE from assumptions, nothing here was measured", "central": {k: round(v) for k, v in base.items()},
            "break_even_accuracy": central["sorted_today"]}
    (OUT / "estimate.json").write_text(json.dumps(note, indent=1))
    t = d[d["output"] == "recovered_kg"].assign(span=lambda x: (x["result_at_high"] - x["result_at_low"]).abs()).sort_values("span")
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False, "font.size": 10})
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    mid = base["recovered_kg"] / 1000
    for i, r in enumerate(t.itertuples()):
        for v, c in ((r.result_at_low, "#b5652f"), (r.result_at_high, "#1b6b45")):
            ax.barh(i, v / 1000 - mid, left=mid, color=c, height=0.62)
    ax.axvline(mid, color="#333", lw=1)
    ax.axvline(0, color="#999", lw=1, ls=":")
    ax.set_yticks(range(len(t)), [x.replace("_", " ") for x in t["assumption"]])
    ax.tick_params(axis="y", length=0)
    ax.set(xlabel="tonnes of recyclables recovered a year (estimate)",
           title=f"One assumption changed at a time (centre {mid:.1f} t)\norange: low value, green: high value")
    ax.title.set_fontsize(10)
    plt.tight_layout()
    plt.savefig(OUT / "sensitivity.png", dpi=170)
    print(json.dumps(note, indent=1), "\n", d[["assumption", "low", "high", "result_at_low", "result_at_high"]].to_string())


if __name__ == "__main__":
    main()
