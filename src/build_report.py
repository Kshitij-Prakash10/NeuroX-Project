"""Build reports/NeuroX_Final_Report.pdf from the saved result files.

    python -m src.build_report
"""
import json
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path
from xml.sax.saxutils import escape

import pandas as pd
from PIL import Image as Photo
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.platypus import (BaseDocTemplate, CondPageBreak, Frame, Image, KeepTogether, ListFlowable, NextPageTemplate,
                                PageBreak, PageTemplate, Paragraph, Spacer, Table, TableStyle)

from src.data import CLASSES, ROOT
from src.sustainability import ASSUMPTIONS

R = ROOT / "reports" / "v3"
FILE = ROOT / "reports" / "NeuroX_Final_Report.pdf"
GREEN, INK, SOFT, LINE, PALE = (colors.HexColor(c) for c in ("#14523a", "#1d2421", "#5b665f", "#d9dfda", "#eef4f0"))
W = A4[0] - 4 * cm
P = {"body": ParagraphStyle("b", fontName="Helvetica", fontSize=9.6, leading=13.6, textColor=INK, spaceAfter=6, alignment=TA_LEFT),
     "h1": ParagraphStyle("h1", fontName="Helvetica-Bold", fontSize=15, leading=19, textColor=GREEN, spaceBefore=10, spaceAfter=6, keepWithNext=1),
     "h2": ParagraphStyle("h2", fontName="Helvetica-Bold", fontSize=10.8, leading=14, textColor=INK, spaceBefore=6, spaceAfter=3, keepWithNext=1),
     "cap": ParagraphStyle("c", fontName="Helvetica", fontSize=8.2, leading=10.5, textColor=SOFT, spaceBefore=2, spaceAfter=9),
     "cell": ParagraphStyle("t", fontName="Helvetica", fontSize=8.4, leading=10.6, textColor=INK),
     "head": ParagraphStyle("th", fontName="Helvetica-Bold", fontSize=8.4, leading=10.6, textColor=colors.white)}


def csv(path):
    return pd.read_csv(R / path)


def p(text, style="body"):
    return Paragraph(text, P[style])


def section(title, room=6):
    """A heading, moved to the next page unless `room` cm are left below it."""
    return CondPageBreak(room * cm), p(title, "h1")


def bullets(*items):
    return ListFlowable([p(i) for i in items], bulletType="bullet", bulletFontSize=6, leftIndent=12, bulletOffsetY=-3, spaceAfter=4)


def table(rows, widths, bold=(), caption=None):
    data = [[p(escape(str(c)), "head") for c in rows[0]]] + [
        [p(f"<b>{escape(str(c))}</b>" if i in bold else escape(str(c)), "cell") for c in r] for i, r in enumerate(rows[1:])]
    total = sum(widths)
    t = Table(data, [W * w / total for w in widths], repeatRows=1)
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), GREEN), ("LINEBELOW", (0, 1), (-1, -1), 0.4, LINE),
                           ("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("TOPPADDING", (0, 0), (-1, -1), 3.2), ("BOTTOMPADDING", (0, 0), (-1, -1), 3.2)]
                          + [("BACKGROUND", (0, i + 1), (-1, i + 1), PALE) for i in bold]))
    return KeepTogether([t, p(caption, "cap") if caption else Spacer(1, 8)])


def figure(path, caption, width=1.0, crop=None, photo=False):
    im, out = Photo.open(R / path).convert("RGB"), R / path
    if crop or photo:  # photographs are stored as JPEG, which keeps the PDF small
        if crop:
            im = im.crop([round(v * s) for v, s in zip(crop, im.size * 2)])
        out = ROOT / "data" / "cache" / f"report_{Path(path).stem}.jpg"
        im.save(out, quality=88)
    w = W * width
    return KeepTogether([Image(str(out), w, w * im.height / im.width, hAlign="LEFT"), p(caption, "cap")])


def half_up(v, digits):
    """Ordinary rounding: 0.8095 becomes 0.810."""
    return str(Decimal(str(round(float(v), 6))).quantize(Decimal(1).scaleb(-digits), ROUND_HALF_UP))


def f3(v):
    return half_up(v, 3)


def pct(v, d=1):
    return half_up(v * 100, d) + "%"


def story():
    test, strict, val = (csv(f"final/{n}_summary.csv").set_index("version") for n in ("test", "test_strict", "val"))
    rw = csv("external/realwaste_summary.csv").set_index("version")
    cond, bench = csv("robustness/conditions.csv"), csv("final/benchmark.csv").set_index(["model", "views"])
    changed = cond[(cond["family"] != "clean") & ~cond["level"].str.contains("control")]
    fam = changed.groupby(["family", "version"])["macro_f1"].mean().unstack()
    mean = changed.groupby("version")["macro_f1"].mean()
    abl, seeds, cand = csv("ablations/ablation.csv"), csv("ensemble/seeds.csv"), csv("ensemble/candidates.csv").set_index("candidate")
    sm = seeds.groupby("model")[["macro_f1", "accuracy", "trash_f1", "trash_recall"]].agg(["mean", "std"])
    settings = csv("ablations/convnext_settings.csv").set_index("run")
    screen = csv("ablations/head_screening.csv").set_index("trial")
    cal, tta = csv("calibration/calibration.csv").set_index("model"), csv("calibration/tta.csv").query("model == 'main'").set_index("views")
    audit = json.loads((R / "eda" / "data_integrity.json").read_text())
    impact = json.loads((R / "sustainability" / "estimate.json").read_text())
    config = json.loads((ROOT / "models" / "v3" / "config.json").read_text())["main"]
    sub = csv("final/submission_v3.csv")
    truth = csv("final/test_V3.csv")["label"]
    k = sub["decision"] != "unsure"
    ans, ans_acc = k.mean(), (sub["predicted_class"] == truth)[k].mean()
    heat = csv("gradcam/heat_on_item.csv")
    gain = json.loads(test.loc["V3", "gain_over_v2"])
    cv = abl.set_index("experiment")
    v3cv = cv.iloc[-1]
    speed = lambda m, v: f"{bench.loc[(m, v), 'median_ms'] / 1000:.2f} s"
    s = []

    # cover
    s += [Spacer(1, 5.2 * cm), Paragraph("NeuroX", ParagraphStyle("t1", fontName="Helvetica-Bold", fontSize=40, leading=46, textColor=GREEN)),
          Paragraph("Smart Waste Classification", ParagraphStyle("t2", fontName="Helvetica", fontSize=21, leading=28, textColor=INK, spaceAfter=16)),
          p("CSI X-Series, AI/ML track, Problem Statement 1<br/>Final report, version 3"),
          p("<font size=12><b>Project built by Kshitij Prakash</b></font><br/>Individual project"), Spacer(1, 1.1 * cm)]
    big = ParagraphStyle("n", fontName="Helvetica-Bold", fontSize=23, leading=28, textColor=GREEN)
    s += [Table([[Paragraph(f3(test.loc["V3", "macro_f1"]), big), Paragraph(pct(test.loc["V3", "accuracy"]), big), Paragraph(pct(ans, 0), big)],
                 [p("macro F1 on the held-out test photos (primary metric)", "cap"), p("of test photos classified correctly", "cap"),
                  p(f"of test photos answered without human help, {pct(ans_acc, 0)} of them correctly", "cap")]], [W / 3] * 3,
                style=[("VALIGN", (0, 0), (-1, -1), "TOP"), ("LINEABOVE", (0, 0), (-1, 0), 1, GREEN), ("LEFTPADDING", (0, 0), (-1, -1), 0)]),
          NextPageTemplate("page"), PageBreak()]

    # summary
    s += [*section("1. Summary"),
          p(f"NeuroX sorts a photo of a waste item into cardboard, glass, metal, paper, plastic or trash. Version 3 reaches a macro F1 of "
            f"<b>{f3(test.loc['V3', 'macro_f1'])}</b> and <b>{pct(test.loc['V3', 'accuracy'])}</b> accuracy on 379 test photos it never saw. "
            f"The earlier version 2 scored {f3(test.loc['V2', 'macro_f1'])} and {pct(test.loc['V2', 'accuracy'])}."),
          table([["Measure", "Version 1", "Version 2", "Version 3", "Change, 3 vs 2"]] + [
              [n, *[fmt(v) for v in vals], (f"{(vals[2] - vals[1]) * 100:+.1f} points" if fmt is pct else f"{vals[2] - vals[1]:+.3f}")]
              for n, fmt, vals in [
                  ("Test macro F1", f3, test["macro_f1"].tolist()), ("Test accuracy", pct, test["accuracy"].tolist()),
                  ("Test trash F1", f3, test["trash_f1"].tolist()), ("Test trash recall", f3, test["trash_recall"].tolist()),
                  ("Validation macro F1", f3, val["macro_f1"].tolist()),
                  ("5-fold macro F1", f3, [cv["cv_macro_f1"].iloc[4], cv["cv_macro_f1"].iloc[6], v3cv["cv_macro_f1"]]),
                  ("New backgrounds, macro F1", f3, fam.loc["background"].tolist()),
                  ("RealWaste, macro F1 (external)", f3, rw["macro_f1"].tolist())]]
              + [["Files in the repository", *[f"{bench.loc[(m, v), 'files_mb']:.0f} MB" for m, v in (("V1", 1), ("V2", 1), ("V3", 4))],
                  f"plus {bench.loc[('V3', 4), 'extra_download_mb']} MB download"],
                 ["Time per photo, 4 CPU cores", speed("V1", 1), speed("V2", 1), speed("V3", 4),
                  f"{bench.loc[('V3', 4), 'median_ms'] / bench.loc[('V2', 1), 'median_ms']:.0f} times slower"]],
              [3.4, 1.4, 1.4, 1.4, 2], bold=(0,),
              caption=f"Table 1. All versions were scored on the same photos. 95% interval for the test macro F1 gain over version 2: {gain[0]:+.3f} to {gain[1]:+.3f}. "
                      "Version 3 includes its four-view averaging; versions 1 and 2 use one view, as they were designed."),
          bullets("<b>What made the difference:</b> pairing a larger network (ConvNeXt) with the first model. They make different mistakes.",
                  f"<b>Weak spot:</b> on new backgrounds version 2 is still better ({f3(fam.loc['background', 'V2'])} against {f3(fam.loc['background', 'V3'])}).",
                  f"<b>Not ready for unattended bins:</b> on real landfill photos version 3 is right {pct(rw.loc['V3', 'accuracy'], 0)} of the time. "
                  "It should advise people, not replace them.")]

    # problem
    s += [*section("2. Problem and objectives"),
          p("Waste put in the wrong bin contaminates recycling and sends recoverable material to landfill. The task is to classify a photo into six "
            "categories, judged mainly by <b>macro F1</b>. It averages the score of every class equally, so a model cannot do well by ignoring the rare trash class."),
          bullets("Get the best macro F1 that honest, leakage-free evaluation supports.", "Say \"unsure\" instead of guessing.",
                  "Test difficult photos and a second dataset, and report what fails.", "Keep every result reproducible.")]

    # data
    n = audit["class_counts"]
    s += [*section("3. Dataset and exploration"),
          p(f"TrashNet has {audit['images']:,} photos of 512x384 pixels, most of a single item on a plain light surface. The classes are uneven: "
            f"{n['paper']} paper photos but only {n['trash']} of trash, about 5%."),
          figure("eda/eda_overview.png", "Figure 1. Photos per class, brightness, contrast, sharpness and colour."),
          p("Data quality and duplicates", "h2"),
          bullets("All photos open correctly, and there are no missing values.",
                  "<b>Three photos removed.</b> metal91, plastic152 and plastic332 are exact copies of glass photos filed under the wrong class.",
                  "<b>Near-duplicates stay together.</b> Photos with more than 0.90 feature similarity always share a split."),
          p("Preventing leakage", "h2")]
    sc = audit["split_counts"]
    s += [table([["Split", *CLASSES, "Total"]] + [[name, *[sc[key][c] for c in CLASSES], sum(sc[key].values())]
                                                  for name, key in (("Training", "train"), ("Validation", "val"), ("Test", "test"))],
                [1.5] + [1.2] * 6 + [1], caption="Table 2. The fixed, stratified split of about 70/15/15. Photos were altered only after splitting."),
          p(f"A stricter check at 0.80 similarity found that 43 of the 379 test photos still have a lookalike in training. The split was kept so versions stay "
            f"comparable, and both scores are reported. Without those photos version 3 scores {f3(strict.loc['V3', 'macro_f1'])} and version 2 {f3(strict.loc['V2', 'macro_f1'])}. "
            "Version 3 cross-validation keeps these stricter groups together.")]

    # method
    s += [*section("4. Preparation and augmentation"),
          p("Photos are resized to 224x224. Each network applies its own ImageNet normalisation, so nothing is fitted to validation or test data. "
            "ConvNeXt trains on fresh random picks from ten prepared views of each training photo:"),
          bullets("<b>Clean photos and mild changes</b> (55%): flips, rotation, zoom and light.",
                  "<b>Harder conditions</b> (25%): colour casts, shadows, blur, noise and compression.",
                  "<b>New surfaces</b> (20%): the item is cut out and placed on a drawn texture. All textures are computer-generated, not taken from other datasets."),
          figure("eda/training_views.png", "Figure 2. Training views of the same photos.", 0.9, photo=True),
          p("Class imbalance", "h2"),
          p(f"Rare classes are drawn more often, halfway between natural and equal frequency. In the screening test, natural sampling cut trash recall to "
            f"{f3(screen.loc['balance 0 (natural)', 'trash_recall'])}, against {f3(screen.loc['base', 'trash_recall'])} for this halfway setting. Focal loss made results worse.")]

    s += [*section("5. Models and training"),
          p("Baselines", "h2"),
          p(f"Always answering \"paper\" gives a macro F1 of {f3(cv['cv_macro_f1'].iloc[0])}. Colour alone gives {f3(cv['cv_macro_f1'].iloc[1])}, and a frozen "
            f"MobileNetV2 with logistic regression gives {f3(cv['cv_macro_f1'].iloc[2])}. Every later model had to beat these."),
          p("Transfer learning and fine-tuning", "h2"),
          bullets("<b>Version 1:</b> EfficientNetV2-B0. The new classifier is trained first, then the later layers with a slowly falling learning rate.",
                  "<b>Version 2:</b> the average of a B0 and a B2, trained on 6,000 stored altered photos.",
                  "<b>Version 3:</b> ConvNeXt-Base with only its last stage retrained, averaged with the version 1 network. Keeping the lower layers fixed made training "
                  "possible on a 4-core CPU: about six minutes per fold."),
          p("Cross-validation", "h2"),
          p("All version 3 decisions use five folds inside the 1,764 training photos. Folds keep near-duplicates together and class shares equal. Each photo is scored by a model that did not "
            "train on it. The number of epochs is fixed in advance, so held-out photos never pick a checkpoint."),
          p("Tuning", "h2"),
          p("Settings were first screened quickly on the classifier alone, then the four most promising ones were trained in full. The rule was set beforehand: "
            "adopt a change only if its 95% interval is above zero.")]
    names = {"v3_convnext_lr1_seed42": "Starting settings", "v3_convnext_lr2_seed42": "Double the learning rate (adopted)", "v3_convnext_mild_seed42": "Milder augmentation",
             "v3_convnext_ls0_seed42": "No label smoothing", "v3_convnext_balance1_seed42": "Fully equal class sampling"}
    s += [table([["ConvNeXt setting", "5-fold macro F1", "Errors", "Gain, 95% interval"]] + [
              [t, f3(settings.loc[r, "macro_f1"]), settings.loc[r, "errors"], "reference" if "lr1" in r else f"{settings.loc[r, 'gain_low']:+.3f} to {settings.loc[r, 'gain_high']:+.3f}"]
              for r, t in names.items()], [3, 1.4, 1, 1.8], bold=(1,), caption="Table 3. Settings trained in full. With four tries, part of the winner's gain may be luck."),
          p("Combining models", "h2"),
          p(f"Twelve single models and combinations were compared. ConvNeXt with version 1 won with {f3(cand.loc['V3 ConvNeXt + V1 B0', 'crossfit_macro_f1'])}, at equal weights. "
            f"Repeated with three random seeds, the pair averaged {f3(sm.loc['ConvNeXt + V1 (equal)', ('macro_f1', 'mean')])} "
            f"(spread {f3(sm.loc['ConvNeXt + V1 (equal)', ('macro_f1', 'std')])}), against {f3(sm.loc['V1 recipe', ('macro_f1', 'mean')])} for version 1 alone."),
          figure("figures/candidates.png", "Figure 3. Models compared on the same folds. Lines are 95% intervals.", 0.82),
          p("Averaging views and confidence", "h2"),
          p(f"The final model averages four flipped or rotated views. That raised the 5-fold macro F1 from {f3(tta.loc[1, 'macro_f1'])} to {f3(tta.loc[4, 'macro_f1'])}. Two and six views "
            f"gave no such gain, so part of it is probably luck. Temperature scaling then cut the average gap between stated confidence and reality from "
            f"{pct(cal.loc['main', 'ece_before'])} to {pct(cal.loc['main', 'ece_after'])}. Below {config['threshold']} confidence the answer is \"unsure\"."),
          figure("figures/calibration.png", "Figure 4. Left: confidence before and after calibration. Right: accuracy when only the most confident photos are answered. 5-fold training photos.", 0.94)]

    s += [*section("6. What each step added", 13),
          table([["", "Step", "5-fold macro F1", "Accuracy", "Trash F1", "New surfaces", "Million weights", "Minutes per fold"]] + [
              [r.step, r.experiment, f3(r.cv_macro_f1), pct(r.cv_accuracy), f3(r.trash_f1), "-" if pd.isna(r.new_backgrounds_macro_f1) else f3(r.new_backgrounds_macro_f1),
               f"{r.parameters_million:.1f}" if r.parameters_million else "-", "-" if pd.isna(r.train_minutes_per_fold) or not r.train_minutes_per_fold else f"{r.train_minutes_per_fold:.0f}"]
              for r in abl.itertuples()], [0.55, 3.8, 1.1, 1.1, 0.9, 1.1, 1, 1], bold=(12,),
              caption="Table 4. All steps on the same five folds of training photos, at 224x224. New surfaces is macro F1 on validation photos with swapped backgrounds, where measured. "
                      "Neighbouring rows are often within noise of each other. Step 13 includes choices made on these folds, so the test score is the fairer estimate. Times are rough and leave out about an hour of one-time feature preparation for ConvNeXt."),
          p(f"<b>What did not help.</b> The new training recipe made the small B0 network worse ({f3(cand.loc['V3 B0', 'crossfit_macro_f1'])} against "
            f"{f3(cand.loc['V1 recipe (B0)', 'crossfit_macro_f1'])}). Adding a third network did not beat the best pair.")]

    # evaluation
    s += [*section("7. Final evaluation"),
          p("Version 3 was frozen in a recorded commit before its test score was computed, and that score was computed once. The same test split had been scored once for each earlier version. "
            "No test result was used to change a model."),
          figure("figures/confusion_test.png", f"Figure 5. Test confusion matrices. Version 2 made {test.loc['V2', 'errors']} errors and version 3 made {test.loc['V3', 'errors']}.", 0.92)]
    v = test.loc["V3"]
    s += [table([["Class", "Precision", "Recall", "F1", "Version 2 F1", "Test photos"]] + [
              [c, f3(v[f"{c}_precision"]), f3(v[f"{c}_recall"]), f3(v[f"{c}_f1"]), f3(test.loc["V2", f"{c}_f1"]), sc["test"][c]] for c in CLASSES]
              + [["Macro average", f3(sum(v[f"{c}_precision"] for c in CLASSES) / 6), f3(v["balanced_accuracy"]), f3(v["macro_f1"]), f3(test.loc["V2", "macro_f1"]), 379]],
              [2, 1.2, 1.2, 1.2, 1.4, 1.2], bold=(6,),
              caption=f"Table 5. Version 3 test results by class. 95% interval for macro F1: {json.loads(v['interval'])[0]:.3f} to {json.loads(v['interval'])[1]:.3f}. Weighted F1: {f3(v['weighted_f1'])}."),
          p(f"With \"unsure\" switched on, version 3 answers {pct(ans, 0)} of test photos and gets {pct(ans_acc, 0)} of those right. "
            "Trash remains the weakest class. With only 21 test photos, one photo moves its recall by about 5 points."),
          *section("8. Error analysis"),
          p(f"All {test.loc['V3', 'errors']} test mistakes were reviewed after the final score was recorded."),
          bullets("<b>Trash called paper (4 of 21):</b> all four are printed wrappers or sachets that look like paper.",
                  "<b>Plastic called trash (4 of 72):</b> black trays in film, a loose bag and a sweet wrapper. They resemble the wrappers labelled as trash.",
                  "<b>Shiny or see-through items:</b> a foil tray was called plastic, and green plastic bottles were called glass.",
                  "<b>Debatable labels:</b> a folded white box is labelled paper but was called cardboard.",
                  "<b>Confident mistakes happen:</b> five test errors have over 90% confidence, so the \"unsure\" option cannot catch them all."),
          figure("figures/test_mistakes.png", "Figure 6. Every test photo version 3 got wrong, with its true class, the answer given and the confidence.", 0.84, photo=True),
          figure("gradcam/confident_mistakes.png", "Figure 7. Three of version 3's most confident validation mistakes, with Grad-CAM heatmaps. Bright areas influenced the answer most. Red titles are wrong, green are right.",
                 0.72, crop=(0, 0.045, 1, 0.605)),
          p(f"Heatmaps show where a model looked, not why. On {len(heat)} validation photos, {pct(heat['V3'].mean(), 0)} of version 3's heat falls on the item, which covers "
            f"{pct(heat['item_area'].mean(), 0)} of the picture. For version 2 it is {pct(heat['V2'].mean(), 0)}.")]

    s += [*section("9. Robustness"),
          p(f"Validation photos were altered in 14 ways, most at two or more strengths. Averaged over all changes, macro F1 is {f3(mean['V1'])} for version 1, {f3(mean['V2'])} for version 2 and "
            f"<b>{f3(mean['V3'])}</b> for version 3. The largest gain is for partly covered items ({f3(fam.loc['occlusion', 'V2'])} to {f3(fam.loc['occlusion', 'V3'])})."),
          figure("figures/robustness_summary.png", "Figure 8. Macro F1 by type of change. All changes are synthetic.", 0.8),
          p(f"<b>Backgrounds are the exception.</b> Version 3 scores {f3(fam.loc['background', 'V3'])} on wood, concrete and grass, below version 2's {f3(fam.loc['background', 'V2'])}. "
            f"Half of version 3 is the version 1 network, which only saw plain backgrounds and scores {f3(fam.loc['background', 'V1'])} here."),
          *section("10. External check: RealWaste"),
          p("RealWaste contains photos of dirty, crushed and broken items from a real landfill. Here 3,587 of them were used <b>only to measure</b>, never for training or for any version 3 choice."),
          table([["", "Macro F1", "95% interval", "Accuracy", "Trash recall"]] + [
              [f"Version {i[1]}", f3(rw.loc[i, "macro_f1"]), "{:.3f} to {:.3f}".format(*json.loads(rw.loc[i, "interval"])), pct(rw.loc[i, "accuracy"]), f3(rw.loc[i, "trash_recall"])]
              for i in ("V1", "V2", "V3")], [1.5, 1, 1.6, 1, 1.2], bold=(2,),
              caption="Table 6. RealWaste results. One half of these photos helped choose version 2, which gives version 2 a small advantage."),
          p(f"Version 3 is better, but the drop from {f3(test.loc['V3', 'macro_f1'])} to {f3(rw.loc['V3', 'macro_f1'])} is the most important limit in this report. "
            "Cardboard is often called paper, and trash is rarely recognised. Clean studio-style photos do not prepare a model for real waste.")]

    s += [*section("11. Demo application"),
          p("The local app takes a photo by upload or webcam. It shows the category, confidence for all six classes, disposal advice, a heatmap and warnings about dark or blurred photos. "
            "Unsure items get no advice other than to sort them by hand. A small, fast model can be switched on. Photos never leave the computer."),
          figure("figures/app_unsure.png", "Figure 9. The app declining to answer for a difficult test photo of a cardboard box.", 0.56, crop=(0.07, 0, 0.93, 0.9))]

    c = impact["central"]
    s += [*section("12. Sustainability impact"),
          p("<b>Everything in this section is an estimate from assumptions. Nothing here was measured.</b> The setting is a few assisted bins on one campus, where the app advises the person holding the item."),
          table([["Assumption", "Low", "Central", "High", "Meaning"]] + [[k.replace("_", " "), *a[:3], a[3]] for k, a in ASSUMPTIONS.items()],
                [1.7, 0.7, 0.8, 0.7, 5], caption="Table 7. Inputs. Accuracy is set below the test score because campus photos will be harder."),
          p("<b>Calculation.</b> Assisted waste = daily waste x days x participation x share answered. Extra correct = assisted waste x share who follow the advice x (model accuracy - accuracy today). "
            "Recovered = extra correct x recyclable share x share really recycled."),
          p(f"With the central values, about {c['assisted_kg'] / 1000:.0f} tonnes a year would be assisted, {c['extra_correct_kg'] / 1000:.1f} tonnes more would reach the right bin, and "
            f"{c['recovered_kg'] / 1000:.1f} tonnes would be recycled, avoiding roughly {c['co2e_kg'] / 1000:.1f} tonnes of CO2e. If the model is no better than people are today, "
            "the benefit is zero or negative."),
          figure("sustainability/sensitivity.png", "Figure 10. How each assumption changes the estimate.", 0.8),
          p("Before a real deployment", "h2"),
          bullets("Weigh and audit campus bins for a week, to replace the main assumptions.", "Collect and label local photos, with permission, and test again on them.",
                  "Run a supervised pilot with staff able to correct every answer.", "Keep batteries, electronics, medical and chemical waste out of scope.",
                  "Avoid photographing people, and do not store photos by default.")]

    s += [*section("13. Limitations and future work"),
          bullets("<b>Small test set.</b> The gain over version 2 is only just clear of zero on 379 photos, though validation, cross-validation and RealWaste agree.",
                  "<b>Six fixed classes.</b> The model always picks one, even for an object that is none of them.",
                  f"<b>Slow on a CPU.</b> {speed('V3', 4)} per photo, against {speed('V2', 1)} for version 2.",
                  "<b>Version 2 was cross-validated with one random seed;</b> versions 1 and 3 used three."),
          p("Next steps, in order: retrain the version 1 partner with varied backgrounds, collect local photos of dirty and crushed waste, and try larger images on a GPU."),
          *section("14. Conclusion"),
          p(f"Version 3 is the submitted model. It raises test macro F1 from {f3(test.loc['V2', 'macro_f1'])} to {f3(test.loc['V3', 'macro_f1'])}, and is better on validation, cross-validation, most difficult conditions "
            "and real landfill photos. It is useful today as an adviser that knows when to ask for help. It is not ready to sort waste alone."),
          *section("15. References and credits"),
          bullets("<b>Project:</b> an individual project built by Kshitij Prakash.",
                  "G. Thung and M. Yang. TrashNet. github.com/garythung/trashnet (MIT licence).",
                  "S. Single, S. Iranmanesh and R. Raad. RealWaste, 2023 (CC BY-NC-SA 4.0). Evaluation only.",
                  "M. Sandler et al. MobileNetV2, 2018. M. Tan and Q. Le. EfficientNetV2, 2021. Z. Liu et al. A ConvNet for the 2020s (ConvNeXt), 2022. ImageNet weights from Keras Applications.",
                  "R. Selvaraju et al. Grad-CAM, 2017. C. Guo et al. On Calibration of Modern Neural Networks, 2017.",
                  "Software: TensorFlow, Keras, scikit-learn, NumPy, pandas, SciPy, Matplotlib, Gradio, ReportLab.",
                  "<b>AI assistance:</b> Claude Code wrote much of the code and this report and ran the experiments, directed by Kshitij Prakash."),
          p("Every number comes from a saved file in <font face='Courier'>reports/v3/</font>. Steps to reproduce them are in the README.")]
    return s


def decorate(canvas, doc):
    canvas.saveState()
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(SOFT)
    canvas.drawString(2 * cm, 1.2 * cm, "NeuroX: Smart Waste Classification")
    canvas.drawRightString(A4[0] - 2 * cm, 1.2 * cm, str(doc.page))
    canvas.restoreState()


def main():
    doc = BaseDocTemplate(str(FILE), pagesize=A4, title="NeuroX: Smart Waste Classification", author="Kshitij Prakash")
    frame = lambda: Frame(2 * cm, 1.8 * cm, W, A4[1] - 3.6 * cm, leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0)
    doc.addPageTemplates([PageTemplate("cover", [frame()]), PageTemplate("page", [frame()], onPage=decorate)])
    doc.build(story())
    print("wrote", FILE, doc.page, "pages")


if __name__ == "__main__":
    main()
