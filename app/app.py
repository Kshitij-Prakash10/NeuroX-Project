"""NeuroX: Intelligent Waste Classification, a local demo.

    python app/app.py        # then open http://127.0.0.1:7860

Photos stay on this computer: nothing is uploaded or stored.
"""
import os
import sys
import time
from functools import lru_cache
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import gradio as gr
import numpy as np

from src.data import CLASSES
from src.predict import overlay
from src.predict_v3 import ClassifierV3, prepare

BIN = {
    "cardboard": "Flatten it and put it in paper and cardboard recycling, if it is dry and clean.",
    "glass": "Empty it and put it in glass recycling. Handle broken glass with care.",
    "metal": "Empty it and put it in metal recycling.",
    "paper": "Put it in paper recycling, if it is dry and clean.",
    "plastic": "Empty it and put it in plastic recycling. Check which plastics your site accepts.",
    "trash": "Put it in general waste. Batteries, electronics and chemicals need their own collection.",
}
CSS = """
body, gradio-app {background: #f6f7f5 !important}
.gradio-container {max-width: 1120px !important; margin: auto; background: #f6f7f5 !important}
button.primary {background: #14523a !important; color: #fff !important}
button.primary:hover {background: #1b6b45 !important}
#title h1 {color: #14452f; font-size: 1.9rem; margin: .4rem 0 0}
#title p {color: #4c5a52; margin: .2rem 0 .6rem}
.answer {background: #fff; border: 1px solid #dfe5e0; border-radius: 10px; padding: 18px 20px}
.answer .label {font-size: 2rem; font-weight: 700; color: #14452f; text-transform: capitalize; line-height: 1.15}
.answer.unsure {background: #fff8e8; border-color: #ecd08a}
.answer.unsure .label {color: #7a5600; text-transform: none}
.answer .conf {color: #37463d; margin: .2rem 0 .7rem}
.answer .advice {color: #1d2a23}
.answer .warn {background: #fff4dc; border: 1px solid #ecd08a; border-radius: 8px; padding: 9px 12px; margin-top: 10px; color: #5c4100}
.bar {display: grid; grid-template-columns: 90px 1fr 52px; gap: 10px; align-items: center; margin: 7px 0; color: #1d2a23}
.bar .track {background: #e8ede9; border-radius: 5px; height: 14px; overflow: hidden}
.bar .fill {background: #9db8a8; height: 100%}
.bar.top .fill {background: #1b6b45}
.bar.top {font-weight: 650}
.bar span:last-child {text-align: right; font-variant-numeric: tabular-nums}
"""
NOTES = """
**What it can and cannot do.** It knows six materials and was trained on 1,764 photos of single items on a plain light
surface. It always picks one of the six, even for something else. It is less reliable on dirty items, piles of waste,
busy backgrounds and strong glare or blur. "Trash" is its weakest class.

**Use it responsibly.** Treat the answer as a suggestion. Do not use it for hazardous, medical, electronic or battery
waste. Follow your local recycling rules. The heatmap shows where the model looked; it does not prove the answer is right.
"""


@lru_cache(maxsize=2)
def classifier(light):
    return ClassifierV3(light=light)


def photo_problems(im):
    from scipy import ndimage

    a = np.asarray(im.convert("L").resize((256, 192)), float)
    notes = []
    if min(im.size) < 160:
        notes.append("the photo is very small")
    if a.mean() < 55:
        notes.append("it is very dark")
    if (a > 250).mean() > 0.35:
        notes.append("large parts are overexposed")
    if ndimage.laplace(a).var() < 12:
        notes.append("it looks blurred or has very little detail")
    return notes


def percent(v):
    return "over 99%" if v > 0.99 else "under 1%" if v < 0.01 else f"{v:.0%}"


def classify(image, light, tta):
    if image is None:
        return "<div class='answer'>Add a photo to start.</div>", "", None, ""
    from src.members import TTA

    clf = classifier(light)
    clf.views = TTA[4 if tta else 1]
    x = prepare(image)[None]
    start = time.perf_counter()
    p = clf.predict(x)[0]
    ms = (time.perf_counter() - start) * 1000
    k = int(p.argmax())
    order = np.argsort(-p)
    top3 = ", ".join(f"{CLASSES[i]} {percent(p[i])}" for i in order[:3])
    if clf.decide(p) == "unsure":
        head, advice = "Not sure", "Please sort this item by hand."
        conf = f"Best guess: {CLASSES[k]}, only {percent(p[k])} confident. Top three: {top3}"
    else:
        head, advice = CLASSES[k], BIN[CLASSES[k]]
        conf = f"{percent(p[k]).capitalize()} confident. Top three: {top3}"
    problems = photo_problems(image)
    warn = f"<div class='warn'><b>Check the photo:</b> {', '.join(problems)}.</div>" if problems else ""
    unsure = " unsure" if head == "Not sure" else ""
    answer = (f"<div class='answer{unsure}'><div class='label'>{head}</div><div class='conf'>{conf}</div>"
              f"<div class='advice'>{advice}</div>{warn}</div>")
    bars = "<div class='answer'>" + "".join(
        f"<div class='bar{' top' if i == k else ''}'><span>{CLASSES[i]}</span><div class='track'><div class='fill' "
        f"style='width:{p[i] * 100:.1f}%'></div></div><span>{p[i]:.1%}</span></div>" for i in order) + "</div>"
    heat = overlay(image.convert("RGB"), clf.heatmaps(x, np.array([k]))[0])
    return answer, bars, heat, f"Prediction took {ms / 1000:.1f} s on this computer (heatmap not included)."


def build():
    theme = gr.themes.Default(primary_hue="green", neutral_hue="gray", font=["system-ui", "sans-serif"])
    with gr.Blocks(title="NeuroX: Intelligent Waste Classification") as demo:
        gr.Markdown("# NeuroX: Intelligent Waste Classification\nTake or upload a photo of one item to see which bin it belongs in.",
                    elem_id="title")
        with gr.Row():
            with gr.Column(scale=5):
                image = gr.Image(type="pil", label="Photo", height=330, sources=["upload", "webcam", "clipboard"])
                light = gr.Checkbox(label="Use the small, fast model")
                tta = gr.Checkbox(value=True, label="Average four orientations (slower, as tested)")
                go = gr.Button("Classify", variant="primary")
            with gr.Column(scale=6):
                answer = gr.HTML("<div class='answer'>Add a photo to start.</div>")
                bars = gr.HTML()
                speed = gr.Markdown()
                heat = gr.Image(label="Where the model looked (Grad-CAM)", height=300, interactive=False)
        with gr.Accordion("Limits and responsible use", open=False):
            gr.Markdown(NOTES)
        go.click(classify, [image, light, tta], [answer, bars, heat, speed])
        image.upload(classify, [image, light, tta], [answer, bars, heat, speed])
    return demo, theme


if __name__ == "__main__":
    demo, theme = build()
    demo.launch(server_name="127.0.0.1", server_port=int(os.environ.get("PORT", 7860)), theme=theme, css=CSS)
