# NeuroX: Smart Waste Classification

CSI X-Series AI/ML track, PS 1. Classifies a waste photo as cardboard, glass, metal, paper, plastic or trash.

## Status
- [x] Data exploration, data-quality checks, split
- [x] Baselines
- [x] Fine-tuned model with augmentation
- [x] Robustness tests (lighting, blur, rotation, background)
- [ ] Train with varied backgrounds
- [ ] "Unsure" option, Grad-CAM and demo
- [ ] Final test score and PDF report

## Validation results

| Model | Macro F1 | Accuracy |
|---|---|---|
| majority class | 0.064 (0.054 to 0.073) | 0.236 |
| colour histogram | 0.590 (0.535 to 0.638) | 0.604 |
| MobileNetV2 (frozen) | 0.822 (0.775 to 0.862) | 0.837 |
| EfficientNetV2-B0 (fine-tuned) | 0.923 (0.886 to 0.953) | 0.945 |

Brackets show a 95% bootstrap interval. The test split has not been scored.

## Robustness (altered validation photos)

| Condition | Macro F1 | Compare with |
|---|---|---|
| Rotation, 45 to 180 degrees | 0.90 to 0.92 | 0.92 clean |
| Lighting changes | 0.84 to 0.90 | 0.92 clean |
| Heavy blur / heavy noise | 0.79 / 0.73 | 0.92 clean |
| New backgrounds: concrete / grass / wood | 0.76 / 0.69 / 0.63 | 0.85 pasted on a plain surface |

The model is unreliable away from plain backgrounds; wood is often read as cardboard. The changes are synthetic. Details are in `notebooks/03_robustness.ipynb`.

## Run it
```bash
pip install -r requirements.txt
jupyter notebook notebooks/
python -m src.train --backbone efficientnetv2b0   # retrain, about 10 min on 4 CPU cores
```
The trained model is `models/waste_classifier.keras`. It takes 224x224 RGB images with values 0-255 and returns probabilities in alphabetical class order.

The dataset (43 MB) and pretrained weights download on first run. `python -m src.data` rebuilds the split.

## Layout
| Path | Contents |
|---|---|
| `notebooks/` | Analysis, in reading order |
| `src/data.py` | Download, cleaning and split |
| `src/features.py` | Colour histograms and MobileNetV2 features |
| `src/baseline.py` | Baseline models and metrics |
| `src/train.py` | Fine-tuning |
| `src/compare.py` | Compares setups on the same CV folds |
| `src/corruptions.py`, `src/robustness.py` | Altered photo conditions and scoring |
| `data/background_cutouts.csv` | Images with clean cut-outs, chosen by eye |
| `data/splits.csv` | The fixed split; use it for every model |
| `reports/` | Figures and result tables |

## Data decisions
- **Three images removed:** `metal91`, `plastic152` and `plastic332` are exact copies of glass images filed under the wrong class. That leaves 2,524 of 2,527.
- **Near-duplicates stay together:** images with MobileNetV2 cosine similarity above 0.90 always share a split.
- **Split:** about 70/15/15, stratified by class, seed 42.

## Credits
- Dataset: [TrashNet](https://github.com/garythung/trashnet) by Gary Thung and Mindy Yang (MIT licence).
- Pretrained models: MobileNetV2 (Sandler et al., 2018) and EfficientNetV2 (Tan and Le, 2021), ImageNet weights from Keras Applications.
- AI assistance: Claude Code helped write the code and documentation.
