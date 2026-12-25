# NeuroX: Smart Waste Classification

CSI X-Series AI/ML track, PS 1. Classifies a waste photo as cardboard, glass, metal, paper, plastic or trash.

## Status
- [x] Data exploration, data-quality checks, split
- [x] Baselines
- [ ] Fine-tuned model with augmentation
- [ ] Robustness tests (lighting, blur, rotation, background)
- [ ] "Unsure" option, Grad-CAM and demo
- [ ] Final test score and PDF report

## Validation results

| Model | Macro F1 | Accuracy |
|---|---|---|
| majority class | 0.064 (0.054 to 0.073) | 0.236 |
| colour histogram | 0.590 (0.535 to 0.638) | 0.604 |
| MobileNetV2 (frozen) | 0.822 (0.775 to 0.862) | 0.837 |

Brackets show a 95% bootstrap interval. The test split has not been scored.

## Run it
```bash
pip install -r requirements.txt
jupyter notebook notebooks/01_eda_and_baseline.ipynb
```
The dataset (43 MB) and MobileNetV2 weights download on first run. `python -m src.data` rebuilds the split.

## Layout
| Path | Contents |
|---|---|
| `notebooks/` | Analysis, in reading order |
| `src/data.py` | Download, cleaning and split |
| `src/features.py` | Colour histograms and MobileNetV2 features |
| `src/baseline.py` | Baseline models and metrics |
| `data/splits.csv` | The fixed split; use it for every model |
| `reports/` | Figures and result tables |

## Data decisions
- **Three images removed:** `metal91`, `plastic152` and `plastic332` are exact copies of glass images filed under the wrong class. That leaves 2,524 of 2,527.
- **Near-duplicates stay together:** images with MobileNetV2 cosine similarity above 0.90 always share a split.
- **Split:** about 70/15/15, stratified by class, seed 42.

## Credits
- Dataset: [TrashNet](https://github.com/garythung/trashnet) by Gary Thung and Mindy Yang (MIT licence).
- Pretrained model: MobileNetV2 (Sandler et al., 2018), ImageNet weights from Keras Applications.
- AI assistance: Claude Code helped write the code and documentation.
