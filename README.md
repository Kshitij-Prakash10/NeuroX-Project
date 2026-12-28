# NeuroX: Smart Waste Classification

CSI X-Series AI/ML track, PS 1. Classifies a waste photo as cardboard, glass, metal, paper, plastic or trash.

## Status
- [x] Data exploration, data-quality checks, split
- [x] Baselines
- [x] Fine-tuned model with augmentation
- [x] Robustness tests (lighting, blur, rotation, background)
- [x] Train with varied backgrounds
- [x] "Unsure" option and Grad-CAM
- [x] Final test score
- [x] External check on RealWaste
- [x] Version 2: expanded training set
- [ ] PDF report and demo

## Results

| Macro F1 | Version 1 | **Version 2 (recommended)** |
|---|---|---|
| TrashNet test split (379 photos, official) | 0.897 | **0.898** (95% interval 0.857 to 0.934) |
| Unseen backgrounds (altered validation photos) | 0.693 | **0.868** |
| Real landfill photos ([RealWaste](https://github.com/sam-single/realwaste), 1,806 held back) | 0.465 | **0.527** |

Version 2 averages two models trained on 6,000 augmented images made from the 1,764 training photos. It was chosen without the test split, which has been scored once per version. Test accuracy is 0.918 for both.

Below 0.72 confidence, version 2 answers "unsure" so a person can sort the item. On the test split it answered 91% of items and got 97% of those right.

**Not ready for real bins:** landfill items are often crushed, dirty or broken, unlike TrashNet's. RealWaste was used for evaluation only. See notebooks 06 and 07.

## Version 1 validation results

| Model | Macro F1 | Accuracy |
|---|---|---|
| majority class | 0.064 (0.054 to 0.073) | 0.236 |
| colour histogram | 0.590 (0.535 to 0.638) | 0.604 |
| MobileNetV2 (frozen) | 0.822 (0.775 to 0.862) | 0.837 |
| EfficientNetV2-B0 (fine-tuned) | 0.923 (0.886 to 0.953) | 0.945 |

Brackets show a 95% bootstrap interval. These were used to develop the model, so quote the test results above.

## Robustness (altered validation photos)

Macro F1 for the two single models trained before version 2:

| Condition | `waste_classifier` | `waste_classifier_backgrounds` |
|---|---|---|
| Clean photos | **0.923** | 0.889 |
| Rotation (average) | **0.910** | 0.881 |
| Lighting (average) | **0.876** | 0.856 |
| Blur, noise, JPEG (average) | **0.838** | 0.807 |
| Unseen backgrounds (average) | 0.693 | **0.819** |

The first model is unreliable away from plain backgrounds; it often reads wood as cardboard. Training with random backgrounds fixes most of that but costs accuracy on clean photos, so both are kept. The changes are synthetic. Details are in notebooks 03 and 04.

## Run it
```bash
pip install -r requirements.txt
jupyter notebook notebooks/
python -m src.augment && python -m src.train --backbone efficientnetv2b2 --expanded   # version 2; repeat with b0
python -m src.predict photo.jpg --out heatmaps   # classify a photo and save its Grad-CAM heatmap
python -m src.train --backbone efficientnetv2b0   # retrain, about 10 min on 4 CPU cores
```
Version 2 is `models/waste_classifier_v2_b0.keras` and `_v2_b2.keras`, averaged by `src/predict.py`. Version 1 is `models/waste_classifier.keras`; `models/waste_classifier_backgrounds.keras` is an earlier experiment. All take 224x224 RGB images with values 0-255 and return probabilities in alphabetical class order.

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
| `src/predict.py` | Classify photos, with "unsure" and Grad-CAM |
| `src/unsure.py`, `src/final_test.py` | Threshold choice and the one-time test |
| `src/augment.py`, `src/select_model.py` | Expanded training set and choice of version 2 |
| `src/external.py` | RealWaste check (download steps inside) |
| `src/backgrounds.py` | Background swapping for training (`src.train --backgrounds`) |
| `src/corruptions.py`, `src/robustness.py`, `src/compare_robustness.py` | Altered photo conditions, scoring and comparison |
| `data/background_cutouts.csv` | Images with clean cut-outs, chosen by eye |
| `data/splits.csv` | The fixed split; use it for every model |
| `reports/` | Figures and result tables |

## Data decisions
- **Three images removed:** `metal91`, `plastic152` and `plastic332` are exact copies of glass images filed under the wrong class. That leaves 2,524 of 2,527.
- **Near-duplicates stay together:** images with MobileNetV2 cosine similarity above 0.90 always share a split.
- **Split:** about 70/15/15, stratified by class, seed 42.

## Credits
- Dataset: [TrashNet](https://github.com/garythung/trashnet) by Gary Thung and Mindy Yang (MIT licence).
- External check: RealWaste by Single, Iranmanesh and Raad (2023), CC BY-NC-SA 4.0. Photos are not included here.
- Pretrained models: MobileNetV2 (Sandler et al., 2018) and EfficientNetV2 (Tan and Le, 2021), ImageNet weights from Keras Applications.
- AI assistance: Claude Code helped write the code and documentation.
