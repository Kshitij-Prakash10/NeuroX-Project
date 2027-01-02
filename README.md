# NeuroX: Smart Waste Classification

CSI X-Series AI/ML track, PS 1. An individual project built by **Kshitij Prakash**.

Classifies a waste photo as cardboard, glass, metal, paper, plastic or trash. When it is not confident, it says "unsure" and asks a person to sort the item.

**Submission model: version 3.** The report is [`reports/NeuroX_Final_Report.pdf`](reports/NeuroX_Final_Report.pdf).

## Results

| | Version 1 | Version 2 | **Version 3** |
|---|---|---|---|
| **Test macro F1** (379 photos, primary metric) | 0.897 | 0.898 | **0.929** |
| Test accuracy | 91.8% | 91.8% | **94.7%** |
| Test trash F1 / recall | 0.739 / 0.810 | 0.757 / 0.667 | **0.791 / 0.810** |
| Validation macro F1 (381 photos) | 0.923 | 0.919 | **0.946** |
| 5-fold macro F1 on training photos | 0.916 | 0.917 | **0.952** |
| New backgrounds, macro F1 (altered validation photos) | 0.694 | **0.868** | 0.838 |
| Landfill photos, macro F1 ([RealWaste](https://github.com/sam-single/realwaste), 3,587, check only) | 0.456 | 0.523 | **0.555** |
| Files in this repository | 25 MB | 61 MB | 75 MB, plus a 351 MB download |
| Time per photo, 4 CPU cores | 0.13 s | 0.28 s | 1.4 s |

- **Test gain over version 2:** 0.031, with a 95% interval of 0.000 to 0.063.
- **Test split use:** scored once for each version, never used to choose anything.
- **5-fold scores** include the settings chosen on those folds, so trust the test score more.

**Not ready for unattended bins.** On real landfill photos version 3 is right about 60% of the time. Version 2 is the better choice where speed or unusual backgrounds matter most.

## Quick start

```bash
pip install -r requirements.txt
```
```bash
python app/app.py
```
Then open http://127.0.0.1:7860. Photos stay on your computer. The first run downloads ImageNet weights (351 MB).

Classify photos from the command line:
```bash
python -m src.predict_v3 photo.jpg --out heatmaps
```
Add `--light` for the small, fast model, `--tta 1` for a single view, or `--csv predictions.csv` for the submission format.

## How version 3 works
1. The photo is resized to 224x224 and flipped or rotated into four views.
2. Two networks score every view: a ConvNeXt-Base with a retrained last stage, and the version 1 EfficientNetV2-B0. Both started from ImageNet weights and were trained only on TrashNet training photos.
3. Their probabilities are averaged 50/50.
4. Temperature scaling turns them into honest confidence values. Below 0.62 the answer is "unsure".

All choices were made with 5-fold cross-validation inside the training split. Settings are in `configs/v3.json` and `models/v3/config.json`.

## Reproduce

The dataset (43 MB) downloads on first use. Times are for 4 CPU cores.

| Step | Command | Approximate time |
|---|---|---|
| Checks | `python -m pytest tests` | 2 min |
| Data audit | `python -m src.audit` then `python -m src.lookalikes` | 10 min |
| Feature bank | `python -m src.bank` | 1 h |
| Cross-validation | `python -m src.cross_validate v1_b0 v2_b0 v2_b2 v3_b0 v3_b2 v3_convnext` | several hours, resumes by fold |
| Choose the model | `python -m src.ensemble`, then `python -m src.calibrate_v3` | 20 min |
| Train version 3 | `python -m src.final_v3 v3_convnext` | 9 min |
| Evaluate | `python -m src.evaluate_v3 val robustness` | 1 h 45 min |
| Figures and report | `python -m src.figures_v3`, then `python -m src.build_report` | 1 min |

`src.evaluate_v3 test` refuses to run again once `reports/v3/final/test_run.json` exists. RealWaste must be downloaded by hand; the steps are in `src/external.py`.

Versions 1 and 2 still work: `python -m src.predict photo.jpg`. Retrain them with `python -m src.train --backbone efficientnetv2b0`, or `python -m src.augment` followed by `python -m src.train --backbone efficientnetv2b2 --expanded`.

## Layout

| Path | Contents |
|---|---|
| `notebooks/01` to `07` | Versions 1 and 2, in reading order |
| `notebooks/08` to `11` | Version 3: data audit, model choice, robustness, final results |
| `app/app.py` | Demo app |
| `src/data.py`, `src/audit.py`, `src/lookalikes.py` | Data cleaning, split and leakage checks |
| `src/views.py`, `src/bank.py`, `src/sampler.py`, `src/losses.py`, `src/convnext.py` | Version 3 training |
| `src/cross_validate.py`, `src/ensemble.py`, `src/calibrate_v3.py` | Cross-validation and model choice |
| `src/predict_v3.py`, `src/evaluate_v3.py`, `src/explain_v3.py` | Prediction, scoring and heatmaps |
| `src/sustainability.py` | Impact estimate; every input is an assumption |
| `models/v3/` | Version 3 weights and frozen settings |
| `data/splits.csv` | The fixed split, used by every version |
| `reports/v3/` | All version 3 results |
| [`reports/COMPLIANCE.md`](reports/COMPLIANCE.md) | Competition rules, checked one by one |

Test predictions for submission: `reports/v3/final/submission_v3.csv`.

## Data decisions
- **Three photos removed:** `metal91`, `plastic152` and `plastic332` are exact copies of glass photos filed under the wrong class. That leaves 2,524 of 2,527.
- **Split:** about 70/15/15, stratified by class, with near-duplicates kept together.
- **Remaining lookalikes:** 43 test photos resemble a training photo. Without them, version 3 scores 0.922.

## Credits
- Dataset: [TrashNet](https://github.com/garythung/trashnet) by Gary Thung and Mindy Yang (MIT licence).
- External check: RealWaste by Single, Iranmanesh and Raad (2023), CC BY-NC-SA 4.0. Its photos are not included here and were never used for training.
- Pretrained models, ImageNet weights from Keras Applications: MobileNetV2 (Sandler et al., 2018), EfficientNetV2 (Tan and Le, 2021), ConvNeXt (Liu et al., 2022).
- Methods: Grad-CAM (Selvaraju et al., 2017), temperature scaling (Guo et al., 2017).
- AI assistance: Claude Code wrote much of the code and documentation and ran the experiments, directed by Kshitij Prakash.
