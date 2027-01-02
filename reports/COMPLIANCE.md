# Competition checklist

Rules from the CSI X-Series AI/ML brief, checked for version 3.

| Rule | Status | Evidence |
|---|---|---|
| Use the linked dataset | Met | Training uses TrashNet only; `tests/test_data.py` checks that training code does not load RealWaste |
| Do not replace the evaluation data | Met | Official scores are on the TrashNet test split. RealWaste is reported separately |
| Stratified split, no near-duplicates across splits where possible | Met, with a disclosure | Groups above 0.90 similarity stay together. 43 test photos are looser lookalikes; the score without them is reported |
| No leakage from validation or test into training | Met | Photos are altered only after splitting; settings come from folds inside the training split |
| Baseline before complex models | Met | Majority class, colour histogram and frozen MobileNetV2 |
| Train and tune on training and validation data only | Met | `src/ensemble.py`, `src/calibrate_v3.py` |
| Do not use hidden test labels | Met | None were sought or used |
| Macro F1, accuracy, per-class precision and recall, confusion matrix | Met | `reports/v3/final/`, notebook 11 |
| Explain preprocessing, augmentation and missing values | Met | Report; there were no missing or unreadable photos |
| Limitations and failure cases | Met | Report, notebook 11 |
| Bonus: lighting, backgrounds, orientation, responsible use | Met | Notebook 10, report |
| Cite datasets, code and pretrained models | Met in the README only | The PDF report has no reference list, so submit the repository with it |
| Do not present estimated savings as measured | Met | Every input is labelled as an assumption |
| State what work was done by the team | Met | Individual project by Kshitij Prakash; AI assistance is stated in the README, not in the PDF report |
| Predictions in the organisers' format | **To check** | `reports/v3/final/submission_v3.csv` uses its own layout because the brief does not give one |

## Disclosures
- The test split was scored three times: once each for versions 1, 2 and 3. No result was used to change a model.
- The first half of RealWaste helped choose version 2. No version 3 choice used RealWaste.
- The version 1 network inside version 3 used the validation split for its own development.
- Four ConvNeXt settings were compared, and one was adopted. Some of its gain may be luck.

## Left for more computing power
- Larger images (320 or 384 pixels) and fine-tuning more of ConvNeXt.
- Retraining the version 1 partner with varied backgrounds, to fix version 3's weak spot.
- Three-seed repeats for version 2; only versions 1 and 3 were repeated.
