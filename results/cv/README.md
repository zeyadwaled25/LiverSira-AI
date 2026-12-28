# CV results

What every file holds and which notebook shows it. The files up to 28 December 2026 were copied by a program from the outputs of the old notebooks ([archive](https://github.com/zeyadwaled25/LiverSira-AI/tree/c55e3341ce0f7edf9ed882cfb35c16910e8838c8/notebooks/cv)) or from Google Drive, so no number was typed by hand. Newer files are written by the scripts.

"Probabilities" are the model's P(HCC) for each image, so every AUC and interval can be computed again.

| File | What it holds | Made by | Shown in |
|---|---|---|---|
| `test_results.json` | **the only Test run of the app's model (C2)**, 1 December 2026 | `scripts/cv/evaluate_test.py`, which refuses to run again | [notebook 2](../../notebooks/cv/02_classifier.ipynb) |
| `shortcuts/split.json` | images and patients in Train, Validation and Test | | [notebook 1](../../notebooks/cv/01_data_and_shortcuts.ipynb) |
| `shortcuts/probes.csv` | how well simple inputs without the lesion tell the class | `scripts/cv/shortcut_probes.py` | notebook 1 |
| `shortcuts/checks.json` | the same for black corners only | `scripts/cv/shortcut_probes.py` | notebook 1 |
| `classifier/experiments.csv` | the five setups, each run and the three runs together | `scripts/cv/train.py`, `audit.py` | notebook 2 |
| `classifier/c2_with_and_without_marks.csv` | C2 on 151 Validation images, with and without measuring marks | archive: notebook 12 | notebook 2 |
| `classifier/baseline_*` | the first baseline: training, its Test score of 24 November 2026, and marks against no marks | archive: notebook 05, Drive 05 and 06 | notebook 2 |
| `lesion_boxes/v6_summary.json` | the lesion-box data set: kept and rejected images, accuracy of the marks reader | `scripts/cv/build_lesion_boxes.py` | [notebook 3](../../notebooks/cv/03_lesion_boxes.ipynb) |
| `lesion_boxes/first_mark_detector.json` | the first mark detector and why its plan was stopped | archive: notebook 07 | notebook 3 |
| `lesion_boxes/pixel_size.json` | can the size be given in millimeters? (no) | archive: Drive, Task 2 part B | notebook 3 |
| `lesion_signal/inner_crops.json` | lesion against other tissue, crops inside the lesion | archive: notebook 08 | [notebook 4](../../notebooks/cv/04_lesion_signal.ipynb) |
| `lesion_signal/discs_probabilities.csv` | the same with the lesion's border; the marks lie under gray discs | archive: notebook 11, with border | notebook 4 |
| `lesion_signal/clean_images_probabilities.csv` | the same on images without marks | archive: notebook 11, clean images | notebook 4 |
| `lesion_signal/scanner_groups.csv` | for each image of the last two: are its marks of the Philips or Samsung kind, and how large is the image? | `lesion_signal.philips_like` | notebook 4 |
| `lesion_signal/scanner_by_class.json` | the same, counted by patient | `lesion_signal.philips_like` | notebook 4 |
| `lesion_signal/same_scanner/` | **not there yet:** the test that decides whether the lesion has its own signal | `scripts/cv/same_scanner_test.py` | notebook 4 |
| `lesion_detector/v3_*` | detector version 3: its report and each epoch | archive: Drive, Task 2 part C | [notebook 5](../../notebooks/cv/05_lesion_detector.ipynb) |
| `lesion_detector/v4_*` | detector version 4: its report, training, every predicted box, and the true boxes of the 151 clean Validation images | `scripts/cv/train_lesion_detector.py` | notebook 5 |
| `lesion_detector/location_val.*`, `location_test.*` | **not there yet:** how often the app's lesion box is right | `scripts/cv/evaluate_lesion_location.py` | notebook 5 |
| `preprocessing_report.md` | the first preprocessing, which is no longer used | | |

Paths inside the files start at `original_data`, `patient_split_v1` or `lesion_bbox_dataset_v6` ([data/README.md](../../data/README.md)). Patients appear only under the data set's own numbers, such as `HCC_1171`.
