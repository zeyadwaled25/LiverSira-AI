# Model card: SMC-LUD HCC vs Hemangioma, full image (`square_layer4_rrc`) — DRAFT

Status: **draft, 1 December 2026.** Training and calibration are done, and the model is frozen. The Test evaluation (notebook 10) has not been run yet.

## What it is

- **Task:** from one liver ultrasound B-mode image, the probability that the focal lesion is **HCC** rather than **Hemangioma**. It is a two-class model, so it has no "other" or "normal" output.
- **Input:** the full image as the user uploads it, with no lesion box or any other input.
- **Model:** the mean of 3 ResNet-18 models (ImageNet weights; layer4 and the head trained, BatchNorm frozen), seeds 0, 1 and 2, all from config [`configs/cv/square_layer4_rrc.yaml`](../../configs/cv/square_layer4_rrc.yaml). The final model is exactly these three seeds.
- **Code:** [`scripts/cv/train.py`](../../scripts/cv/train.py), [`scripts/cv/audit.py`](../../scripts/cv/audit.py), [`scripts/cv/calibrate.py`](../../scripts/cv/calibrate.py), [`notebooks/cv/09_full_image_training.ipynb`](../../notebooks/cv/09_full_image_training.ipynb).

## Inference recipe

1. Apply EXIF orientation, convert to RGB, and trim complete near-black border rows and columns (preprocessing v1).
2. Resize to exactly 224 × 224 (stretched, with no crop or padding) and apply ImageNet normalization.
3. For each seed, compute the margin = logit(HCC) − logit(Hemangioma).
4. Compute P(HCC) = the mean over the 3 seeds of `sigmoid(margin / T)`, with **T = 0.901**.
5. Predict **HCC when P(HCC) ≥ 0.362**: the image threshold, used by the app, which scores one uploaded image. It was set on Validation images with this rule: HCC sensitivity ≥ 95%, then the highest specificity, then the higher sensitivity on a tie, midway between two scores. A patient threshold, **0.243**, was set with the same rule on the patient mean of the image probabilities and is kept for reporting only.

## Frozen model (recorded before Test was loaded)

- **Commit:** `cf55862` ("Freeze the C2 model: checkpoints, temperature and both thresholds"). The checkpoints are stored with Git LFS.
- T and the thresholds are read from `calibration.json`: `temperature` 0.900821, `thresholds.image` 0.36177550517959856, `thresholds.patient` 0.24291346058696378, `app_threshold` "image".

| file (`models/cv/square_layer4_rrc/`) | SHA-256 |
|---|---|
| seed0.pt | `28114d035dd31888661b7b508ec335a081bc80b0e206c787e3c507dafbec9dc5` |
| seed1.pt | `aac9fe32bbeccda057bd9c43fb42f4b2fc228add7c78924ffb8fac43f791af95` |
| seed2.pt | `f495eed6bba7fd36eeac7c87e550ab996241fa97aa73d9a7c8dac586d66ae96b` |
| calibration.json | `006b48fdb250d50680c3b13de4674e26f0e694acc811f787b708ea8f9e15af0b` |
| config.yaml | `f1dd7db40ba20a8ab1beaca568baa17c007593fe6957a311fbdb5889c5bdbb5f` |

Notebook 10 checks these hashes before it opens Test and stops if any differs.

## Data

SMC-LUD, patient-level split `patient_split_v1`: no patient appears in two splits.

| | HCC images / patients | Hemangioma images / patients |
|---|---|---|
| Train | 930 / 295 | 840 / 226 |
| Validation | 332 / 84 | 297 / 65 |
| Test | not opened | not opened |

It is a single public dataset, and the source and acquisition protocol are the same for both classes.

## Training and selection

- **Training:** AdamW with learning rate 1e-4 and weight decay 1e-4; batch size 1 with gradient accumulation 4; patient-balanced loss.
- **Augmentation:** `RandomResizedCrop(224, scale=(0.6, 1), ratio=(0.75, 1.33))` on Train only.
- **Epochs:** 23, chosen by 5-fold patient-grouped CV on Train (lowest mean held-out patient log loss, searched up to 40). The CV curve is noisy: held-out log loss moves between 0.051 and 0.228 across epochs, so the chosen epoch is partly noise.
- **Selection between configurations:** there was a mandatory aspect-swap gate (fewer than 10% of Validation images flip), then the lowest CV log loss. Of the five configurations audited, this was the only one to pass the gate.
- **Calibration:** temperature scaling on Validation (patient log loss). The threshold was also set on Validation.

## Performance (Validation, in-sample for T and the thresholds)

| | value |
|---|---|
| Patient AUC (ensemble, T = 1) | 0.9995 [0.997, 1.000] |
| Patient log loss / ECE (T = 0.901) | 0.088 / 0.052 |
| **Image threshold 0.362, on images: HCC sensitivity / specificity** | **321/332 = 96.7% [93.5%, 99.2%] / 295/297 = 99.3% [98.3%, 100%]** |
| Image threshold 0.362, on patients | 82/84 = 97.6% / 65/65 = 100% |
| Patient threshold 0.243, on patients | 83/84 = 98.8% [96.2%, 100%] / 65/65 = 100% |

- Intervals are 95% bootstraps that resample patients.
- With 0 false positives in 65 patients, the one-sided 95% lower bound for patient specificity is about 95.4%.
- These numbers are optimistic, because T and both thresholds were fitted on these same 149 patients.

## Test results

Pending: notebook 10 runs once, with the frozen model above.

## Known limitations: read before any use

1. **The aspect-swap test passed only narrowly.**
   - In this test, each HCC frame is cropped to the Hemangioma median aspect ratio and each Hemangioma frame to a square.
   - The ensemble's prediction then changes on **8.3%** of Validation images, under the 10% gate.
   - Two of the three seeds alone change on **12.9%** and would fail; the third changes on 8.0%.
   - Frame shape still carries part of the decision.
2. **The four 32 × 32 image corners alone separate the classes with patient AUC 0.989.**
   - The corners contain no lesion, so the model can identify the class from the image frame (the scanner and acquisition fingerprint), not from the lesion.
   - This is the highest corner score of every model tested; removing the aspect cue did not remove the fingerprint.
   - The Validation AUC therefore cannot be read as evidence that the model recognizes HCC or Hemangioma tissue.
3. **Grad-CAM is at chance level.**
   - On 422 Hemangioma frames with a caliper-derived lesion box, the Grad-CAM mass inside the box is:
     - Validation: 0.168, where a uniform map would give 0.175.
     - Train: 0.180, where a uniform map would give 0.188.
   - The model's attention is not on the lesion.
4. **The model has not been tested on external data.**
   - All results come from SMC-LUD, a single source.
   - On images from another hospital, scanner or protocol, performance is unknown and may collapse, because limitations 1–2 indicate that the model relies on source features.
5. **It is a two-class model.** A normal liver, metastasis, cyst, FNH or any other lesion still gets an HCC-or-Hemangioma answer.
6. **The app scores one image.** Its threshold (0.362) was set on single images. Averaging several images of one patient is more accurate on Validation (98.8% against 96.7% sensitivity), but the app does not do it.

## Intended use

Research and demonstration within the LiverSira AI graduation project only. **It is not a medical device and not for clinical decisions.** Any output shown in the app should carry the limitations above.

## Provenance

- **Training commit:** `2f8e049` (the checkpoints record their own commit). **Frozen model:** `cf55862`.
- **Calibration:** `models/cv/square_layer4_rrc/calibration.json`.
- **Test split:** not loaded for training, selection or calibration.
