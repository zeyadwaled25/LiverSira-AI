# Model card: SMC-LUD HCC vs Hemangioma, full image (`square_layer4_rrc`) — DRAFT

Status: **draft, 1 December 2026; what was learned later was added on 28 December 2026.** Training and calibration are done, the model is frozen, and the single Test evaluation has been run. The model itself has not changed. The results with charts: [notebook 2](../../notebooks/cv/02_classifier.ipynb).

> **The model failed the aspect-ratio acceptance test on Test: 11.3% of Test images change class under the aspect swap, above the 10% gate.** It passed that gate on Validation (8.3%), which is how it was selected. It is reported as it is; nothing was changed after the Test run.

## What it is

- **Task:** from one liver ultrasound B-mode image, the probability that the focal lesion is **HCC** rather than **Hemangioma**. It is a two-class model, so it has no "other" or "normal" output.
- **Input:** the full image as the user uploads it, with no lesion box or any other input.
- **Model:** the mean of 3 ResNet-18 models (ImageNet weights; layer4 and the head trained, BatchNorm frozen), seeds 0, 1 and 2, all from config [`configs/cv/square_layer4_rrc.yaml`](../../configs/cv/square_layer4_rrc.yaml). The final model is exactly these three seeds.
- **Code:** [`scripts/cv/train.py`](../../scripts/cv/train.py), [`scripts/cv/audit.py`](../../scripts/cv/audit.py), [`scripts/cv/calibrate.py`](../../scripts/cv/calibrate.py).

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

[`scripts/cv/evaluate_test.py`](../../scripts/cv/evaluate_test.py) checks these hashes before it opens Test and stops if any differs.

## Using the model

```python
from liversira_ai.cv.inference import predict
result = predict("image.png", gradcam=False)
# {"status": "ok", "decision": "HCC" | "Hemangioma", "p_hcc": 0.97, "threshold": 0.362, "warning": None, "note": ...}
```

```
python scripts/cv/predict.py image.png [--gradcam overlay.png]
python scripts/cv/export_torchscript.py
```

- **Implementation:** [`liversira_ai.cv.inference`](../../src/liversira_ai/cv/inference.py) follows the inference recipe above. It checks the checkpoint hashes against `calibration.json` when it loads them. If the Git LFS files have not been pulled (`git lfs pull`), loading fails with an error.
- **Input check:** if more than 0.5% of the pixels are strongly colored (channel spread ≥ 60, `MAX_COLORED_FRACTION` in `calipers.py`), the result is `status: "rejected"` with a warning and no class. This catches CEUS and Doppler with visible flow. **Sparse color Doppler can pass.** A few colored flow dots (about 0.3% of the pixels) look like a B-mode frame with colored markers. Train itself is not pure B-mode: it holds 9 CEUS frames from two HCC patients (HCC_1428, HCC_1434) and a few Doppler frames, and the check would reject 13 of the 2,399 Train and Validation images.
- **Grad-CAM** (`gradcam=True`): the mean over the three seeds for the predicted class, on the 224 × 224 input, with a note that it is an illustration only. **It is not shown to users in the app.** Its mass falls on the edges of the ultrasound fan, not on the lesion (limitation 3), so it would suggest an explanation the model does not have. It stays available for development and auditing only.
- **TorchScript:** [`scripts/cv/export_torchscript.py`](../../scripts/cv/export_torchscript.py) writes `ensemble_torchscript.pt`. It takes N × 3 × 224 × 224 tensors and returns the calibrated P(HCC); preprocessing and the threshold stay outside the exported model.
  - The model is traced, because `torch.jit.script` does not support Python 3.14.
  - On 30 Validation images the exported output equals the eager one (maximum difference 0).
  - `tests/test_cv_inference.py` checks that equality.
- **CPU vs GPU:** calibration and the Test run used the GPU, where convolutions run in TF32 by default. On the CPU, P(HCC) differs from those recorded values by up to about 3 × 10⁻⁴, which can change a decision only very close to the threshold.

- **Images with measuring marks are accepted.** The same 151 Validation images were scored with and without marks. One decision changed (0 of 43 HCC, 1 of 108 Hemangioma); at most 5% per class was allowed (27 December 2026).

## Data

SMC-LUD, patient-level split `patient_split_v1`: no patient appears in two splits.

| | HCC images / patients | Hemangioma images / patients |
|---|---|---|
| Train | 930 / 295 | 840 / 226 |
| Validation | 332 / 84 | 297 / 65 |
| Test | 127 / 42 | 130 / 32 |

It is a single public dataset, but the two classes were not collected in the same way:

- **Scanners:** 47% of the measured HCC patients and 89% of the measured Hemangioma patients were scanned on machines with Philips- or Samsung-style marks ([notebook 4](../../notebooks/cv/04_lesion_signal.ipynb)).
- **Files:** every HCC image is 512 × 512, and no Hemangioma image is ([notebook 1](../../notebooks/cv/01_data_and_shortcuts.ipynb)).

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

## Test results (single run, 1 December 2026)

The run was made once with the frozen model; the hashes matched. Nothing was changed after it. Its code is [`scripts/cv/evaluate_test.py`](../../scripts/cv/evaluate_test.py). Full output: [`results/cv/test_results.json`](../../results/cv/test_results.json).

Test: 257 images, 74 patients (HCC 127 / 42, Hemangioma 130 / 32).

| | value |
|---|---|
| **Image level, app threshold 0.362 (primary): HCC sensitivity** | **122/127 = 96.1% [90.8%, 100%]** |
| **Image level: specificity** | **128/130 = 98.5% [96.9%, 100%]** |
| Image level: accuracy / PPV / NPV / AUC | 97.3% [94.6%, 99.6%] / 98.4% / 96.2% / 0.998 [0.995, 1.000] |
| Image log loss / ECE | 0.079 / 0.041 |
| Patient level, threshold 0.243 | 42/42 HCC, 32/32 Hemangioma, AUC 1.000 |
| Aspect swap, images flipped (0.5 uncalibrated: the gate's definition) | **11.3%**: above the 10% gate (Validation 8.3%) |
| Aspect swap, images flipped at the app threshold | 12.1% |
| Four 32 × 32 corners only, patient AUC | **0.972** [0.938, 0.995] |

- The primary result matches Validation (96.7% / 99.3%). The 95% HCC sensitivity target is met as a point estimate, but its interval reaches down to 90.8%.
- **Patient-level 100%:** with 0 errors, the one-sided 95% lower bounds are about 92.9% sensitivity and 90.6% specificity.
- **The model fails the aspect-ratio acceptance test on Test: 11.3% of images flip, above the 10% gate.** It passed narrowly on Validation (8.3%).
- **The corners still carry the class.** Test comes from the same source as Train and Validation, so its high scores do not rule out source recognition (limitations 1–2).

## Known limitations: read before any use

1. **The aspect-swap test passed narrowly on Validation and failed on Test.**
   - In this test, each HCC frame is cropped to the Hemangioma median aspect ratio and each Hemangioma frame to a square.
   - The ensemble's prediction then changes on **8.3%** of Validation images, under the 10% gate.
   - Two of the three seeds alone change on **12.9%** and would fail; the third changes on 8.0%.
   - **On Test the ensemble flips 11.3% of images, above the gate.** The narrow Validation pass did not hold.
   - Frame shape still carries part of the decision.
2. **The four 32 × 32 image corners alone separate the classes with patient AUC 0.989 on Validation and 0.972 on Test.**
   - The corners contain no lesion, so the model can identify the class from the image frame (the scanner and acquisition fingerprint), not from the lesion.
   - This is the highest corner score of every model tested; removing the aspect cue did not remove the fingerprint.
   - The Validation AUC therefore cannot be read as evidence that the model recognizes HCC or Hemangioma tissue.
   - Whether this model uses the lesion at all is part 2 of [`scripts/cv/same_scanner_test.py`](../../scripts/cv/same_scanner_test.py), which has not been run yet.
3. **Grad-CAM is at chance level.**
   - On 422 Hemangioma frames with a caliper-derived lesion box, the Grad-CAM mass inside the box is:
     - Validation: 0.168, where a uniform map would give 0.175.
     - Train: 0.180, where a uniform map would give 0.188.
   - The model's attention is not on the lesion: the map concentrates on the edges of the ultrasound fan.
   - **For this reason Grad-CAM is not shown to users in the app.**
4. **The model has not been tested on external data.**
   - All results come from SMC-LUD, a single source.
   - On images from another hospital, scanner or protocol, performance is unknown and may collapse, because limitations 1–2 indicate that the model relies on source features.
5. **It is a two-class model.** A normal liver, metastasis, cyst, FNH or any other lesion still gets an HCC-or-Hemangioma answer.
6. **The app scores one image.** Its threshold (0.362) was set on single images. Averaging several images of one patient is more accurate on Validation (98.8% against 96.7% sensitivity), but the app does not do it.

7. **The input check is a color count, not a modality classifier.** Sparse Doppler, unusual overlays or non-liver images pass it.
8. **The TorchScript export may break on Python 3.14.** torch warns that `torch.jit.trace` is not supported on Python 3.14+ and may break. The export and its equality test pass today, but a later torch version may not support them. The alternatives are `torch.export`, or an older Python for the deployment environment.

## Intended use

Research and demonstration within the LiverSira AI graduation project only. **It is not a medical device and not for clinical decisions.** Any output shown in the app should carry the limitations above.

## Provenance

- **Training commit:** `2f8e049` (the checkpoints record their own commit). **Frozen model:** `cf55862`.
- **Calibration:** `models/cv/square_layer4_rrc/calibration.json`.
- **Test split:** not loaded for training, selection or calibration.
