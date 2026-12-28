# CV notebooks

HCC against Hemangioma from B-mode liver ultrasound. Read them in this order:

| Notebook | The question it answers |
|---|---|
| [01_data_and_shortcuts](01_data_and_shortcuts.ipynb) | What is in the data, and what gives the class away without the lesion? |
| [02_classifier](02_classifier.ipynb) | How was the app's model (C2) chosen, how good is it, and what are its limits? |
| [03_lesion_boxes](03_lesion_boxes.ipynb) | Where is the lesion, according to the radiologist's marks? |
| [04_lesion_signal](04_lesion_signal.ipynb) | Does the lesion itself tell the two diseases apart? |
| [05_lesion_detector](05_lesion_detector.ipynb) | Can a model find the lesion, and when may the app show its box? |
| [run_on_colab](run_on_colab.ipynb) | Runs one of the long jobs on a Colab GPU ([open in Colab](https://colab.research.google.com/github/zeyadwaled25/LiverSira-AI/blob/main/notebooks/cv/run_on_colab.ipynb)) |

**How they work.** Notebooks 1 to 5 read the saved results in [`results/cv`](../../results/cv/README.md) and draw them. They need no images, no GPU and about a minute. All the code is in [`src/liversira_ai/cv`](../../src/liversira_ai/cv), and the long runs are scripts in [`scripts/cv`](../../scripts/cv).

**After a new run:** put its files in `results/cv`, run the notebook that shows them, and commit both.

**No ultrasound images.** The data set's images may not be published here. The one picture, in notebook 3, is a computer drawing. `tests/test_cv_notebooks.py` checks this.

## Where the old notebooks went

Until 28 December 2026 there were 21 notebooks, 12 here and 9 on Google Drive, and several of them did the same work. They were merged into these five. The old ones are kept, without ultrasound images, in the [archive](https://github.com/zeyadwaled25/LiverSira-AI/tree/c55e3341ce0f7edf9ed882cfb35c16910e8838c8/notebooks/cv): commit `c55e334`.

| Old notebook | Now |
|---|---|
| `04_image_preprocessing` | Notebook 1. Code: `cv/data/preprocessing.py` |
| `05_baseline_training` | Notebook 2, section 6 |
| `06_shortcut_probes` | Notebook 1. Run again: `scripts/cv/shortcut_probes.py` |
| `07_caliper_feasibility` | Notebook 3, section 5. Code: `cv/calipers.py` |
| `08_lesion_vs_tissue`, `11_lesion_with_border_vs_tissue`, `11_lesion_vs_tissue_clean_images` | Notebook 4. Their training code is only in the archive |
| `09_full_image_training` | Notebook 2. Run again: `scripts/cv/train.py`, `audit.py`, `calibrate.py` |
| `10_test_evaluation` | Notebook 2, section 3. Code: `scripts/cv/evaluate_test.py` |
| `12_c2_with_and_without_calipers` | Notebook 2, section 5 |
| `13_lesion_detector_v4` | Notebook 5. Run again: `scripts/cv/train_lesion_detector.py` |
| `14_same_scanner_lesion_signal` | Notebook 4, section 4. Run: `scripts/cv/same_scanner_test.py` |
| Drive: `05_input_guard_caliper_test` | Asked for the first baseline what notebook 2, section 5 answers for C2 |
| Drive: `06_final_test_evaluation`, `06_model_evaluation_and_validation_analysis` | Notebook 2, section 6 |
| Drive: `07_gradcam_visualization` | Notebook 2, section 4. Code: `cv/gradcam.py` |
| Drive: `08_unet_segmentation_feasibility` | Not continued: the data set has no lesion outlines to train a U-Net with |
| Drive: `09_metadata_shortcut_audit` | Notebook 1 |
| Drive: `09_task2_partA_lesion_bbox_data_prep_v6_automatic` | Notebook 3. Run again: `scripts/cv/build_lesion_boxes.py` |
| Drive: `10_task2_partB_pixel_size_check_v2` | Notebook 3, section 6 |
| Drive: `11_task2_partC_lesion_detector_frcnn_v3` | Notebook 5, section 2 |
