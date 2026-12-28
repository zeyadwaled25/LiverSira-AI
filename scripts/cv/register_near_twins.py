"""Where each HCC lesion box of ``lesion_bbox_dataset_v6`` falls in the original clean image (Train and Validation only).

    python scripts/cv/register_near_twins.py

In v6 an HCC ``near_twin`` is a clean image of the same frame as a caliper image, but shifted, by up to 51 pixels.
The data set stores it warped onto the caliper image (``near_clean``). To use the original file instead, the box has
to move the other way, and v6 does not store the matrix. This runs v6's own ``register_to_caliper``, with its own
mask, and writes the matrix (caliper x, y -> clean x, y) to ``hcc_registration.csv`` next to ``lesion_boxes.csv``.
It stops if a result differs from the scale, shift or correlation that v6 recorded. Needs the ``cv`` extra.
"""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from liversira_ai.common.paths import CV_PROCESSED_DIR, CV_RAW_DIR
from liversira_ai.cv.caliper_points import detect_caliper_points, scan_roi, to_gray
from liversira_ai.cv.lesion_dataset import overlay_exclusion, read_bgr, register_to_caliper, score_near_candidate

RAW = Path(CV_RAW_DIR) / "original_data"
V6 = Path(CV_PROCESSED_DIR) / "lesion_bbox_dataset_v6"


def register(row):
    caliper, clean = read_bgr(RAW / row.caliper_rel), read_bgr(RAW / row.near_twin_source)
    if caliper.shape != clean.shape:
        raise ValueError(f"{row.near_twin_source}: v6 resizes a clean image of another size first; not handled here.")
    points, marks = detect_caliper_points(caliper)
    inside = cv2.erode(scan_roi(to_gray(caliper)), np.ones((15, 15), np.uint8)) > 0
    valid = inside & ~overlay_exclusion(caliper, points, marks)
    matrix, _ = register_to_caliper(to_gray(caliper), to_gray(clean), valid)
    score = score_near_candidate(caliper, clean, valid)
    error = {"scale": abs(score["scale"] - row.near_scale), "shift": abs(score["shift_px"] - row.near_shift_px),
             "ncc": abs(score["ncc"] - row.near_best_ncc)}
    return {"caliper_rel": row.caliper_rel, "near_twin_source": row.near_twin_source,
            **{f"w{i}{j}": matrix[i, j] for i in range(2) for j in range(3)}}, error


def main():
    boxes = pd.read_csv(V6 / "lesion_boxes.csv")
    boxes = boxes[(boxes["label"] == "HCC") & (boxes["image_source"] == "near_twin") & boxes["split"].isin(["train", "val"])]
    with ThreadPoolExecutor(8) as pool:
        rows, errors = zip(*pool.map(register, boxes.itertuples()))
    worst = pd.DataFrame(errors).max()
    print(f"{len(rows)} images; largest difference from v6:", worst.round(4).to_dict())
    if worst["scale"] > 0.005 or worst["shift"] > 0.5 or worst["ncc"] > 0.005:
        raise SystemExit("The matrices do not reproduce v6; nothing was written.")
    pd.DataFrame(rows).to_csv(V6 / "hcc_registration.csv", index=False)


if __name__ == "__main__":
    main()
