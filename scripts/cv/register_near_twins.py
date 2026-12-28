# /// script
# requires-python = ">=3.12"
# dependencies = ["matplotlib", "numpy", "opencv-python-headless", "pandas", "pillow"]
# ///
"""Where each v6 HCC lesion box falls in the original clean image (Train and Validation only).

    uv run scripts/cv/register_near_twins.py path/to/09_task2_partA_lesion_bbox_data_prep_v6_automatic.ipynb

In ``lesion_bbox_dataset_v6`` an HCC ``near_twin`` is a clean image of the same
frame as a caliper image, but shifted, by up to 51 pixels. The dataset stores it
warped onto the caliper image (``near_clean``). To use the original file instead,
the box has to move the other way, and v6 does not store the matrix. This runs
the v6 notebook's own ``register_to_caliper``, with its own mask, and writes the
matrix (caliper x, y -> clean x, y) to ``hcc_registration.csv`` next to
``lesion_boxes.csv``. It stops if a result differs from the scale, shift or
correlation that v6 recorded. OpenCV is needed only here, so it is not a
dependency of the project.
"""

import json
import sys
import types
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from liversira_ai.common.paths import CV_PROCESSED_DIR, CV_RAW_DIR  # noqa: E402

RAW = Path(CV_RAW_DIR) / "original_data"
V6 = Path(CV_PROCESSED_DIR) / "lesion_bbox_dataset_v6"


def load_v6_code(notebook):
    """The functions of the v6 notebook, from the cell that defines ``register_to_caliper``."""
    cells = json.loads(Path(notebook).read_text(encoding="utf-8"))["cells"]
    source = next(s for c in cells if "def register_to_caliper(" in (s := "".join(c["source"])))
    module = types.ModuleType("v6")
    sys.modules["v6"] = module
    exec(compile(source, str(notebook), "exec"), module.__dict__)
    return module


def register(v6, row):
    caliper, clean = v6.read_bgr(RAW / row.caliper_rel), v6.read_bgr(RAW / row.near_twin_source)
    if caliper.shape != clean.shape:
        raise ValueError(f"{row.near_twin_source}: v6 resizes a clean image of another size first; not handled here.")
    points, marks = v6.detect_caliper_points(caliper)
    inside = cv2.erode(v6.scan_roi(v6.to_gray(caliper)), np.ones((15, 15), np.uint8)) > 0
    valid = inside & ~v6.overlay_exclusion(caliper, points, marks)
    matrix, _ = v6.register_to_caliper(v6.to_gray(caliper), v6.to_gray(clean), valid)
    score = v6.score_near_candidate(caliper, clean, valid)
    error = {"scale": abs(score["scale"] - row.near_scale), "shift": abs(score["shift_px"] - row.near_shift_px),
             "ncc": abs(score["ncc"] - row.near_best_ncc)}
    return {"caliper_rel": row.caliper_rel, "near_twin_source": row.near_twin_source,
            **{f"w{i}{j}": matrix[i, j] for i in range(2) for j in range(3)}}, error


def main():
    v6 = load_v6_code(sys.argv[1])
    boxes = pd.read_csv(V6 / "lesion_boxes.csv")
    boxes = boxes[(boxes["label"] == "HCC") & (boxes["image_source"] == "near_twin") & boxes["split"].isin(["train", "val"])]
    with ThreadPoolExecutor(8) as pool:
        rows, errors = zip(*pool.map(lambda row: register(v6, row), boxes.itertuples()))
    worst = pd.DataFrame(errors).max()
    print(f"{len(rows)} images; largest difference from v6:", worst.round(4).to_dict())
    if worst["scale"] > 0.005 or worst["shift"] > 0.5 or worst["ncc"] > 0.005:
        raise SystemExit("The matrices do not reproduce v6; nothing was written.")
    pd.DataFrame(rows).to_csv(V6 / "hcc_registration.csv", index=False)


if __name__ == "__main__":
    main()
