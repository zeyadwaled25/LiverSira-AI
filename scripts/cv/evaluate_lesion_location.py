"""Check the app's answer to "where is the lesion" (``liversira_ai.cv.lesion_location``) on images with a known place.

    python scripts/cv/evaluate_lesion_location.py                                    # Validation
    python scripts/cv/evaluate_lesion_location.py --split test --approved-by "NAME"  # once, with the supervisor's approval

Three questions, each on the images of one split:

- **Images without marks, lesion place known** (the clean images of ``lesion_bbox_dataset_v6``): how many get a box
  from the three models, and how many of those boxes are right (IoU >= 0.5)?
- **Images with marks**: does the reader of the marks, alone, find the box of the data set? For images that have a
  clean copy the data set's box was found with the help of that copy, so this is a real test of the reader.
- **All images without marks** of ``patient_split_v1``: in how many does the reader see marks that are not there?

**Rule for showing the models' box to users**, fixed on 28 December 2026 before this script ran on real images: on
images that were never used before, in each class, at least 70% of the shown boxes are right (the limit of v4's rule)
and at least half of the images get a box. Validation cannot decide it, because the idea came from Validation. If the
rule passes on Test, set ``show_model_box`` to true in ``models/cv/lesion_frcnn_v4/detector.json``.

Test stays closed without ``--approved-by``, and its result is never written twice. Writes
``results/cv/lesion_detector/location_<split>.json`` and ``.csv``.
"""

import argparse
import datetime
import json
from pathlib import Path

import numpy as np
import pandas as pd

from liversira_ai.common.paths import CV_PROCESSED_DIR, CV_RAW_DIR, ROOT
from liversira_ai.common.provenance import git_commit
from liversira_ai.cv.caliper_points import box_from_marks
from liversira_ai.cv.lesion_detector import CLASSES, CLEAN_SOURCES, load_tables
from liversira_ai.cv.lesion_location import Locator, score_answer, summarize_answers
from liversira_ai.cv.mark_erasing import read_rgb

MIN_RIGHT, MIN_SHOWN = 0.70, 0.50
DATA = Path(CV_PROCESSED_DIR) / "lesion_bbox_dataset_v6"
RAW = Path(CV_RAW_DIR) / "original_data"
SPLIT = Path(CV_PROCESSED_DIR) / "patient_split_v1"
OUT = ROOT / "results" / "cv" / "lesion_detector"


def row(r, path, boxes, answer):
    """One line of the table: what the app answered for an image, and whether its box is right."""
    return {"label": r["label"], "patient_group_id": r["patient_group_id"], "image": path, "status": answer["status"],
            "source": answer["source"], "reason": answer["reason"], "box": json.dumps(answer["box"]), **score_answer(answer["box"], boxes)}


def passes(result):
    return all(c in result and result[c]["share_shown"] >= MIN_SHOWN and (result[c]["share_right"] or 0) >= MIN_RIGHT
               for c in CLASSES)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--approved-by", help="who approved opening Test for the lesion box")
    args = parser.parse_args()
    target = OUT / f"location_{args.split}.json"
    if args.split == "test":
        if not args.approved_by:
            raise SystemExit("Test is closed. Opening it needs the supervisor's approval: --approved-by NAME")
        if target.exists():
            raise SystemExit(f"{target} exists: Test was already used for this question")
    locator = Locator.load()
    if not locator.models:
        raise SystemExit("the detector's weights are missing: copy seed0, seed1 and seed2 to models/cv/lesion_frcnn_v4")

    images = load_tables(DATA, splits=(args.split,))
    clean = images[images["image_source"].isin(CLEAN_SOURCES)]
    without = pd.DataFrame([row(r, r["train_image_rel"], r["boxes"], locator.locate(DATA / r["train_image_rel"]))
                            for _, r in clean.iterrows()])
    marked = pd.read_csv(DATA / "lesion_boxes.csv")
    marked = marked[marked["split"] == args.split]
    with_marks = []
    for _, r in marked.iterrows():
        box, info = box_from_marks(read_rgb(RAW / r["caliper_rel"]))
        answer = {"box": box, "status": "found" if box else "not_sure", "source": "caliper_marks", "reason": info["reason"]}
        with_marks.append({**row(r, r["caliper_rel"], [r[["x_min", "y_min", "x_max", "y_max"]].tolist()], answer),
                           "has_clean_copy": r["image_source"] in CLEAN_SOURCES})
    with_marks = pd.DataFrame(with_marks)
    every = pd.read_csv(SPLIT / "patient_split_metadata.csv")
    every = every[every["split"] == args.split]
    false_marks = np.array([box_from_marks(read_rgb(SPLIT / p.replace("\\", "/")))[1]["n_marks"] for p in every["destination_rel_path"]])

    result = summarize_answers(without)
    report = {
        "split": args.split, "date": datetime.date.today().isoformat(), "approved_by": args.approved_by, "git_commit": git_commit(),
        "images_without_marks": result,
        "images_with_marks_that_have_a_clean_copy": summarize_answers(with_marks[with_marks["has_clean_copy"]]),
        "marks_seen_on_images_without_marks": {"images": len(every), "with_a_mark": int((false_marks > 0).sum()),
                                               "with_two_or_four": int(np.isin(false_marks, (2, 4)).sum())},
        "rule": f"each class: at least {MIN_RIGHT:.0%} of the shown boxes are right and at least {MIN_SHOWN:.0%} of the images get one",
        "passes": passes(result),
    }
    OUT.mkdir(parents=True, exist_ok=True)
    pd.concat([without.assign(kind="without marks"), with_marks.assign(kind="with marks")]).to_csv(target.with_suffix(".csv"), index=False)
    target.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
