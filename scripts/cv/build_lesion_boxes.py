"""Build ``lesion_bbox_dataset_v6``: one lesion box per caliper image, from the radiologists' marks.

    python scripts/cv/build_lesion_boxes.py [--out FOLDER] [--patients 5] [--overwrite]

Reads ``data/raw/cv/SMC-LUD/original_data`` and the patient split, and writes to
``data/processed/cv/SMC-LUD/lesion_bbox_dataset_v6``:

- ``lesion_boxes.csv`` (one row per caliper image), ``lesion_images.csv`` (one row per training image) and ``images/``
- ``rejected.csv``: every image without a box, with the reason
- ``summary.json``, the checks of the mark detector, and ``diagnostics/`` (numbered sheets for a check by eye)

It is the notebook of Task 2, part A (v6), as a script; the steps are in ``liversira_ai.cv.lesion_dataset``.
Patients outside the split are for training only. The diagnosis decides nothing here: the rules are the same for
both classes. The data set takes about 45 minutes with 2 processes. An existing data set is left alone unless
``--overwrite`` is given. Needs the ``cv`` extra (OpenCV and matplotlib).
"""

import argparse
import json
import math
import multiprocessing as mp
import os
import shutil
import time
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as patches  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from liversira_ai.common.paths import CV_PROCESSED_DIR, CV_RAW_DIR  # noqa: E402
from liversira_ai.cv.lesion_dataset import (  # noqa: E402
    CFG, HEM_WITHOUT_TWIN, TRAIN_IMAGE_MODE, load_split_map, merge_boxes_per_image, process_patient, read_bgr,
    standalone_summary,
)

SEED = 42
CLASS_LAYOUT = {"HCC": ("HCC_caliper", "HCC_clean"), "Hemangioma": ("Hem_caliper", "Hem_clean")}
QC_SAMPLES_PER_CLASS = 50


def class_dirs(raw: Path):
    """Caliper and clean folders per class. Accepts '... (wo caliper)' and '... (no caliper)'."""
    out = {}
    for label, (cal, clean_prefix) in CLASS_LAYOUT.items():
        base = raw / label
        cleans = sorted(p for p in base.glob(clean_prefix + "*") if p.is_dir()) if base.is_dir() else []
        out[label] = (base / cal, cleans[0] if cleans else base / (clean_prefix + " (wo caliper)"))
    return out


def draw_qc_grid(rows_df, title, out_path, out_dir, max_images=50, columns=5, show_points=True):
    if rows_df.empty:
        return
    frame = rows_df.sample(n=min(max_images, len(rows_df)), random_state=SEED).reset_index(drop=True)
    nrows = int(math.ceil(len(frame) / columns))
    fig, axes = plt.subplots(nrows, columns, figsize=(columns * 3.2, nrows * 3.0))
    axes = np.atleast_1d(axes).ravel()
    for i, ax in enumerate(axes):
        ax.axis("off")
        if i >= len(frame):
            continue
        r = frame.iloc[i]
        image = cv2.imread(str(out_dir / r["train_image_rel"]))
        if image is None:
            continue
        ax.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        x0, y0, x1, y1 = [float(r[k]) for k in ("x_min", "y_min", "x_max", "y_max")]
        ax.add_patch(patches.Rectangle((x0, y0), x1 - x0, y1 - y0, linewidth=1.5, edgecolor="lime", facecolor="none"))
        if show_points:
            pts = np.array(json.loads(r["points_json"]), float).reshape(-1, 2)
            ax.scatter(pts[:, 0], pts[:, 1], s=10, c="magenta", marker="o", linewidths=0)
        ax.set_title(f"#{i + 1} {r['patient_group_id']} | {r['image_source']}", fontsize=7)
    fig.suptitle(title, fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=110, bbox_inches="tight")
    plt.close(fig)
    # v6: review sheet with the same tile numbers; fill box_ok (y / n) and a note while looking at the montage
    sheet = frame[["label", "patient_group_id", "split", "caliper_rel", "train_image_rel", "image_source",
                   "point_source", "n_marks", "diameter_px"]].copy()
    sheet.insert(0, "tile", np.arange(1, len(sheet) + 1))
    sheet["box_ok"] = ""
    sheet["note"] = ""
    sheet.to_csv(out_path.with_name(out_path.stem.replace("qc_boxes", "qc_review") + ".csv"), index=False)


def draw_near_twin_grid(boxes, raw_root, out_dir, out_path, max_images=24):
    """Caliper frame | registered clean frame | |difference| (x3), box in green. A wrong near twin shows
    tissue edges in the difference panel; a right one shows only the marks and text."""
    sub = boxes[boxes.image_source == "near_twin"]
    if sub.empty:
        return
    frame = sub.sample(n=min(max_images, len(sub)), random_state=SEED).reset_index(drop=True)
    fig, axes = plt.subplots(len(frame), 3, figsize=(9, 3 * len(frame)))
    axes = np.atleast_2d(axes)
    for i, r in frame.iterrows():
        cal = cv2.cvtColor(read_bgr(raw_root / r["caliper_rel"]), cv2.COLOR_BGR2RGB)
        near = cv2.cvtColor(cv2.imread(str(out_dir / r["clean_rel"])), cv2.COLOR_BGR2RGB)
        diff = np.clip(np.abs(cal.astype(np.int16) - near.astype(np.int16)).max(2) * 3, 0, 255).astype(np.uint8)
        x0, y0, x1, y1 = [float(r[k]) for k in ("x_min", "y_min", "x_max", "y_max")]
        for ax, im, t in zip(axes[i], (cal, near, diff), ("caliper", "near twin (registered)", "|diff| x3")):
            ax.imshow(im, cmap="gray" if im.ndim == 2 else None); ax.axis("off")
            ax.add_patch(patches.Rectangle((x0, y0), x1 - x0, y1 - y0, linewidth=1.2, edgecolor="lime", facecolor="none"))
            ax.set_title(f"{r['label']} {r['patient_group_id']} {t}\nncc={r.get('near_best_ncc', np.nan)} "
                         f"box_ncc={r.get('near_box_ncc', np.nan)}", fontsize=6)
    fig.tight_layout()
    fig.savefig(out_path, dpi=90, bbox_inches="tight")
    plt.close(fig)


def draw_rejected_grid(rej_df, raw_root, title, out_path, max_images=25, columns=5):
    if rej_df.empty:
        return
    frame = rej_df.sample(n=min(max_images, len(rej_df)), random_state=SEED).reset_index(drop=True)
    nrows = int(math.ceil(len(frame) / columns))
    fig, axes = plt.subplots(nrows, columns, figsize=(columns * 3.2, nrows * 3.0))
    axes = np.atleast_1d(axes).ravel()
    for i, ax in enumerate(axes):
        ax.axis("off")
        if i >= len(frame):
            continue
        r = frame.iloc[i]
        try:
            ax.imshow(cv2.cvtColor(read_bgr(raw_root / r["caliper_rel"]), cv2.COLOR_BGR2RGB))
        except Exception:
            continue
        pj = r.get("detected_points_json")
        if isinstance(pj, str) and pj:
            pts = np.array(json.loads(pj), float).reshape(-1, 2)
            if len(pts):
                ax.scatter(pts[:, 0], pts[:, 1], s=40, facecolors="none", edgecolors="magenta", linewidths=1)
        ax.set_title(f"{r['patient_group_id']} | {r['reason']}", fontsize=6)
    fig.suptitle(title, fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(out_path, dpi=100, bbox_inches="tight")
    plt.close(fig)


def build(raw_root, metadata_path, out_dir, max_patients=None, workers=1):
    split_map, has_split = load_split_map(metadata_path)
    tasks = []
    for label, (caliper_root, clean_root) in class_dirs(raw_root).items():
        if not caliper_root.is_dir():
            raise FileNotFoundError(f"Missing caliper folder: {caliper_root}")
        patient_dirs = sorted(p for p in caliper_root.iterdir() if p.is_dir())
        patient_dirs = patient_dirs[:max_patients]
        for pdir in patient_dirs:
            pid = pdir.name
            if has_split:
                split, in_split = split_map.get(pid, "train"), pid in split_map  # outside the split -> Train only
            else:
                split, in_split = "unassigned", False
            tasks.append((label, str(pdir), str(clean_root / pid), split, in_split, str(raw_root), str(out_dir), CFG))

    accepted, rejected_rows, eval_rows, status_rows, sa_rows, near_rows = [], [], [], [], [], []
    t0 = time.time()
    with mp.get_context("spawn").Pool(workers, initializer=cv2.setNumThreads, initargs=(1,)) as pool:
        for n, (a, r, e, s, sa, nl) in enumerate(pool.imap_unordered(process_patient, tasks, chunksize=2), 1):
            accepted += a; rejected_rows += r; eval_rows += e; status_rows += s; sa_rows += sa; near_rows += nl
            if n % 50 == 0 or n == len(tasks):
                print(f"{n} of {len(tasks)} patients, {time.time() - t0:.0f} s", flush=True)
    print(f"Processed {len(status_rows)} caliper images from {len(tasks)} patients in {time.time() - t0:.0f}s")

    sort_cols = ["label", "patient_group_id", "caliper_rel"]
    boxes = pd.DataFrame(accepted)
    rejected = pd.DataFrame(rejected_rows)
    statuses = pd.DataFrame(status_rows)
    if not boxes.empty:
        boxes = boxes.sort_values(sort_cols).reset_index(drop=True)
    if not rejected.empty:
        rejected = rejected.sort_values(sort_cols).reset_index(drop=True)

    if boxes.empty:
        boxes.to_csv(out_dir / "lesion_boxes.csv", index=False)
        rejected.to_csv(out_dir / "rejected.csv", index=False)
        raise RuntimeError("No images passed the automatic quality rules. No training dataset was produced.")

    images = merge_boxes_per_image(boxes)

    if has_split:
        for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
            overlap = set(images.loc[images.split == a, "patient_group_id"]) & set(images.loc[images.split == b, "patient_group_id"])
            if overlap:
                raise AssertionError(f"Patient leakage between {a} and {b}: {sorted(overlap)[:10]}")
        outside = boxes[~boxes.in_original_split]
        if not set(outside.split).issubset({"train"}):
            raise AssertionError("Patients outside the original split must be assigned to Train")

    boxes.to_csv(out_dir / "lesion_boxes.csv", index=False)
    images.to_csv(out_dir / "lesion_images.csv", index=False)
    rejected.to_csv(out_dir / "rejected.csv", index=False)
    ev = pd.DataFrame(eval_rows)
    ev.to_csv(out_dir / "detector_eval_on_pairs.csv", index=False)
    sa = pd.DataFrame(sa_rows)
    sa.to_csv(out_dir / "detector_eval_standalone.csv", index=False)
    pd.DataFrame(near_rows).to_csv(out_dir / "near_twin_candidates.csv", index=False)

    # v6: out-of-split audit — every patient outside the split, kept or not
    oos_ids = sorted({(t[0], Path(t[1]).name) for t in tasks if has_split and not t[4]})
    stat = statuses.assign(kept=statuses.status.eq("kept")) if not statuses.empty else statuses
    audit = []
    for label, pid in oos_ids:
        g = stat[(stat.label == label) & (stat.patient_group_id == pid)] if not stat.empty else stat
        audit.append({"label": label, "patient_group_id": pid, "n_caliper_images": int(len(g)),
                      "n_kept": int(g.kept.sum()) if len(g) else 0,
                      "reasons_if_none_kept": "" if (len(g) and g.kept.any()) else
                      json.dumps(g.status.value_counts().to_dict() if len(g) else {"no_images_in_folder": 1})})
    audit = pd.DataFrame(audit, columns=["label", "patient_group_id", "n_caliper_images", "n_kept", "reasons_if_none_kept"])
    audit.to_csv(out_dir / "out_of_split_audit.csv", index=False)
    draw_near_twin_grid(boxes, raw_root, out_dir, out_dir / "diagnostics" / "qc_near_twins.png")

    for label in ("HCC", "Hemangioma"):
        sub = boxes[boxes.label == label]
        draw_qc_grid(sub, f"{label}: {min(QC_SAMPLES_PER_CLASS, len(sub))} random kept boxes (of {len(sub)})",
                     out_dir / "diagnostics" / f"qc_boxes_{label}.png", out_dir, QC_SAMPLES_PER_CLASS)
        rsub = rejected[rejected.label == label] if not rejected.empty else rejected
        draw_rejected_grid(rsub, raw_root, f"{label}: random rejected images (magenta = detected points)",
                           out_dir / "diagnostics" / f"qc_rejected_{label}.png")

    def counts(df, col):
        return {str(l): {str(k): int(v) for k, v in g[col].value_counts().items()} for l, g in df.groupby("label")} if not df.empty else {}

    n_in = statuses.groupby("label").size().to_dict()
    n_keep = boxes.groupby("label").size().to_dict()
    summary = {
        "version": "v6_automatic",
        "raw_root": str(raw_root), "metadata_path": str(metadata_path), "metadata_exists": bool(has_split),
        "ready_for_split_based_training": bool(has_split), "out_dir": str(out_dir),
        "train_image_mode": TRAIN_IMAGE_MODE, "hem_without_twin": HEM_WITHOUT_TWIN,
        "n_input_caliper_images": int(len(statuses)),
        "n_kept_caliper_annotations": int(len(boxes)),
        "n_training_images_after_box_merge": int(len(images)),
        "kept_by_label": {str(k): int(v) for k, v in n_keep.items()},
        "kept_fraction_by_label": {str(k): round(n_keep.get(k, 0) / v, 3) for k, v in n_in.items()},
        "training_images_by_label_split": counts(images, "split"),
        "image_source_by_label": counts(boxes, "image_source"),
        "point_source_by_label": counts(boxes, "point_source"),
        "rejected_by_label_and_reason": counts(rejected, "reason"),
        "twin_reason_by_label": counts(boxes, "twin_reason"),
        "out_of_split_patients_assigned_to_train": int(boxes.loc[~boxes.in_original_split, "patient_group_id"].nunique()) if has_split else None,
        "out_of_split_audit": ({"patients_total": int(len(audit)),
                                "patients_with_kept_image": int((audit.n_kept > 0).sum()),
                                "patients_with_no_kept_image": int((audit.n_kept == 0).sum()),
                                "by_label_total": {str(k): int(v) for k, v in audit.label.value_counts().items()}}
                               if has_split else None),
        "near_twin_by_label_split": (counts(boxes[boxes.image_source == "near_twin"].assign(_s=lambda d: d.split), "_s")
                                     if (boxes.image_source == "near_twin").any() else {}),
        "near_reason_by_label": counts(boxes, "near_reason") if "near_reason" in boxes else {},
        "standalone_detector_on_exact_twins": standalone_summary(sa),
        "mask_check_on_twins": ({"n": int(ev["mask_recall"].notna().sum()),
                                 "median_mask_recall": round(float(ev["mask_recall"].median()), 4),
                                 "mean_raw_mae_on_marks": round(float(ev["raw_mae_marks"].mean()), 2),
                                 "mean_inpaint_mae_on_marks": round(float(ev["inpaint_mae_marks"].mean()), 2)}
                                if "mask_recall" in ev else {}),
        "test_evaluation_performed": False,
        "automatic_rejection_policy": "Kept only: 2 caliper points (one diameter) or 4 points forming two crossing "
                                      "diameters of one lesion, consistent marker style/colour, box >=75% inside the image. "
                                      "Doppler/CEUS and every uncertain case is rejected.",
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    print(json.dumps(summary, indent=2, default=str))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--raw", type=Path, default=Path(CV_RAW_DIR) / "original_data", help="folder with HCC/ and Hemangioma/")
    parser.add_argument("--split", type=Path, default=Path(CV_PROCESSED_DIR) / "patient_split_v1" / "patient_split_metadata.csv")
    parser.add_argument("--out", type=Path, default=Path(CV_PROCESSED_DIR) / "lesion_bbox_dataset_v6")
    parser.add_argument("--patients", type=int, help="only the first N patients of each class, for a quick try")
    parser.add_argument("--workers", type=int, default=os.cpu_count() or 2)
    parser.add_argument("--overwrite", action="store_true", help="replace the data set that is already in --out")
    args = parser.parse_args()
    if not all(c.is_dir() and k.is_dir() for c, k in class_dirs(args.raw).values()):
        raise SystemExit(f"{args.raw} has no HCC/ and Hemangioma/ folders with caliper and clean images")
    if (args.out / "lesion_boxes.csv").is_file() and not args.overwrite:
        raise SystemExit(f"{args.out} already holds a data set; give --overwrite to replace it")
    for sub in ["images", "diagnostics"]:
        if (args.out / sub).exists():
            shutil.rmtree(args.out / sub)  # only the folders that this script makes
    for sub in ["images/HCC/inpaint", "images/HCC/clean", "images/Hemangioma/inpaint", "images/Hemangioma/clean", "diagnostics"]:
        (args.out / sub).mkdir(parents=True, exist_ok=True)
    build(args.raw, args.split, args.out, args.patients, args.workers)


if __name__ == "__main__":
    main()
