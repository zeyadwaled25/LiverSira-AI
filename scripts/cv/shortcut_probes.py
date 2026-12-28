"""What tells the two classes apart without the lesion? Linear probes on frozen ImageNet features.

    python scripts/cv/shortcut_probes.py [--out FOLDER]

Every input variant of ``liversira_ai.cv.shortcut_probes`` (the image, a blank image of the same size, the four
corners, ...) goes through a frozen ResNet18 once; the features are cached in ``models/cv/feature_cache_v1``. A
logistic head is then trained on Train and scored on Validation by patient, and by 5-fold CV on Train. Test rows are
dropped before any path is built. Writes to ``results/cv/shortcuts``:

- ``probes.csv``: one row per variant, with its difference to the full image on the same patients
- ``checks.json``: the shape alone, the black top corners, their raw pixel values, and the rejected black clamp

The committed files hold the run of 1 December 2026, when this was still a notebook.
``notebooks/cv/01_data_and_shortcuts.ipynb`` shows them.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import roc_auc_score

from liversira_ai.common.paths import CV_PROCESSED_DIR, ROOT
from liversira_ai.cv.data.preprocessing import IMAGENET_MEAN, IMAGENET_STD, PREPROCESSING_VERSION
from liversira_ai.cv.shortcut_probes import (
    VARIANTS, cached_features, fit_predict, grouped_cv_auc, paired_auc_difference, patient_metrics, variant_tensors,
)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
NEAR_BLACK = 10  # mean gray level of a corner that holds no tissue
CLAMP = 10       # the rejected step: every pixel up to this value set to 0


def load_split():
    root = Path(CV_PROCESSED_DIR) / "patient_split_v1"
    metadata = pd.read_csv(root / "patient_split_metadata.csv")
    frame = metadata[metadata["split"].isin(["train", "val"])].reset_index(drop=True)  # Test is dropped here
    frame["path"] = frame["destination_rel_path"].map(lambda v: root / Path(str(v).replace("\\", "/")))
    return frame


def corner_brightness(path):
    mean, std = torch.tensor(IMAGENET_MEAN).view(3, 1, 1), torch.tensor(IMAGENET_STD).view(3, 1, 1)
    return [float(((patch * std + mean) * 255).mean()) for patch in variant_tensors(path, "corners")]


def raw_black_corners(paths, labels):
    """Pixel values of the black top corners in the original files: a flat patch holds one single value."""
    rows = []
    for path, label in zip(paths, labels):
        with Image.open(path) as opened:
            kind = f"{label} {opened.format}"
            gray = np.asarray(opened.convert("L"), dtype=np.int16)
        s = max(8, round(0.06 * min(gray.shape)))
        for patch in (gray[:s, :s], gray[:s, -s:]):
            if patch.mean() <= NEAR_BLACK:
                rows.append({"source": kind, "flat": patch.std() == 0, "max": int(patch.max())})
    table = pd.DataFrame(rows).groupby("source").agg(patches=("flat", "size"), flat_share=("flat", "mean"),
                                                     max_p90=("max", lambda x: np.percentile(x, 90)))
    return table.round(3).to_dict("index")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "cv" / "shortcuts")
    parser.add_argument("--cache", type=Path, default=ROOT / "models" / "cv")
    args = parser.parse_args()
    frame = load_split()
    is_hcc = (frame["label"] == "HCC").to_numpy(dtype=int)
    patients = frame["patient_group_id"].astype(str).to_numpy()
    train, val = (np.flatnonzero(frame["split"] == s) for s in ("train", "val"))
    assert set(patients[train]).isdisjoint(patients[val])
    cache_dir = args.cache / f"feature_cache_{PREPROCESSING_VERSION}"
    cache = {}
    for variant in VARIANTS:
        cache[variant] = cached_features(frame, variant, cache_dir, DEVICE)
        print(f"{variant}: features ready", flush=True)

    rows, val_p = [], {}
    for variant, (features, index, _) in cache.items():
        val_p[variant] = fit_predict(features, index, is_hcc, patients, train, val)
        m, cv = patient_metrics(val_p[variant], is_hcc, patients), grouped_cv_auc(features, index, is_hcc, patients, train)
        row = {"variant": variant, "val_auc": m["auc"], "val_auc_low": m["auc_ci"][0], "val_auc_high": m["auc_ci"][1],
               "val_accuracy": m["accuracy"], "train_cv_auc": cv.mean()}
        if variant != "native":
            d = paired_auc_difference(val_p["native"], val_p[variant], is_hcc, patients)
            row.update(native_minus_variant=d["auc_difference"], difference_low=d["ci"][0], difference_high=d["ci"][1])
        rows.append(row)
    probes = pd.DataFrame(rows).round(4)

    shapes = cache["native"][2]
    by_patient = pd.DataFrame({"hcc": is_hcc[val], "ratio": (shapes[:, 1] / shapes[:, 0])[val], "patient": patients[val]}).groupby("patient").mean()
    features, index, _ = cache["corners"]
    top = np.tile(np.arange(4), len(frame)) < 2  # rows are top-left, top-right, bottom-left, bottom-right per image
    keep = top & (np.concatenate([corner_brightness(p) for p in frame["path"]]) <= NEAR_BLACK)
    kept = np.unique(index[keep])
    clamped = cached_features(frame, "corners", args.cache / f"feature_cache_clamp{CLAMP}", DEVICE, black_clamp=CLAMP)[0]
    black = {}
    for name, f in (("as they are", features), (f"pixels up to {CLAMP} set to 0", clamped)):
        m = patient_metrics(fit_predict(f[keep], index[keep], is_hcc, patients, np.intersect1d(train, kept), np.intersect1d(val, kept)),
                            is_hcc, patients)
        black[name] = {"val_auc": round(m["auc"], 4), "ci": [round(float(x), 3) for x in m["auc_ci"]], "patients": m["patients"]}
    checks = {
        "width_over_height_alone_val_auc": round(roc_auc_score(by_patient["hcc"], 1 / by_patient["ratio"]), 4),
        "black_top_corners": black,
        "raw_black_top_corners_train": raw_black_corners(frame.loc[train, "path"], frame.loc[train, "label"]),
        "test_loaded": False,
    }
    args.out.mkdir(parents=True, exist_ok=True)
    probes.to_csv(args.out / "probes.csv", index=False)
    (args.out / "checks.json").write_text(json.dumps(checks, indent=2), encoding="utf-8")
    print(probes.to_string(index=False))
    print(json.dumps(checks, indent=2))


if __name__ == "__main__":
    main()
