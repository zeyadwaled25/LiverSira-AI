"""Operating-point metrics with patient-resampled 95% intervals (HCC = 1 is the positive class)."""

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

RATES = ("auc", "sensitivity", "specificity", "accuracy", "balanced_accuracy", "ppv", "npv")


def binary_metrics(p, is_hcc, threshold):
    """AUC and the confusion counts and rates at ``p >= threshold`` is HCC."""
    p, y = np.asarray(p, dtype=float), np.asarray(is_hcc, dtype=int)
    pred = p >= threshold
    tp, fn = int((pred & (y == 1)).sum()), int((~pred & (y == 1)).sum())
    fp, tn = int((pred & (y == 0)).sum()), int((~pred & (y == 0)).sum())
    ratio = lambda a, b: a / (a + b) if a + b else float("nan")
    sens, spec = ratio(tp, fn), ratio(tn, fp)
    return {"auc": float(roc_auc_score(y, p)) if 0 < y.sum() < len(y) else float("nan"),
            "sensitivity": sens, "specificity": spec, "accuracy": (tp + tn) / len(y),
            "balanced_accuracy": (sens + spec) / 2, "ppv": ratio(tp, fp), "npv": ratio(tn, fn),
            "tp": tp, "fn": fn, "fp": fp, "tn": tn}


def with_intervals(p, is_hcc, patients, threshold, level, n_boot=2000, seed=0):
    """``binary_metrics`` plus 95% percentile intervals from resampling patients.

    ``level="image"`` scores every image (a drawn patient brings all its images);
    ``level="patient"`` scores the patient mean of the image probabilities.
    """
    frame = pd.DataFrame({"p": np.asarray(p, dtype=float), "y": np.asarray(is_hcc, dtype=int),
                          "patient": np.asarray(patients)})
    if level == "patient":
        frame = frame.groupby("patient").agg(p=("p", "mean"), y=("y", "first")).reset_index()
    elif level != "image":
        raise ValueError(level)
    point = binary_metrics(frame["p"], frame["y"], threshold)
    rows = frame.groupby("patient").indices
    groups = list(rows.values())
    rng = np.random.default_rng(seed)
    draws = []
    for sample in rng.integers(0, len(groups), size=(n_boot, len(groups))):
        index = np.concatenate([groups[g] for g in sample])
        draws.append(binary_metrics(frame["p"].to_numpy()[index], frame["y"].to_numpy()[index], threshold))
    draws = pd.DataFrame(draws)
    point.update({f"{k}_ci": [round(float(x), 4) for x in np.nanpercentile(draws[k], [2.5, 97.5])] for k in RATES})
    point["n"] = len(frame)
    return point
