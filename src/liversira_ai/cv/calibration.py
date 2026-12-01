"""Temperature scaling and the HCC-sensitivity threshold for a seed ensemble.

The ensemble HCC probability of one image is the mean over seeds of
``sigmoid(margin / T)``, where ``margin`` is a seed's logit difference
(HCC - Hemangioma). With ``T = 1`` it is exactly the ensemble of
``scripts/cv/train.py``. A patient's probability is the mean over its images.
"""

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar


def ensemble_probability(margins, temperature=1.0):
    """HCC probability per image from ``margins`` of shape (seeds, images)."""
    return (1 / (1 + np.exp(-np.asarray(margins, dtype=float) / temperature))).mean(axis=0)


def by_patient(image_p, is_hcc, patients):
    """Patient-level (probability, is_hcc), patients in sorted order."""
    frame = pd.DataFrame({"p": image_p, "hcc": np.asarray(is_hcc, dtype=int), "patient": patients})
    grouped = frame.groupby("patient").agg(p=("p", "mean"), hcc=("hcc", "first"))
    return grouped["p"].to_numpy(), grouped["hcc"].to_numpy()


def log_loss(p, is_hcc, eps=1e-7):
    p = np.clip(p, eps, 1 - eps)
    return float(-np.mean(np.where(np.asarray(is_hcc) == 1, np.log(p), np.log(1 - p))))


def fit_temperature(margins, is_hcc, patients, bounds=(0.05, 50.0)):
    """The single T that minimizes the patient-level log loss of the ensemble."""
    def loss(log_t):
        return log_loss(*by_patient(ensemble_probability(margins, np.exp(log_t)), is_hcc, patients))
    result = minimize_scalar(loss, bounds=np.log(bounds), method="bounded", options={"xatol": 1e-6})
    return float(np.exp(result.x))


def sensitivity_threshold(p, is_hcc, target=0.95):
    """Threshold with HCC sensitivity >= ``target`` and the highest specificity; ties go to the higher sensitivity.

    ``p >= threshold`` is HCC. Candidates lie midway between consecutive distinct
    probabilities, so the threshold never sits on a patient.
    """
    p, y = np.asarray(p, dtype=float), np.asarray(is_hcc)
    values = np.unique(p)
    cuts = np.concatenate([[values[0]], (values[:-1] + values[1:]) / 2])
    rates = [((p[y == 1] >= c).mean(), (p[y == 0] < c).mean(), c) for c in cuts]
    sens, spec, cut = max((r for r in rates if r[0] >= target), key=lambda r: (r[1], r[0]))
    return float(cut)


def expected_calibration_error(p, is_hcc, bins=10):
    """ECE with equal-width bins on the HCC probability; also returns the per-bin table."""
    p, y = np.asarray(p, dtype=float), np.asarray(is_hcc, dtype=float)
    index = np.minimum((p * bins).astype(int), bins - 1)
    table = (pd.DataFrame({"bin": index, "p": p, "y": y}).groupby("bin")
             .agg(count=("p", "size"), mean_p=("p", "mean"), frac_hcc=("y", "mean")).reset_index())
    ece = float((table["count"] * (table["mean_p"] - table["frac_hcc"]).abs()).sum() / len(p))
    return ece, table
