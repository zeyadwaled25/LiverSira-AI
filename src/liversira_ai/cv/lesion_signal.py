"""Does the lesion say something that ordinary liver tissue from the same image does not?

Two crops are cut from every image, one on the lesion and one on other liver tissue, and one model is trained on each.
The tissue model shows how far the classes can be told apart without the lesion. In SMC-LUD that is far, for two
reasons that have nothing to do with the lesion:

- **The scanner.** The two classes come from a different mix of machines. The style of the caliper marks tells the
  machine: ``philips_like`` marks (a cross with a gap in the middle) are on 47% of the measured HCC patients and 89% of
  the measured Hemangioma patients in Train and Validation.
- **The size of the crop.** A crop cut at 1.5 x the lesion and enlarged to 224 pixels is blurrier when the lesion is
  small, the tissue crop too, and HCC lesions are larger.

So the fair question compares HCC and Hemangioma patients from the same scanner family, with lesions of similar size.
The functions here do that from saved probabilities. Probabilities are averaged over a patient's images first.
"""

import json

import numpy as np
import pandas as pd
from scipy.stats import rankdata

N_BOOT = 4000
GAPPED_CROSS = 6  # template of caliper_points: arms from 4 to 10 pixels, upright


def philips_like(point_kinds_json):
    """True if a mark of the image is the gapped cross that Philips (and, in green, Samsung) scanners draw.

    ``point_kinds_json`` is the column of ``lesion_boxes.csv``. On 93 Train and Validation images read by eye, it was
    true for all 15 Philips images of HCC and all 35 of Hemangioma.
    """
    return GAPPED_CROSS in json.loads(point_kinds_json)


def colored_marks(rgb, points, radius=9):
    """True if either mark is drawn in color."""
    spread = rgb.max(2).astype(int) - rgb.min(2)
    bright = rgb.max(2) >= 90
    for x, y in points.round().astype(int):
        patch = np.s_[max(y - radius, 0):y + radius + 1, max(x - radius, 0):x + radius + 1]
        if ((spread[patch] >= 50) & bright[patch]).sum() >= 4:
            return True
    return False


def auc(y, score):
    y, ranks = np.asarray(y, int), rankdata(score)
    n1, n0 = y.sum(), (1 - y).sum()
    return float((ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def grouped_auc(y, score, group):
    """AUC that compares HCC and Hemangioma patients of the same group only."""
    total = pairs = 0
    for g in np.unique(group):
        i = group == g
        n = y[i].sum() * (1 - y[i]).sum()
        if n:
            total, pairs = total + auc(y[i], score[i]) * n, pairs + n
    return total / pairs if pairs else np.nan


def by_patient(patients, is_hcc, size, lesion, tissue):
    """One row per patient: ``y`` (1 for HCC) and the means of ``size``, ``lesion`` and ``tissue`` over the images."""
    frame = pd.DataFrame({"patient": np.asarray(patients), "y": np.asarray(is_hcc, int), "size": np.asarray(size, float),
                          "lesion": np.asarray(lesion, float), "tissue": np.asarray(tissue, float)})
    return frame.groupby("patient").mean()


def compare(table, size_groups=1, seed=0, n_boot=N_BOOT):
    """Lesion AUC, tissue AUC and their difference with a 95% interval; ``table`` comes from ``by_patient``.

    With ``size_groups`` > 1, only patients whose lesions are of similar size are compared with each other. Patients
    are drawn again ``n_boot`` times, HCC and Hemangioma apart, the same draw for both crops.
    """
    label = table["y"].to_numpy(int)
    group = (pd.qcut(table["size"], size_groups, labels=False, duplicates="drop").to_numpy() if size_groups > 1
             else np.zeros(len(table), int))
    lesion, tissue, size = (table[c].to_numpy() for c in ("lesion", "tissue", "size"))
    rng, hcc, hem = np.random.default_rng(seed), np.flatnonzero(label == 1), np.flatnonzero(label == 0)
    draws = [np.r_[rng.choice(hcc, len(hcc)), rng.choice(hem, len(hem))] for _ in range(n_boot)]
    low, high = np.nanpercentile([grouped_auc(label[i], lesion[i], group[i]) - grouped_auc(label[i], tissue[i], group[i])
                                  for i in draws], [2.5, 97.5])
    a, b = grouped_auc(label, lesion, group), grouped_auc(label, tissue, group)
    return {"HCC patients": len(hcc), "Hemangioma patients": len(hem), "size alone": grouped_auc(label, size, group),
            "lesion AUC": a, "tissue AUC": b, "lesion - tissue": a - b, "95% low": low, "95% high": high}
