"""Temperature scaling and the HCC-sensitivity threshold for a seed ensemble, fitted on Validation.

    python scripts/cv/calibrate.py models/cv/square_layer4_rrc

The model is exactly the ensemble of the directory's ``seed*.pt``. One
temperature T, shared by the seeds, minimizes the patient-level Validation
log loss (``liversira_ai.cv.calibration``). The threshold is the one
on the calibrated patient probability with HCC sensitivity >= 95% and the highest
specificity (ties: higher sensitivity; midway between two patients) on
Validation. Inference must repeat it: per seed margin / T, sigmoid, mean over
seeds (and over a patient's images), HCC when >= threshold.

T and the threshold are both fitted on Validation, so the Validation numbers
here are in-sample. Writes ``calibration.json`` and ``val_margins.csv``. The
Test split is never read.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.cv.audit import hcc_margin, load_model, model_inputs  # noqa: E402

from liversira_ai.common.paths import CV_PROCESSED_DIR  # noqa: E402
from liversira_ai.common.provenance import git_commit, sha256_file  # noqa: E402
from liversira_ai.cv.calibration import (  # noqa: E402
    by_patient, ensemble_probability, expected_calibration_error, fit_temperature, log_loss, sensitivity_threshold,
)

TARGET_SENSITIVITY = 0.95


def scores(p_image, is_hcc, patients, threshold):
    p, y = by_patient(p_image, is_hcc, patients)
    pred, yi = p_image >= threshold, np.asarray(is_hcc)
    return {
        "patient_log_loss": log_loss(p, y), "patient_ece": expected_calibration_error(p, y)[0],
        "image_log_loss": log_loss(p_image, yi), "image_ece": expected_calibration_error(p_image, yi)[0],
        "patient_sensitivity": float((p[y == 1] >= threshold).mean()),
        "patient_specificity": float((p[y == 0] < threshold).mean()),
        "patient_fn": int((p[y == 1] < threshold).sum()), "patient_fp": int((p[y == 0] >= threshold).sum()),
        "image_sensitivity": float(pred[yi == 1].mean()), "image_specificity": float((~pred[yi == 0]).mean()),
    }


def bootstrap(p, y, threshold, n_boot=2000, seed=0):
    """95% patient-bootstrap intervals of sensitivity and specificity at a fixed threshold."""
    rng = np.random.default_rng(seed)
    sens, spec = [], []
    for s in rng.integers(0, len(y), size=(n_boot, len(y))):
        ps, ys = p[s], y[s]
        sens.append((ps[ys == 1] >= threshold).mean())
        spec.append((ps[ys == 0] < threshold).mean())
    return {k: [round(float(x), 4) for x in np.percentile(v, [2.5, 97.5])] for k, v in
            (("patient_sensitivity_ci", sens), ("patient_specificity_ci", spec))}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("model_dir", type=Path)
    model_dir = parser.parse_args().model_dir

    metadata = pd.read_csv(Path(CV_PROCESSED_DIR) / "patient_split_v1" / "patient_split_metadata.csv")
    val = metadata[metadata["split"] == "val"].reset_index(drop=True)
    paths = [Path(CV_PROCESSED_DIR) / "patient_split_v1" / p.replace("\\", "/") for p in val["destination_rel_path"]]
    is_hcc = (val["label"] == "HCC").to_numpy(dtype=int)
    patients = val["patient_group_id"].astype(str).to_numpy()

    checkpoints = sorted(model_dir.glob("seed*.pt"))
    margins = np.empty((len(checkpoints), len(val)))
    for k, path in enumerate(checkpoints):
        model, resize = load_model(path)
        for i, (image, label) in enumerate(zip(paths, val["label"])):
            margins[k, i] = hcc_margin(model, model_inputs(image, label, "native", resize, None))

    temperature = fit_temperature(margins, is_hcc, patients)
    raw, calibrated = ensemble_probability(margins), ensemble_probability(margins, temperature)
    p_cal, y = by_patient(calibrated, is_hcc, patients)
    threshold = sensitivity_threshold(p_cal, y, TARGET_SENSITIVITY)
    hem = np.sort(p_cal[y == 0])
    result = {
        "model_dir": model_dir.name,
        "checkpoints": {c.name: sha256_file(c) for c in checkpoints},
        "temperature": round(temperature, 6),
        "threshold": threshold,
        "target_hcc_sensitivity": TARGET_SENSITIVITY,
        "fitted_on": "validation (patient-level log loss for T; patient-level sensitivity for the threshold)",
        "patients": {"hcc": int(y.sum()), "hemangioma": int((y == 0).sum())}, "images": len(val),
        "uncalibrated_at_0.5": scores(raw, is_hcc, patients, 0.5),
        "calibrated_at_0.5": scores(calibrated, is_hcc, patients, 0.5),
        "calibrated_at_threshold": {**scores(calibrated, is_hcc, patients, threshold),
                                    **bootstrap(p_cal, y, threshold)},
        "highest_hemangioma_patient_p": float(hem[-1]),
        "reliability_patient": expected_calibration_error(p_cal, y)[1].to_dict("list"),
        "git_commit": git_commit(), "test_loaded": False,
    }
    (model_dir / "calibration.json").write_text(json.dumps(result, indent=2, default=float), encoding="utf-8")
    val[["destination_rel_path", "label", "patient_group_id"]].assign(
        **{f"margin_{c.stem}": margins[k] for k, c in enumerate(checkpoints)},
        p_uncalibrated=raw, p_calibrated=calibrated).to_csv(model_dir / "val_margins.csv", index=False)
    print(json.dumps({k: v for k, v in result.items() if k not in ("reliability_patient", "checkpoints")},
                     indent=2, default=float))


if __name__ == "__main__":
    main()
