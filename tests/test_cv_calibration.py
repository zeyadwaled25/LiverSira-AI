"""Tests for liversira_ai.cv.calibration."""

import numpy as np

from liversira_ai.cv.calibration import (
    by_patient, ensemble_probability, expected_calibration_error, fit_temperature, sensitivity_threshold,
)


def test_temperature_one_is_the_plain_ensemble() -> None:
    margins = np.array([[2.0, -1.0], [0.0, 3.0]])
    expected = (1 / (1 + np.exp(-margins))).mean(axis=0)
    assert np.allclose(ensemble_probability(margins), expected)


def test_overconfident_margins_get_a_temperature_above_one() -> None:
    rng = np.random.default_rng(0)
    true_logit = rng.normal(0, 1.5, 400)
    y = (rng.random(400) < 1 / (1 + np.exp(-true_logit))).astype(int)
    margins = np.stack([true_logit * 5, true_logit * 5])  # 5x too confident
    t = fit_temperature(margins, y, np.arange(400))
    assert 3.5 < t < 7


def test_threshold_keeps_the_target_sensitivity() -> None:
    p = np.array([0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1, 0.05])
    hcc = np.array([1, 1, 1, 1, 0, 1, 0, 0, 0, 0])
    assert np.isclose(sensitivity_threshold(p, hcc, 0.8), 0.55)  # 4/5 HCC, every Hemangioma below


def test_threshold_uses_a_gap_for_more_sensitivity() -> None:
    # 0.55 and 0.25 both keep specificity 1; 0.25 also catches the third HCC
    p, hcc = np.array([0.9, 0.8, 0.3, 0.2, 0.1]), np.array([1, 1, 1, 0, 0])
    assert np.isclose(sensitivity_threshold(p, hcc, 0.6), 0.25)


def test_patient_mean_and_ece() -> None:
    p, y = by_patient(np.array([0.2, 0.4, 0.9]), np.array([0, 0, 1]), np.array(["a", "a", "b"]))
    assert np.allclose(p, [0.3, 0.9]) and list(y) == [0, 1]
    ece, table = expected_calibration_error(np.array([0.9, 0.9, 0.1, 0.1]), np.array([1, 1, 0, 0]))
    assert np.isclose(ece, 0.1) and table["count"].sum() == 4


def test_binary_metrics_and_patient_intervals() -> None:
    from liversira_ai.cv.evaluation import binary_metrics, with_intervals

    m = binary_metrics([0.9, 0.6, 0.4, 0.1], [1, 0, 1, 0], 0.5)
    assert (m["tp"], m["fn"], m["fp"], m["tn"]) == (1, 1, 1, 1) and m["ppv"] == 0.5 and m["auc"] == 0.75
    p, y = np.array([0.9, 0.8, 0.2, 0.1, 0.7, 0.3]), np.array([1, 1, 0, 0, 1, 0])
    patients = np.array(["a", "a", "b", "b", "c", "d"])
    image = with_intervals(p, y, patients, 0.5, "image", n_boot=50)
    patient = with_intervals(p, y, patients, 0.5, "patient", n_boot=50)
    assert image["n"] == 6 and patient["n"] == 4
    assert image["sensitivity"] == 1.0 and image["sensitivity_ci"] == [1.0, 1.0]
