"""Tests for the CV shortcut-probe inputs and metrics, on synthetic data only."""

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image

from liversira_ai.cv.shortcut_probes import (
    fit_predict,
    patient_metrics,
    variant_tensors,
    window_offsets,
)


def test_window_offsets_cover_the_long_side() -> None:
    assert window_offsets(224) == [0]
    assert window_offsets(278) == [0, 54]
    assert window_offsets(500) == [0, 92, 184, 276]  # last window ends at 500


@pytest.fixture
def image_path(tmp_path):
    rng = np.random.default_rng(0)
    path = tmp_path / "frame.png"
    Image.fromarray(rng.integers(20, 235, (200, 300, 3), dtype=np.uint8)).save(path)
    return path


def test_variant_shapes(image_path) -> None:
    (native,) = variant_tensors(image_path, "native")
    assert native.shape == (3, 224, 336)

    (blank,) = variant_tensors(image_path, "shape_only")
    assert blank.shape == native.shape and not blank.any()

    windows = variant_tensors(image_path, "fixed_shape")
    assert [w.shape for w in windows] == [(3, 224, 224)] * 2
    assert torch.equal(windows[1], native[:, :, 112:336])

    assert variant_tensors(image_path, "letterbox")[0].shape == (3, 224, 224)
    (reencoded,) = variant_tensors(image_path, "jpeg_q50")
    assert reencoded.shape == native.shape and not torch.equal(reencoded, native)


def test_patient_metrics_average_images_per_patient() -> None:
    is_hcc = np.array([1, 1, 0, 0])
    patients = np.array(["a", "a", "b", "c"])
    # Patient a: mean 0.55 -> HCC; b: 0.6 -> wrongly HCC; c: 0.1.
    image_p = pd.Series([0.9, 0.2, 0.6, 0.1], index=[0, 1, 2, 3])
    result = patient_metrics(image_p, is_hcc, patients, n_boot=0)
    assert result["patients"] == 3
    assert result["sensitivity"] == 1.0 and result["specificity"] == 0.5
    assert result["accuracy"] == pytest.approx(2 / 3)
    assert result["auc"] == 0.5  # a (0.55) ranks above c (0.1) but below b (0.6)


def test_fit_predict_separates_and_averages_windows() -> None:
    rng = np.random.default_rng(0)
    is_hcc = np.array([1, 0] * 20)
    patients = np.arange(40).astype(str)
    # Two rows (windows) per image; feature 0 carries the label.
    image_index = np.repeat(np.arange(40), 2)
    features = rng.normal(size=(80, 4))
    features[:, 0] += 4 * is_hcc[image_index]

    image_p = fit_predict(features, image_index, is_hcc, patients, np.arange(30), np.arange(30, 40))
    assert list(image_p.index) == list(range(30, 40))
    assert patient_metrics(image_p, is_hcc, patients, n_boot=0)["auc"] == 1.0
