"""Tests for the CV shortcut-probe inputs and metrics, on synthetic data only."""

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image

import liversira_ai.cv.shortcut_probes as probes
from liversira_ai.cv.shortcut_probes import (
    cached_features,
    fit_predict,
    paired_auc_difference,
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


def test_new_variant_shapes(image_path) -> None:
    (rect,) = variant_tensors(image_path, "rect_224x278")
    assert rect.shape == (3, 224, 278)

    (square,) = variant_tensors(image_path, "reflect_square")
    assert square.shape == (3, 224, 224)
    # 300x200 fits as 224x149: rows above the content mirror rows inside it.
    assert torch.equal(square[:, 37 - 1], square[:, 37 + 1])

    (native,) = variant_tensors(image_path, "native")
    corners = variant_tensors(image_path, "corners")
    assert [c.shape for c in corners] == [(3, 32, 32)] * 4
    assert torch.equal(corners[3], native[:, -32:, -32:])


def test_paired_auc_difference() -> None:
    is_hcc = np.array([1, 0] * 30)
    patients = np.arange(60).astype(str)
    good = pd.Series(np.where(is_hcc == 1, 0.9, 0.1) + np.linspace(0, 0.05, 60))
    noisy = pd.Series(np.random.default_rng(0).random(60))

    same = paired_auc_difference(good, good, is_hcc, patients, n_boot=200)
    assert same["auc_difference"] == 0 and same["ci"] == (0, 0)

    better = paired_auc_difference(good, noisy, is_hcc, patients, n_boot=200)
    assert better["auc_difference"] > 0.3 and better["ci"][0] > 0
    assert better["share_b_not_worse"] == 0


def test_cache_round_trip_without_pickle(tmp_path, monkeypatch) -> None:
    frame = pd.DataFrame({"path": ["a.png", "b.png"], "destination_rel_path": ["train/a.png", "val/b.png"]})
    built = (np.ones((2, 512), np.float32), np.array([0, 1]), np.array([[224, 224], [224, 278]]))
    monkeypatch.setattr(probes, "extract_features", lambda *args, **kwargs: built)

    cached_features(frame, "native", tmp_path, "cpu")
    loaded = cached_features(frame, "native", tmp_path, "cpu")  # second call reads the .npz
    assert all(np.array_equal(a, b) for a, b in zip(loaded, built))

    with pytest.raises(ValueError, match="other images"):
        cached_features(frame.iloc[::-1], "native", tmp_path, "cpu")
    with pytest.raises(ValueError, match="black_clamp"):
        cached_features(frame, "native", tmp_path, "cpu", black_clamp=10)
