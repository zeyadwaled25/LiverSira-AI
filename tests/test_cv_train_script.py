"""Tests for scripts/cv/train.py: the config, augmentation and CV epoch choice."""

import random
from pathlib import Path

import pandas as pd
import yaml
from PIL import Image

from scripts.cv.train import INPUTS, choose_epochs, make_augment


def test_augment_keeps_short_side_and_is_off_when_null() -> None:
    assert make_augment(None) is None
    augment = make_augment({"hflip": True, "brightness": 0.2, "contrast": 0.2, "min_crop": 0.9})
    random.seed(0)
    image = Image.new("RGB", (300, 224), (100, 100, 100))
    for _ in range(20):
        out = augment(image)
        assert min(out.size) == 224 and 224 <= max(out.size) <= 334  # widest: 300 / (224 * 0.9) * 224


def test_random_resized_crop_gives_224_square() -> None:
    augment = make_augment({"random_resized_crop": {"size": 224, "scale": [0.6, 1.0], "ratio": [0.75, 1.33]}})
    assert augment(Image.new("RGB", (224, 224))).size == (224, 224)


def test_square_input_stretches_the_trimmed_frame() -> None:
    image, info = INPUTS["square_224"](Image.new("RGB", (400, 300), (90, 90, 90)))
    assert image.size == (224, 224) and (info["trimmed_width"], info["trimmed_height"]) == (400, 300)


def test_choose_epochs_uses_the_mean_held_out_loss() -> None:
    fold = lambda losses: pd.DataFrame({"epoch": [1, 2, 3], "val_patient_log_loss": losses,
                                        "val_patient_roc_auc": [0.5, 0.6, 0.7]})
    # fold 0 alone would pick epoch 2, fold 1 alone epoch 3; the mean picks 3
    epochs, curve = choose_epochs([fold([0.6, 0.40, 0.45]), fold([0.7, 0.6, 0.3])])
    assert epochs == 3 and curve.loc[3, "val_patient_log_loss"] == 0.375


def test_configs_have_the_keys_the_script_reads() -> None:
    for path in Path("configs/cv").glob("*.yaml"):
        cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
        assert {"name", "input", "model", "training", "augmentation"} <= set(cfg), path
        assert cfg["input"]["resize"] in INPUTS, path
        t = cfg["training"]
        assert t["epochs"] == "cv" or isinstance(t["epochs"], int)
        if t["epochs"] == "cv":
            assert {"folds", "max_epochs", "seed"} <= set(cfg["epoch_selection"])


def test_aspect_swap_crop() -> None:
    from scripts.cv.audit import center_crop_to_ratio

    assert center_crop_to_ratio(Image.new("RGB", (400, 300)), 1.0).size == (300, 300)
    assert center_crop_to_ratio(Image.new("RGB", (300, 300)), 1.25).size == (300, 240)
