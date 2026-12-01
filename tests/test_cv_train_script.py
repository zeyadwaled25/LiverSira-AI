"""Tests for scripts/cv/train.py: the config, augmentation and CV epoch choice."""

import random
from pathlib import Path

import pandas as pd
import yaml
from PIL import Image

from scripts.cv.train import choose_epochs, make_augment


def test_augment_keeps_short_side_and_is_off_when_null() -> None:
    assert make_augment(None) is None
    augment = make_augment({"hflip": True, "brightness": 0.2, "contrast": 0.2, "min_crop": 0.9})
    random.seed(0)
    image = Image.new("RGB", (300, 224), (100, 100, 100))
    for _ in range(20):
        out = augment(image)
        assert min(out.size) == 224 and 224 <= max(out.size) <= 334  # widest: 300 / (224 * 0.9) * 224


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
        t = cfg["training"]
        assert t["epochs"] == "cv" or isinstance(t["epochs"], int)
        if t["epochs"] == "cv":
            assert {"folds", "max_epochs", "seed"} <= set(cfg["epoch_selection"])
