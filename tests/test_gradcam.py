"""Tests for Grad-CAM location and the caliper twin match."""

import numpy as np
import torch
from torchvision.models import resnet18

from liversira_ai.cv.calipers import clean_twin
from liversira_ai.cv.gradcam import grad_cam, mass_in_box


def test_mass_in_box() -> None:
    cam = np.zeros((10, 10))
    cam[2:4, 2:4] = 1.0
    cam[8, 8] = 4.0
    assert mass_in_box(cam, (2, 2, 4, 4)) == 0.5
    assert mass_in_box(cam, (-5, -5, 20, 20)) == 1.0  # clipped to the image
    assert np.isnan(mass_in_box(np.zeros((4, 4)), (0, 0, 2, 2)))


def test_grad_cam_matches_input_size() -> None:
    torch.manual_seed(0)
    model = resnet18(weights=None)
    model.fc = torch.nn.Linear(512, 2)
    cam = grad_cam(model.eval(), torch.randn(3, 64, 96), target=1)
    assert cam.shape == (64, 96) and (cam >= 0).all()


def test_clean_twin_picks_the_frame_that_differs_only_by_marks() -> None:
    rng = np.random.default_rng(0)
    clean = rng.integers(0, 255, (100, 100, 3), dtype=np.uint8)
    caliper = clean.copy()
    caliper[50:52, 50:52] = 255  # a 4-pixel mark: 0.04% of pixels
    other = rng.integers(0, 255, (100, 100, 3), dtype=np.uint8)
    assert clean_twin(caliper, [other, clean[:90], clean]) == 2
    assert clean_twin(caliper, [other]) is None
