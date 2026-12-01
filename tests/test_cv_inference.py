"""Tests for liversira_ai.cv.inference: predict, the color check, Grad-CAM and the TorchScript export."""

import numpy as np
import pytest
import torch
from PIL import Image

from liversira_ai.cv.inference import Ensemble, Predictor, export_torchscript, load_ensemble, two_class_resnet18


@pytest.fixture(scope="module")
def ensemble():
    torch.manual_seed(0)
    return Ensemble([two_class_resnet18() for _ in range(3)], temperature=0.9).eval()


def gray_ultrasound():
    rng = np.random.default_rng(0)
    return Image.fromarray(np.repeat(rng.integers(0, 200, (300, 400, 1), dtype=np.uint8), 3, axis=2))


def test_temperature_one_is_the_mean_softmax(ensemble) -> None:
    x = torch.randn(2, 3, 224, 224)
    plain = Ensemble(list(ensemble.models), 1.0).eval()
    with torch.no_grad():
        softmax = torch.stack([m(x).softmax(1)[:, 0] for m in ensemble.models]).mean(0)
        assert torch.allclose(plain(x), softmax, atol=1e-6)


def test_torchscript_export_gives_the_same_output(ensemble, tmp_path) -> None:
    x = torch.randn(3, 3, 224, 224)
    path = tmp_path / "ensemble.pt"
    export_torchscript(ensemble, path)
    with torch.no_grad():
        before, after = ensemble(x), torch.jit.load(str(path))(x)
    assert before.shape == (3,) and torch.allclose(before, after, atol=1e-6)


def test_predict_returns_probability_and_decision(ensemble) -> None:
    predictor = Predictor(ensemble, threshold=0.362, device=torch.device("cpu"))
    result = predictor.predict(gray_ultrasound(), gradcam=True)
    assert result["status"] == "ok" and 0 <= result["p_hcc"] <= 1
    assert result["decision"] == ("HCC" if result["p_hcc"] >= 0.362 else "Hemangioma")
    assert result["gradcam"].shape == (224, 224) and result["gradcam"].max() <= 1 and result["gradcam_note"]


def test_colorful_image_is_rejected(ensemble) -> None:
    image = np.array(gray_ultrasound())
    image[50:150, 100:250] = (230, 140, 30)  # a CEUS-like orange region, 12.5% of the frame
    result = Predictor(ensemble, 0.362, torch.device("cpu")).predict(Image.fromarray(image))
    assert result["status"] == "rejected" and result["p_hcc"] is None and result["decision"] is None
    assert result["warning"]


def test_frozen_model_export_matches(tmp_path) -> None:
    try:
        frozen, threshold = load_ensemble()
    except (FileNotFoundError, ValueError):
        pytest.skip("frozen checkpoints not available (Git LFS files not pulled)")
    assert round(frozen.temperature, 3) == 0.901 and round(threshold, 3) == 0.362
    export_torchscript(frozen, tmp_path / "frozen.pt")
    x = torch.randn(2, 3, 224, 224)
    with torch.no_grad():
        assert torch.allclose(frozen(x), torch.jit.load(str(tmp_path / "frozen.pt"))(x), atol=1e-6)
