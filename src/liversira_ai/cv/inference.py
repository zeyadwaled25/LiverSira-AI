"""Single-image inference with the frozen C2 model (``docs/cv/model_card.md``).

    from liversira_ai.cv.inference import predict
    predict("image.png")  # {"status": "ok", "p_hcc": ..., "decision": "HCC" | "Hemangioma", ...}

The image gets the training preprocessing (v1 load and border trim, 224 x 224
resize). P(HCC) is the mean over the three seeds of
``sigmoid((logit_HCC - logit_Hemangioma) / T)``. The decision uses the image
threshold, both read from the frozen ``calibration.json``. Frames with many
colored pixels (Doppler, CEUS) are rejected before the model runs. Research
use only: see the model card's limitations.
"""

import hashlib
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torchvision.models import resnet18

from liversira_ai.common.paths import ROOT
from liversira_ai.cv.calipers import MAX_COLORED_FRACTION, colored_fraction
from liversira_ai.cv.data.preprocessing import image_to_normalized_tensor, load_rgb, preprocess_image_square
from liversira_ai.cv.gradcam import grad_cam
from liversira_ai.cv.training import HCC_INDEX, HEMANGIOMA_INDEX

MODEL_DIR = ROOT / "models" / "cv" / "square_layer4_rrc"
REJECTED = ("The image has many colored pixels (Doppler or contrast-enhanced ultrasound). "
            "The model was trained for grayscale B-mode images, so it is not classified.")
NOTE = ("Research prototype, not for clinical use. On SMC-LUD the model also relies on the image frame "
        "(corners, aspect ratio), not only the lesion; it was not tested on external data.")
GRADCAM_NOTE = ("Illustration only. On SMC-LUD the Grad-CAM mass inside the lesion box was at chance level, "
                "so the map does not show what drove the decision.")


class Ensemble(nn.Module):
    """P(HCC) per image: mean over seeds of sigmoid(margin / T), margin = logit_HCC - logit_Hemangioma."""

    def __init__(self, models, temperature: float):
        super().__init__()
        self.models = nn.ModuleList(models)
        self.temperature = float(temperature)

    def forward(self, x):
        probabilities = []
        for model in self.models:
            logits = model(x)
            probabilities.append(torch.sigmoid((logits[:, HCC_INDEX] - logits[:, HEMANGIOMA_INDEX]) / self.temperature))
        return torch.stack(probabilities).mean(0)


def two_class_resnet18():
    model = resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, 2)
    return model


def load_ensemble(model_dir=MODEL_DIR):
    """The frozen ensemble (eval mode, CPU) and the app threshold; checkpoint hashes are checked."""
    model_dir = Path(model_dir)
    cal = json.loads((model_dir / "calibration.json").read_text(encoding="utf-8"))
    models = []
    for name, expected in sorted(cal["checkpoints"].items()):
        data = (model_dir / name).read_bytes()
        if hashlib.sha256(data).hexdigest() != expected:
            raise ValueError(f"{name} does not match calibration.json (a Git LFS pointer? run `git lfs pull`)")
        checkpoint = torch.load(model_dir / name, map_location="cpu", weights_only=True)
        if checkpoint["config"]["input"]["resize"] != "square_224":
            raise ValueError(f"{name} was not trained on the square 224 input")
        model = two_class_resnet18()
        model.load_state_dict(checkpoint["model_state_dict"])
        models.append(model)
    return Ensemble(models, cal["temperature"]).eval(), float(cal["thresholds"][cal["app_threshold"]])


class Predictor:
    def __init__(self, ensemble, threshold, device=None):
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.ensemble = ensemble.eval().to(self.device)
        self.threshold = float(threshold)

    @classmethod
    def load(cls, model_dir=MODEL_DIR, device=None):
        return cls(*load_ensemble(model_dir), device=device)

    def predict(self, image, gradcam=False):
        """``image``: a path or a PIL image. Returns a dict; ``gradcam`` adds a 224 x 224 map in [0, 1]."""
        rgb = load_rgb(image)
        colored = colored_fraction(np.asarray(rgb))
        result = {"status": "ok", "decision": None, "p_hcc": None, "threshold": self.threshold,
                  "colored_fraction": round(colored, 5), "warning": None, "note": NOTE}
        if colored > MAX_COLORED_FRACTION:
            return {**result, "status": "rejected", "warning": REJECTED}
        tensor = image_to_normalized_tensor(preprocess_image_square(rgb)[0]).to(self.device)
        with torch.no_grad():
            p = float(self.ensemble(tensor.unsqueeze(0))[0])
        result.update(p_hcc=p, decision="HCC" if p >= self.threshold else "Hemangioma")
        if gradcam:
            target = HCC_INDEX if result["decision"] == "HCC" else HEMANGIOMA_INDEX
            cam = np.mean([grad_cam(m, tensor, target) for m in self.ensemble.models], axis=0)
            result.update(gradcam=cam / cam.max() if cam.max() > 0 else cam, gradcam_note=GRADCAM_NOTE)
        return result


@lru_cache(maxsize=1)
def default_predictor():
    return Predictor.load()


def predict(image, gradcam=False):
    """Classify one ultrasound image with the frozen model (see ``Predictor.predict``)."""
    return default_predictor().predict(image, gradcam=gradcam)


def export_torchscript(ensemble, path):
    """Save the ensemble (N x 3 x 224 x 224 tensor -> N P(HCC)) as TorchScript; preprocessing and threshold stay outside.

    Traced, not scripted: ``torch.jit.script`` does not support Python 3.14, and the
    forward pass has no data-dependent branch, so the trace is the whole model.
    """
    with torch.no_grad():
        traced = torch.jit.trace(ensemble.cpu().eval(), torch.zeros(1, 3, 224, 224))
    traced.save(str(path))
    return traced
