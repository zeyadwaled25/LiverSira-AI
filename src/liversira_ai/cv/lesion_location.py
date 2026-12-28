"""Where is the lesion in this image? One answer for the app, with its source.

    from liversira_ai.cv.lesion_location import Locator
    locator = Locator.load()
    locator.locate("image.png")                                  # automatic
    locator.locate("image.png", doctor_box=(120, 80, 260, 210))  # drawn or corrected by the doctor

The person who uploads an image often does not know where the lesion is, so nobody has to say. Three sources, in
this order:

1. ``doctor``: a box that a doctor drew or corrected. It always wins, and no model runs.
2. ``caliper_marks``: the image carries the radiologist's measuring marks, so the box comes from them
   (``caliper_points``), not from a model.
3. ``three_models``: an image without marks. The three runs of detector v4 draw one box each. If all three agree
   (IoU >= 0.5 between every two), the answer is their median box. If they do not, the answer is ``not_sure``.

On the 151 clean Validation images the models agree on 81% of the HCC and 74% of the Hemangioma images, and the box is
then right (IoU >= 0.5) in 89% and 82%. This way of using v4 was chosen after its Validation results were known, so
``show_to_user`` stays False for this source until ``scripts/cv/evaluate_lesion_location.py`` has confirmed it on
images that were not used before (``docs/cv/lesion_location.md``). The box says where to look. It is not a diagnosis,
and the HCC / Hemangioma model does not use it.

Needs the ``cv`` extra (OpenCV). The detector's weights are not in git; without them the first two sources still work.
"""

import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from liversira_ai.common.paths import ROOT
from liversira_ai.cv.caliper_points import box_from_marks
from liversira_ai.cv.calipers import MAX_COLORED_FRACTION, colored_fraction
from liversira_ai.cv.data.preprocessing import load_rgb
from liversira_ai.cv.lesion_detector import IOU_HIT, build_model, iou, patient_bootstrap_ci

MODEL_DIR = ROOT / "models" / "cv" / "lesion_frcnn_v4"
AGREE_IOU = 0.5
MIN_SIDE = 8  # pixels; a smaller doctor's box is a slip of the mouse
NOTE = "Research prototype, not for clinical use. The box shows where to look; it is not a diagnosis."
REASONS = {
    "colored_image": "The image has many colored pixels (Doppler or contrast-enhanced ultrasound).",
    "unclear_marks": "The image has measuring marks, but they do not give one clear lesion.",
    "models_disagree": "The three models do not agree on one place.",
    "models_missing": "The detector's weights are not on this machine.",
}


def agreed_box(boxes, min_iou=AGREE_IOU):
    """The median of the models' boxes when every two of them overlap enough, or None."""
    if not boxes or any(b is None for b in boxes):
        return None
    if any(iou(a, b) < min_iou for a, b in itertools.combinations(boxes, 2)):
        return None
    return [round(float(v), 1) for v in np.median(np.asarray(boxes, dtype=float), axis=0)]


def score_answer(box, true_boxes):
    """Is an answer right? ``shown`` (there is a box), its best IoU, ``hit`` (IoU >= 0.5) and ``centre_inside`` a lesion."""
    if box is None:
        return {"shown": False, "iou": 0.0, "hit": False, "centre_inside": False}
    x, y = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    best = max(iou(box, b) for b in true_boxes)
    return {"shown": True, "iou": round(best, 4), "hit": best >= IOU_HIT,
            "centre_inside": any(b[0] <= x <= b[2] and b[1] <= y <= b[3] for b in true_boxes)}


def vote(predictions, truth, min_iou=AGREE_IOU):
    """The three-model answer on the clean images of saved predictions (``lesion_detector.evaluate``), one row per image.

    ``truth`` has ``train_image_rel``, ``label``, ``patient_group_id`` and ``boxes_json``.
    """
    clean = predictions[predictions["shown"] == "as in v3"]
    boxes = {key: [json.loads(b) if isinstance(b, str) else None for b in g.sort_values("seed")["pred_box"]]
             for key, g in clean.groupby("train_image_rel")}
    return pd.DataFrame([{"train_image_rel": r.train_image_rel, "label": r.label, "patient_group_id": r.patient_group_id,
                          **score_answer(agreed_box(boxes[r.train_image_rel], min_iou), json.loads(r.boxes_json))}
                         for r in truth.itertuples()])


def summarize_answers(rows):
    """Per class: images, how many get a box, how many of those are right, with 95% intervals over patients."""
    out = {}
    for label, g in rows.groupby("label"):
        shown = g[g["shown"]]
        out[label] = {"images": len(g), "patients": int(g["patient_group_id"].nunique()),
                      "shown": len(shown), "share_shown": round(len(shown) / len(g), 4),
                      "share_shown_95ci": patient_bootstrap_ci(g, col="shown"),
                      "right": int(shown["hit"].sum()), "share_right": round(float(shown["hit"].mean()), 4) if len(shown) else None,
                      "share_right_95ci": patient_bootstrap_ci(shown) if len(shown) else None,
                      "centre_inside": int(shown["centre_inside"].sum())}
    return out


def checked_box(box, width, height):
    """A doctor's box as [x0, y0, x1, y1] inside the image; the corners may come in any order."""
    values = np.asarray(box, dtype=float)
    if values.shape != (4,) or not np.isfinite(values).all():
        raise ValueError("a box is four numbers: x0, y0, x1, y1")
    x0, x1 = np.clip(sorted(values[[0, 2]]), 0, width - 1)
    y0, y1 = np.clip(sorted(values[[1, 3]]), 0, height - 1)
    if x1 - x0 < MIN_SIDE or y1 - y0 < MIN_SIDE:
        raise ValueError(f"the box is smaller than {MIN_SIDE} pixels or outside the image")
    return [round(float(v), 1) for v in (x0, y0, x1, y1)]


def load_detectors(model_dir=MODEL_DIR, device=None):
    """The detector's runs in eval mode and its settings. An empty list when no weights are there.

    ``detector.json`` holds the SHA-256 of every run. A file that differs, or only some of the files, is an error.
    """
    model_dir = Path(model_dir)
    settings = json.loads((model_dir / "detector.json").read_text(encoding="utf-8"))
    files = {model_dir / name: sha for name, sha in settings["checkpoints"].items()}
    present = [path for path in files if path.is_file()]
    if not present:
        return [], settings
    if len(present) < len(files):
        raise FileNotFoundError(f"only {len(present)} of {len(files)} detector runs are in {model_dir}")
    models = []
    for path, expected in files.items():
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"{path} is not the file recorded in detector.json")
        model = build_model(weights=None)
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        models.append(model.eval().to(device or torch.device("cpu")))
    return models, settings


class Locator:
    def __init__(self, models=(), show_model_box=False):
        self.models = list(models)
        self.show_model_box = bool(show_model_box)

    @classmethod
    def load(cls, model_dir=MODEL_DIR, device=None):
        device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        models, settings = load_detectors(model_dir, device)
        return cls(models, settings["show_model_box"])

    @torch.no_grad()
    def model_boxes(self, rgb):
        """The best box of each run for one RGB array; None for a run that finds nothing."""
        boxes = []
        for model in self.models:
            device = next(model.parameters()).device
            image = torch.from_numpy(np.ascontiguousarray(rgb)).permute(2, 0, 1).float().div(255).to(device)
            with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                found = model([image])[0]
            best = int(torch.argmax(found["scores"])) if len(found["scores"]) else None
            boxes.append(None if best is None else [float(v) for v in found["boxes"][best].float().cpu()])
        return boxes

    def locate(self, image, doctor_box=None):
        """``image``: a path or a PIL image. Boxes are [x0, y0, x1, y1] in its pixels, after EXIF rotation.

        ``status`` is "found", "not_sure" or "rejected"; ``reason`` says why there is no box. Show the box only when
        ``show_to_user`` is True.
        """
        rgb = np.array(load_rgb(image))
        height, width = rgb.shape[:2]

        def answer(status, source=None, box=None, show=False, reason=None):
            return {"status": status, "source": source, "box": box, "show_to_user": bool(box) and show, "reason": reason,
                    "message": REASONS.get(reason), "image_size": [width, height], "note": NOTE}

        if doctor_box is not None:
            return answer("found", "doctor", checked_box(doctor_box, width, height), show=True)
        if colored_fraction(rgb) > MAX_COLORED_FRACTION:
            return answer("rejected", reason="colored_image")
        box, marks = box_from_marks(rgb)
        if box is not None:
            return answer("found", "caliper_marks", box, show=True)
        if marks["reason"] == "doppler_or_ceus":
            return answer("rejected", reason="colored_image")
        if marks["n_marks"]:  # the detector is weak on images with marks (v4's rule), so it does not run here
            return answer("not_sure", reason="unclear_marks")
        if not self.models:
            return answer("not_sure", reason="models_missing")
        box = agreed_box(self.model_boxes(rgb))
        if box is None:
            return answer("not_sure", reason="models_disagree")
        return answer("found", "three_models", box, show=self.show_model_box)
