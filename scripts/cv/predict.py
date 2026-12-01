"""Classify one liver ultrasound image (HCC vs Hemangioma) with the frozen C2 model.

    python scripts/cv/predict.py image.png
    python scripts/cv/predict.py image.png --gradcam overlay.png

Prints the result as JSON: status ("ok" or "rejected" for Doppler/CEUS frames),
P(HCC), the decision at the app threshold, and the notes. ``--gradcam`` saves
a Grad-CAM overlay on the trimmed frame; it is an illustration only.
Research prototype: read docs/cv/model_card.md before using the output.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from matplotlib import colormaps
from PIL import Image

from liversira_ai.cv.data.preprocessing import load_rgb, trim_uniform_black_border
from liversira_ai.cv.inference import MODEL_DIR, Predictor


def overlay(image_path, cam, alpha=0.4):
    """The CAM (on the 224 x 224 input) stretched back over the trimmed frame."""
    frame, _ = trim_uniform_black_border(load_rgb(image_path))
    heat = Image.fromarray(np.uint8(cam * 255)).resize(frame.size, Image.Resampling.BILINEAR)
    colored = Image.fromarray(np.uint8(colormaps["jet"](np.asarray(heat) / 255.0)[..., :3] * 255))
    return Image.blend(frame, colored, alpha)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("image", type=Path)
    parser.add_argument("--gradcam", type=Path, help="where to save the Grad-CAM overlay (PNG)")
    parser.add_argument("--model-dir", type=Path, default=MODEL_DIR)
    args = parser.parse_args()
    if not args.image.is_file():
        raise SystemExit(f"no such image: {args.image}")

    result = Predictor.load(args.model_dir).predict(args.image, gradcam=args.gradcam is not None)
    cam = result.pop("gradcam", None)
    if cam is not None:
        overlay(args.image, cam).save(args.gradcam)
        result["gradcam_file"] = str(args.gradcam)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
