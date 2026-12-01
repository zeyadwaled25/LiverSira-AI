"""Export the frozen C2 ensemble to TorchScript and check it against the eager model.

    python scripts/cv/export_torchscript.py [--model-dir models/cv/square_layer4_rrc]

Writes ``ensemble_torchscript.pt`` (input: N x 3 x 224 x 224 normalized
tensors from ``preprocess_image_square``; output: N calibrated P(HCC)) next to
the checkpoints, with ``ensemble_torchscript.json`` (its SHA-256, T and the app
threshold, which stay outside the exported graph). Before it writes the JSON it
checks on Validation images that the exported model gives the eager model's
output, and that both match the calibrated probabilities recorded by
``calibrate.py``. Only Validation images are read.
"""

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd
import torch

from liversira_ai.common.paths import CV_PROCESSED_DIR
from liversira_ai.cv.data.preprocessing import image_to_normalized_tensor, preprocess_image_square
from liversira_ai.cv.inference import MODEL_DIR, export_torchscript, load_ensemble

TOLERANCE = 1e-5  # exported vs eager, same device
# calibrate.py ran on the GPU, where convolutions use TF32 by default; that moves P(HCC) by up
# to ~3e-4 against full float32 (CPU or GPU without TF32), so the recorded values get a looser check
RECORD_TOLERANCE = 1e-3


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model-dir", type=Path, default=MODEL_DIR)
    parser.add_argument("--images", type=int, default=30, help="Validation images to check")
    args = parser.parse_args()
    model_dir, n = args.model_dir, args.images

    ensemble, threshold = load_ensemble(model_dir)
    path = model_dir / "ensemble_torchscript.pt"
    export_torchscript(ensemble, path)
    exported = torch.jit.load(str(path))

    val = pd.read_csv(model_dir / "val_margins.csv").sample(n, random_state=0)
    root = Path(CV_PROCESSED_DIR) / "patient_split_v1"
    x = torch.stack([image_to_normalized_tensor(preprocess_image_square(root / p)[0]) for p in val["destination_rel_path"]])
    with torch.no_grad():
        eager, traced = ensemble(x).numpy(), exported(x).numpy()
    recorded = val["p_calibrated"].to_numpy()
    check = {"images": n, "max_diff_export_vs_eager": float(abs(eager - traced).max()),
             "max_diff_eager_vs_calibration_record": float(abs(eager - recorded).max())}
    print(check)
    if check["max_diff_export_vs_eager"] > TOLERANCE or check["max_diff_eager_vs_calibration_record"] > RECORD_TOLERANCE:
        raise SystemExit("export check failed")

    (model_dir / "ensemble_torchscript.json").write_text(json.dumps({
        "file": path.name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "input": "N x 3 x 224 x 224, liversira_ai.cv.data.preprocessing.preprocess_image_square + image_to_normalized_tensor",
        "output": "N calibrated P(HCC) (temperature applied inside)",
        "temperature": ensemble.temperature, "threshold": threshold, "check": check,
    }, indent=2), encoding="utf-8")
    print("written", path)


if __name__ == "__main__":
    main()
