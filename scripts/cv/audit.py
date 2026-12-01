"""Shortcut probes and Grad-CAM location for trained CV checkpoints (Validation and Train only).

    python scripts/cv/audit.py models/cv/full_image_layer4_aug [more model dirs ...]

For every ``*.pt`` in each directory, and for the mean of a directory's
checkpoints (the seed ensemble), it reports:

- patient-level Validation AUC of the model's HCC logit margin on input variants from
  ``liversira_ai.cv.shortcut_probes``: the real image, a blank image of the
  same size (shape only), the four 32 x 32 corners only, 224 x 224 windows
  (fixed shape) and a center crop to one common shape. A model that reads the
  lesion should lose its AUC on the blank image and on the corners. Models
  trained on the 224 x 224 input (``input.resize: square_224``) get the real
  image and the corners only: there every input has the same shape.
- aspect swap: each HCC frame center-cropped to the median aspect ratio of
  the Train Hemangioma frames, each Hemangioma frame center-cropped to a
  square, then the model's own pipeline. ``flip_*`` is the share of
  predictions (threshold 0.5) that change; the acceptance gate is
  ``flip_image`` < 0.10.
- Grad-CAM location on the Hemangioma caliper frames of Train and Validation
  that have a clean twin (notebook 07): the box comes from the true marks
  (twin difference) and Grad-CAM of the Hemangioma logit is computed on the
  clean twin, the image the model sees. ``cam_in_box`` is the CAM mass inside
  the box; ``box_area`` is what a uniform CAM would give.

Writes ``audit.json`` next to the checkpoints. The Test split is never read.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torchvision.models import resnet18

from liversira_ai.common.paths import CV_MANIFEST_DIR, CV_PROCESSED_DIR, CV_RAW_DIR, ROOT
from liversira_ai.cv.calipers import clean_twin, is_b_mode, lesion_box, true_marks
from liversira_ai.cv.data.preprocessing import (
    CLASS_TO_INDEX, image_to_normalized_tensor, load_rgb, preprocess_image, preprocess_image_square,
    trim_uniform_black_border,
)
from liversira_ai.cv.gradcam import box_mask, grad_cam, mass_in_box
from liversira_ai.cv.shortcut_probes import patient_metrics, variant_tensors

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
VARIANTS = {
    "native": ("native", "shape_only", "corners", "fixed_shape", "rect_224x278", "aspect_swap"),
    "square_224": ("native", "corners", "aspect_swap"),
}
INPUTS = {"native": preprocess_image, "square_224": preprocess_image_square}  # as in scripts/cv/train.py
MAX_FLIP = 0.10
HEM = Path("original_data") / "Hemangioma"
TWINS_PATH = ROOT / "models" / "cv" / "hemangioma_twin_boxes.csv"


def rgb_of(path):
    with Image.open(path) as opened:
        return np.asarray(opened.convert("RGB"))


def hemangioma_twins():
    """Train/Validation Hemangioma caliper frames with a clean twin and a true-mark box (cached CSV)."""
    if TWINS_PATH.is_file():
        return pd.read_csv(TWINS_PATH)
    manifest = pd.read_csv(Path(CV_MANIFEST_DIR) / "patient_level_manifest.csv")
    split_of = manifest.groupby("patient_group_id")["patient_level_split"].first()
    rows = []
    for patient_dir in sorted((Path(CV_RAW_DIR) / HEM / "Hem_caliper").iterdir()):
        split = split_of.get(patient_dir.name)
        clean_dir = Path(CV_RAW_DIR) / HEM / "Hem_clean (wo caliper)" / patient_dir.name
        if split not in ("train", "val") or not clean_dir.is_dir():
            continue  # Test patients are skipped before any of their files is opened
        clean_paths = sorted(clean_dir.iterdir())
        cleans = [rgb_of(p) for p in clean_paths]
        for path in sorted(patient_dir.iterdir()):
            caliper = rgb_of(path)
            k = clean_twin(caliper, cleans) if is_b_mode(caliper) else None
            if k is None:
                continue
            box = lesion_box(true_marks(caliper, cleans[k]))
            rows.append({"patient_group_id": patient_dir.name, "split": split,
                         "clean_path": clean_paths[k].relative_to(CV_RAW_DIR).as_posix(),
                         **dict(zip(("top", "left", "bottom", "right"), box or (np.nan,) * 4))})
    twins = pd.DataFrame(rows)
    twins.to_csv(TWINS_PATH, index=False)
    return twins


def load_model(path):
    """The model and its input mode (checkpoints from before ``input.resize`` are native)."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model = resnet18(weights=None)
    model.fc = torch.nn.Linear(model.fc.in_features, 2)
    model.load_state_dict(checkpoint["model_state_dict"])
    return model.eval().to(DEVICE), checkpoint.get("config", {}).get("input", {}).get("resize", "native")


def center_crop_to_ratio(image, ratio):
    """Largest centered crop with width / height = ``ratio``."""
    w, h = image.size
    cw, ch = (round(h * ratio), h) if w / h > ratio else (w, round(w / ratio))
    left, top = (w - cw) // 2, (h - ch) // 2
    return image.crop((left, top, left + cw, top + ch))


def model_inputs(path, label, variant, resize, hem_ratio):
    """Normalized network inputs of one image for a variant, in the model's input mode."""
    if variant == "aspect_swap":
        trimmed, _ = trim_uniform_black_border(load_rgb(path))
        cropped = center_crop_to_ratio(trimmed, hem_ratio if label == "HCC" else 1.0)
        return [image_to_normalized_tensor(INPUTS[resize](cropped)[0])]
    if resize == "native":
        return variant_tensors(path, variant)
    tensor = image_to_normalized_tensor(INPUTS[resize](path)[0])
    if variant == "native":
        return [tensor]
    if variant == "corners":
        c = 32
        return [tensor[:, :c, :c], tensor[:, :c, -c:], tensor[:, -c:, :c], tensor[:, -c:, -c:]]
    raise ValueError(f"No {variant} variant for input {resize}")


def train_hemangioma_ratio(metadata):
    """Median width / height of the trimmed Train Hemangioma frames."""
    rows = metadata[(metadata["split"] == "train") & (metadata["label"] == "Hemangioma")]
    root = Path(CV_PROCESSED_DIR) / "patient_split_v1"
    return float(np.median([trim_uniform_black_border(load_rgb(root / p.replace("\\", "/")))[1]["aspect_ratio_after"]
                            for p in rows["destination_rel_path"]]))


@torch.no_grad()
def hcc_margin(model, tensors):
    """Mean logit margin (HCC - Hemangioma) over an image's inputs (several windows or corners).

    The margin, not the probability: on out-of-range inputs such as 32 x 32 corners the
    fine-tuned models saturate at probability 1.0 in float32, which ties every image and
    hides a ranking that the margin keeps. AUC only needs the ranking.
    """
    logits = torch.cat([model(t.unsqueeze(0).to(DEVICE)) for t in tensors])
    return float((logits[:, CLASS_TO_INDEX["HCC"]] - logits[:, CLASS_TO_INDEX["Hemangioma"]]).mean())


def preprocessed_box(path, raw_box, resize):
    """The clean twin's tensor and the raw box moved into preprocessed (trimmed, resized) coordinates."""
    image, info = INPUTS[resize](path)
    sy, sx = info["output_height"] / info["trimmed_height"], info["output_width"] / info["trimmed_width"]
    top, left, bottom, right = raw_box
    box = ((top - info["trim_top"]) * sy, (left - info["trim_left"]) * sx,
           (bottom - info["trim_top"]) * sy, (right - info["trim_left"]) * sx)
    return image_to_normalized_tensor(image), box


def audit(checkpoints, val, twins, hem_ratio):
    """Per-image HCC logit margins per variant and CAM-in-box shares, for each checkpoint of one input mode."""
    loaded = {path: load_model(path) for path in checkpoints}
    (resize,) = {mode for _, mode in loaded.values()}
    models = {path: model for path, (model, _) in loaded.items()}
    margins = {(path, v): np.empty(len(val)) for path in checkpoints for v in VARIANTS[resize]}
    for i, (path, label) in enumerate(zip(val["path"], val["label"])):
        for variant in VARIANTS[resize]:
            tensors = model_inputs(path, label, variant, resize, hem_ratio)
            for checkpoint, model in models.items():
                margins[(checkpoint, variant)][i] = hcc_margin(model, tensors)
    cam_share = {path: np.empty(len(twins)) for path in checkpoints}
    box_area = np.empty(len(twins))
    for j, row in enumerate(twins.itertuples()):
        tensor, box = preprocessed_box(Path(CV_RAW_DIR) / row.clean_path, (row.top, row.left, row.bottom, row.right),
                                       resize)
        box_area[j] = box_mask(tensor.shape[1:], box).mean()
        for checkpoint, model in models.items():
            cam_share[checkpoint][j] = mass_in_box(grad_cam(model, tensor.to(DEVICE), CLASS_TO_INDEX["Hemangioma"]), box)
    return margins, cam_share, box_area, resize


def summarize(name, margins, probabilities, cam, box_area, val, twins):
    """``margins`` rank images for AUC; ``probabilities`` (HCC) decide the class for the flip rates."""
    is_hcc = (val["label"] == "HCC").to_numpy(dtype=int)
    patients = val["patient_group_id"].astype(str).to_numpy()
    row = {"model": name}
    for variant, m in margins.items():
        metrics = patient_metrics(pd.Series(m), is_hcc, patients, n_boot=1000)
        row[f"auc_{variant}"] = round(float(metrics["auc"]), 4)
        row[f"auc_{variant}_ci"] = [round(float(x), 4) for x in metrics["auc_ci"]]
    before, after = probabilities["native"], probabilities["aspect_swap"]
    row["flip_image"] = round(float(((before >= 0.5) != (after >= 0.5)).mean()), 4)
    by_patient = pd.DataFrame({"patient": patients, "before": before, "after": after}).groupby("patient").mean()
    row["flip_patient"] = round(float(((by_patient["before"] >= 0.5) != (by_patient["after"] >= 0.5)).mean()), 4)
    row["passes_aspect_gate"] = row["flip_image"] < MAX_FLIP
    for split in ("val", "train"):
        on = (twins["split"] == split).to_numpy()
        row[f"cam_in_box_{split}"] = round(float(np.nanmean(cam[on])), 4)
        row[f"box_area_{split}"] = round(float(box_area[on].mean()), 4)
        row[f"twins_{split}"] = int(on.sum())
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("model_dirs", type=Path, nargs="+")
    dirs = parser.parse_args().model_dirs

    metadata = pd.read_csv(Path(CV_PROCESSED_DIR) / "patient_split_v1" / "patient_split_metadata.csv")
    val = metadata[metadata["split"] == "val"].reset_index(drop=True)
    val["path"] = [Path(CV_PROCESSED_DIR) / "patient_split_v1" / p.replace("\\", "/") for p in val["destination_rel_path"]]
    twins = hemangioma_twins().dropna(subset=["top"]).reset_index(drop=True)
    hem_ratio = train_hemangioma_ratio(metadata)
    print({"val_images": len(val), "twins_with_box": len(twins), "train_hemangioma_median_ratio": round(hem_ratio, 4),
           "test_loaded": False}, flush=True)

    rows = []
    for model_dir in dirs:
        checkpoints = sorted(model_dir.glob("*.pt"))
        margins, cam_share, box_area, resize = audit(checkpoints, val, twins, hem_ratio)
        variants = VARIANTS[resize]
        sigmoid = lambda m: 1 / (1 + np.exp(-m))  # two-class softmax of the margin = HCC probability
        dir_rows = [summarize(f"{model_dir.name}/{c.stem}", {v: margins[(c, v)] for v in variants},
                              {v: sigmoid(margins[(c, v)]) for v in variants}, cam_share[c], box_area, val, twins)
                    for c in checkpoints]
        if len(checkpoints) > 1:  # the seed ensemble: mean probability (as in train.py), mean margin for ranking
            dir_rows.append(summarize(
                f"{model_dir.name}/ensemble",
                {v: np.mean([margins[(c, v)] for c in checkpoints], axis=0) for v in variants},
                {v: np.mean([sigmoid(margins[(c, v)]) for c in checkpoints], axis=0) for v in variants},
                np.mean([cam_share[c] for c in checkpoints], axis=0), box_area, val, twins))
        for row in dir_rows:
            row["input"] = resize
        (model_dir / "audit.json").write_text(json.dumps(dir_rows, indent=2), encoding="utf-8")
        rows += dir_rows
        print(pd.DataFrame(dir_rows).drop(columns=[c for c in dir_rows[0] if c.endswith("_ci")]).to_string(), flush=True)


if __name__ == "__main__":
    main()
