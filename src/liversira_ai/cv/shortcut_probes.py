"""Feature cache and linear probes for the CV shortcut audit.

The baseline's ResNet18 backbone is frozen at its ImageNet weights, so its
512-d global-average-pool (GAP) features never change. Caching them once per
input variant lets every probe train a linear head in seconds.

Input variants, all built from the same Train/Validation files:

- ``native``       the baseline input: ``preprocess_image()``, variable H x W.
- ``shape_only``   a constant image (ImageNet mean colour, zeros after
                   normalization) with each native image's H x W. Any signal
                   here comes from the size alone.
- ``fixed_shape``  224 x 224 windows slid along the native image's long side,
                   so every input has the same shape.
- ``jpeg_q{Q}``    the image re-encoded once as JPEG at quality Q, then the
                   native preprocessing.
- ``letterbox``    the trimmed image letterboxed to 224 x 224 with black bars,
                   so it differs from ``native`` only in the square resize
                   and padding.
"""

import io
import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageOps
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torchvision.models import ResNet18_Weights, resnet18

from liversira_ai.cv.data.letterbox import legacy_black_letterbox
from liversira_ai.cv.data.preprocessing import (
    image_to_normalized_tensor,
    preprocess_image,
    trim_uniform_black_border,
)

WINDOW = 224
# IJG quality 50 gives a mean luminance quantization step of 57.6, coarser than
# both classes' originals on Train (HCC JPEGs 5.8, Hemangioma 29.0; 531 of the
# 930 HCC images are lossless PNG, and no Hemangioma image is).
JPEG_QUALITY = 50
VARIANTS = ("native", "shape_only", "fixed_shape", f"jpeg_q{JPEG_QUALITY}", "letterbox")


def window_offsets(long_side, window=WINDOW, max_stride=WINDOW // 2):
    """Evenly spaced window starts covering the long side, stride <= max_stride."""
    if long_side <= window:
        return [0]
    k = math.ceil((long_side - window) / max_stride) + 1
    return [round(i * (long_side - window) / (k - 1)) for i in range(k)]


def variant_tensors(path, variant):
    """Normalized CHW network inputs for one image (several for fixed_shape)."""
    if variant.startswith("jpeg_q"):
        with Image.open(path) as opened:
            image = ImageOps.exif_transpose(opened).convert("RGB")
        buffer = io.BytesIO()
        image.save(buffer, format="JPEG", quality=int(variant[len("jpeg_q"):]))
        buffer.seek(0)
        with Image.open(buffer) as reencoded:
            image, _ = preprocess_image(reencoded)
        return [image_to_normalized_tensor(image)]

    if variant == "letterbox":
        with Image.open(path) as opened:
            trimmed, _ = trim_uniform_black_border(opened)
        boxed, _ = legacy_black_letterbox(trimmed, target=WINDOW)
        return [image_to_normalized_tensor(boxed)]

    image, _ = preprocess_image(path)
    if variant == "native":
        return [image_to_normalized_tensor(image)]
    if variant == "shape_only":
        return [torch.zeros(3, image.height, image.width)]
    if variant == "fixed_shape":
        tensor = image_to_normalized_tensor(image)
        height, width = tensor.shape[1:]
        if width >= height:
            return [tensor[:, :WINDOW, x:x + WINDOW] for x in window_offsets(width)]
        return [tensor[:, y:y + WINDOW, :WINDOW] for y in window_offsets(height)]
    raise ValueError(f"Unknown variant: {variant}")


def build_backbone(device):
    """ImageNet ResNet18 up to global average pooling (the frozen baseline backbone)."""
    model = resnet18(weights=ResNet18_Weights.DEFAULT)
    model.fc = torch.nn.Identity()
    return model.eval().to(device)


@torch.no_grad()
def extract_features(paths, variant, device, progress=None):
    """GAP features per input; ``image_index`` maps each row to its position in ``paths``."""
    model = build_backbone(device)
    features, image_index, shapes = [], [], []
    for i, path in enumerate(progress(paths) if progress else paths):
        tensors = variant_tensors(path, variant)
        batch = torch.stack(tensors).to(device)  # windows share one shape
        features.append(model(batch).cpu().numpy())
        image_index.extend([i] * len(tensors))
        shapes.extend([tuple(batch.shape[-2:])] * len(tensors))
    return (
        np.concatenate(features).astype(np.float32),
        np.asarray(image_index),
        np.asarray(shapes),
    )


def cached_features(frame, variant, cache_dir, device, progress=None):
    """Load ``{variant}.npz`` from ``cache_dir`` or build it. ``frame`` needs ``path`` and ``destination_rel_path``."""
    cache_path = Path(cache_dir) / f"{variant}.npz"
    keys = frame["destination_rel_path"].astype(str).to_numpy()
    if cache_path.is_file():
        data = np.load(cache_path, allow_pickle=False)
        if not np.array_equal(data["keys"], keys):
            raise ValueError(f"{cache_path} was built for other images; delete it to rebuild.")
        return data["features"], data["image_index"], data["shapes"]

    features, image_index, shapes = extract_features(
        frame["path"].tolist(), variant, device, progress=progress
    )
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        cache_path, features=features, image_index=image_index, shapes=shapes, keys=keys
    )
    return features, image_index, shapes


def fit_predict(features, image_index, is_hcc, patients, train_images, eval_images, C=1.0):
    """Fit a logistic head on the train images' rows; return each eval image's mean HCC probability.

    Rows are weighted like the baseline loss: every train patient carries equal
    total weight, split evenly over its images and then over each image's rows.
    """
    train_rows = np.isin(image_index, train_images)
    eval_rows = np.isin(image_index, eval_images)

    rows = pd.DataFrame({"image": image_index[train_rows]})
    rows["patient"] = patients[rows["image"]]
    rows_per_image = rows.groupby("image")["image"].transform("size")
    images_per_patient = rows.groupby("patient")["image"].transform("nunique")
    weights = 1.0 / (rows_per_image * images_per_patient).to_numpy()

    head = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=5000))
    head.fit(
        features[train_rows],
        is_hcc[image_index[train_rows]],
        logisticregression__sample_weight=weights / weights.mean(),
    )
    row_p = head.predict_proba(features[eval_rows])[:, 1]  # column 1 = HCC
    return pd.Series(row_p).groupby(image_index[eval_rows]).mean()


def patient_metrics(image_p, is_hcc, patients, n_boot=2000, seed=0):
    """Patient-level metrics from per-image HCC probabilities (patient p = mean of its images).

    ``image_p`` is indexed by image position. With ``n_boot`` > 0, adds 95%
    percentile intervals from resampling patients.
    """
    images = image_p.index.to_numpy()
    frame = pd.DataFrame({"p": image_p.to_numpy(), "hcc": is_hcc[images], "patient": patients[images]})
    by_patient = frame.groupby("patient").agg(p=("p", "mean"), hcc=("hcc", "first"))
    y, p = by_patient["hcc"].to_numpy(), by_patient["p"].to_numpy()
    pred = p >= 0.5

    result = {
        "patients": len(y),
        "auc": roc_auc_score(y, p),
        "accuracy": float((pred == y).mean()),
        "sensitivity": float(pred[y == 1].mean()),
        "specificity": float((~pred[y == 0]).mean()),
        "image_auc": roc_auc_score(frame["hcc"], frame["p"]),
    }
    if n_boot:
        rng = np.random.default_rng(seed)
        aucs, accs = [], []
        for sample in rng.integers(0, len(y), size=(n_boot, len(y))):
            if y[sample].min() != y[sample].max():
                aucs.append(roc_auc_score(y[sample], p[sample]))
                accs.append((pred[sample] == y[sample]).mean())
        result["auc_ci"] = tuple(np.percentile(aucs, [2.5, 97.5]))
        result["accuracy_ci"] = tuple(np.percentile(accs, [2.5, 97.5]))
    return result


def grouped_cv_auc(features, image_index, is_hcc, patients, train_images, seeds=(0, 1, 2), folds=5):
    """Patient-level out-of-fold AUC on Train, folds grouped by patient, one AUC per seed."""
    aucs = []
    for seed in seeds:
        splitter = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=seed)
        out_of_fold = [
            fit_predict(features, image_index, is_hcc, patients, train_images[fit], train_images[held])
            for fit, held in splitter.split(train_images, is_hcc[train_images], patients[train_images])
        ]
        aucs.append(patient_metrics(pd.concat(out_of_fold), is_hcc, patients, n_boot=0)["auc"])
    return np.asarray(aucs)
