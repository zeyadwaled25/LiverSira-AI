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
- ``rect_224x278``  every image resized to cover 224 x 278 (H x W) and
                   center-cropped to it. Hemangioma frames are already close
                   to this shape, so here HCC frames lose their edges: the
                   mirror of ``fixed_shape``.
- ``reflect_square`` the whole trimmed frame fitted inside 224 x 224 and
                   reflection-padded to it: same input shape, no content lost.
                   Only non-square frames get padding, so this cue is still
                   class-linked.
- ``corners``      four 32 x 32 patches at the native image's corners,
                   mostly outside the ultrasound fan: a probe for acquisition
                   and export fingerprints rather than anatomy.
"""

import io
import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torchvision.models import ResNet18_Weights, resnet18

from liversira_ai.cv.data.letterbox import legacy_black_letterbox
from liversira_ai.cv.data.preprocessing import (
    BLACK_CLAMP,
    image_to_normalized_tensor,
    load_rgb,
    preprocess_image,
    trim_uniform_black_border,
)

WINDOW = 224
# IJG quality 50 is coarser than both classes' originals on Train. Mean
# luminance step: 57.6 vs HCC 5.8, Hemangioma 29.0; mean over all tables (the
# statistic in notebook 04): HCC 7.2, Hemangioma 36.2. 531 of the 930 Train
# HCC images are lossless PNG; no Hemangioma image is.
JPEG_QUALITY = 50
RECT = (224, 278)  # (height, width): the most common Hemangioma native shape
CORNER = 32
VARIANTS = (
    "native", "shape_only", "fixed_shape", f"jpeg_q{JPEG_QUALITY}", "letterbox",
    "rect_224x278", "reflect_square", "corners",
)


def window_offsets(long_side, window=WINDOW, max_stride=WINDOW // 2):
    """Evenly spaced window starts covering the long side, stride <= max_stride."""
    if long_side <= window:
        return [0]
    k = math.ceil((long_side - window) / max_stride) + 1
    return [round(i * (long_side - window) / (k - 1)) for i in range(k)]


def _trimmed(path, black_clamp):
    trimmed, _ = trim_uniform_black_border(load_rgb(path, black_clamp))
    return trimmed


def _resize(image, scale):
    size = (max(1, round(image.width * scale)), max(1, round(image.height * scale)))
    return image.resize(size, resample=Image.Resampling.BILINEAR)


def variant_tensors(path, variant, black_clamp=BLACK_CLAMP):
    """Normalized CHW network inputs for one image (several for fixed_shape).

    ``black_clamp`` is passed to the preprocessing: 10 is v1, 0 is v0.
    """
    if variant.startswith("jpeg_q"):
        image = load_rgb(path, black_clamp=0)  # re-encode the original pixels
        buffer = io.BytesIO()
        image.save(buffer, format="JPEG", quality=int(variant[len("jpeg_q"):]))
        buffer.seek(0)
        with Image.open(buffer) as reencoded:
            image, _ = preprocess_image(reencoded, black_clamp=black_clamp)
        return [image_to_normalized_tensor(image)]

    if variant == "letterbox":
        boxed, _ = legacy_black_letterbox(_trimmed(path, black_clamp), target=WINDOW)
        return [image_to_normalized_tensor(boxed)]

    if variant == "rect_224x278":
        trimmed = _trimmed(path, black_clamp)
        height, width = RECT
        cover = _resize(trimmed, max(height / trimmed.height, width / trimmed.width))
        left, top = (cover.width - width) // 2, (cover.height - height) // 2
        return [image_to_normalized_tensor(cover.crop((left, top, left + width, top + height)))]

    if variant == "reflect_square":
        trimmed = _trimmed(path, black_clamp)
        tensor = image_to_normalized_tensor(_resize(trimmed, WINDOW / max(trimmed.size)))
        pad_h, pad_w = WINDOW - tensor.shape[1], WINDOW - tensor.shape[2]
        padding = (pad_w // 2, pad_w - pad_w // 2, pad_h // 2, pad_h - pad_h // 2)
        return [torch.nn.functional.pad(tensor.unsqueeze(0), padding, mode="reflect")[0]]

    image, _ = preprocess_image(path, black_clamp=black_clamp)
    if variant == "native":
        return [image_to_normalized_tensor(image)]
    if variant == "shape_only":
        return [torch.zeros(3, image.height, image.width)]
    if variant == "corners":
        tensor = image_to_normalized_tensor(image)
        c = CORNER
        return [tensor[:, :c, :c], tensor[:, :c, -c:], tensor[:, -c:, :c], tensor[:, -c:, -c:]]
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
def extract_features(paths, variant, device, progress=None, black_clamp=BLACK_CLAMP):
    """GAP features per input; ``image_index`` maps each row to its position in ``paths``."""
    model = build_backbone(device)
    features, image_index, shapes = [], [], []
    for i, path in enumerate(progress(paths) if progress else paths):
        tensors = variant_tensors(path, variant, black_clamp)
        batch = torch.stack(tensors).to(device)  # windows share one shape
        features.append(model(batch).cpu().numpy())
        image_index.extend([i] * len(tensors))
        shapes.extend([tuple(batch.shape[-2:])] * len(tensors))
    return (
        np.concatenate(features).astype(np.float32),
        np.asarray(image_index),
        np.asarray(shapes),
    )


def cached_features(frame, variant, cache_dir, device, progress=None, black_clamp=BLACK_CLAMP):
    """Load ``{variant}.npz`` from ``cache_dir`` or build it. ``frame`` needs ``path`` and ``destination_rel_path``."""
    cache_path = Path(cache_dir) / f"{variant}.npz"
    keys = frame["destination_rel_path"].to_numpy(dtype=str)  # str, not object: loads without pickle
    if cache_path.is_file():
        data = np.load(cache_path, allow_pickle=False)
        if not np.array_equal(data["keys"], keys):
            raise ValueError(f"{cache_path} was built for other images; delete it to rebuild.")
        if "black_clamp" not in data or int(data["black_clamp"]) != black_clamp:
            raise ValueError(f"{cache_path} was built with another black_clamp; use another cache_dir.")
        return data["features"], data["image_index"], data["shapes"]

    features, image_index, shapes = extract_features(
        frame["path"].tolist(), variant, device, progress=progress, black_clamp=black_clamp
    )
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        cache_path, features=features, image_index=image_index, shapes=shapes, keys=keys,
        black_clamp=black_clamp,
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


def paired_auc_difference(image_p_a, image_p_b, is_hcc, patients, n_boot=2000, seed=0):
    """Patient-level AUC(a) - AUC(b) on the same patients, with a paired bootstrap.

    Both series hold per-image HCC probabilities for the same images. Returns
    the difference, its 95% percentile interval, and the share of resamples in
    which b scores at least as well as a.
    """
    images = image_p_a.index.to_numpy()
    if not np.array_equal(images, image_p_b.index.to_numpy()):
        raise ValueError("Both variants must be scored on the same images.")
    frame = pd.DataFrame({
        "a": image_p_a.to_numpy(), "b": image_p_b.to_numpy(),
        "hcc": is_hcc[images], "patient": patients[images],
    }).groupby("patient").agg(a=("a", "mean"), b=("b", "mean"), hcc=("hcc", "first"))
    y, a, b = frame["hcc"].to_numpy(), frame["a"].to_numpy(), frame["b"].to_numpy()

    rng = np.random.default_rng(seed)
    diffs = np.asarray([
        roc_auc_score(y[s], a[s]) - roc_auc_score(y[s], b[s])
        for s in rng.integers(0, len(y), size=(n_boot, len(y)))
        if y[s].min() != y[s].max()
    ])
    return {
        "auc_difference": roc_auc_score(y, a) - roc_auc_score(y, b),
        "ci": tuple(np.percentile(diffs, [2.5, 97.5])),
        "share_b_not_worse": float((diffs <= 0).mean()),
    }
