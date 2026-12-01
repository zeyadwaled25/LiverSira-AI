"""Train the CV classifier from a YAML config.

    python scripts/cv/train.py configs/cv/full_image_layer4_aug.yaml

Only the Train and Validation rows of the patient split are read; Test is never
loaded. With ``epochs: cv`` the epoch count is chosen first by patient-grouped
K-fold CV on Train: the epoch with the lowest mean held-out patient log loss.
Each seed then trains on all of Train for that fixed number of epochs (the
Validation split is scored, never used to choose anything), and the ensemble is
the mean HCC probability of the seeds. Every checkpoint carries the resolved config.
"""

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import yaml
from PIL import ImageOps
from sklearn.metrics import log_loss
from sklearn.model_selection import StratifiedGroupKFold
from torch.utils.data import DataLoader
from torchvision import transforms

from liversira_ai.common.provenance import git_commit, sha256_file
from liversira_ai.common.paths import CV_PROCESSED_DIR, ROOT
from liversira_ai.cv.data.preprocessing import (
    CLASS_TO_INDEX, PREPROCESSING_VERSION, preprocess_image, preprocess_image_square, resize_short_side_no_pad,
)
from liversira_ai.cv.shortcut_probes import patient_metrics
from liversira_ai.cv.training import (
    HCC_INDEX, ImageListDataset, build_model, compute_metrics, evaluate, patient_balanced_weights, train_classifier,
)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# input.resize: native aspect (short side 224) or a plain resize to 224 x 224
INPUTS = {"native": preprocess_image, "square_224": preprocess_image_square}


def make_augment(policy):
    """PIL -> PIL train-time augmentation from the config block, or None when it is off."""
    if not policy:
        return None
    if "random_resized_crop" in policy:
        rrc = policy["random_resized_crop"]
        return transforms.RandomResizedCrop(rrc["size"], scale=tuple(rrc["scale"]), ratio=tuple(rrc["ratio"]))
    jitter = transforms.ColorJitter(brightness=policy.get("brightness", 0), contrast=policy.get("contrast", 0))
    min_crop = policy.get("min_crop", 1.0)

    def augment(image):
        w, h = image.size
        cw, ch = round(w * random.uniform(min_crop, 1.0)), round(h * random.uniform(min_crop, 1.0))
        left, top = random.randint(0, w - cw), random.randint(0, h - ch)
        image = resize_short_side_no_pad(image.crop((left, top, left + cw, top + ch)), short_side=min(w, h))
        if policy.get("hflip") and random.random() < 0.5:
            image = ImageOps.mirror(image)
        return jitter(image)

    return augment


def choose_epochs(histories):
    """1-based epoch with the lowest mean held-out patient log loss across folds, and the mean curve."""
    curve = pd.concat(histories).groupby("epoch")[["val_patient_log_loss", "val_patient_roc_auc"]].mean()
    return int(curve["val_patient_log_loss"].idxmin()), curve


def load_split(split, resize):
    """Train and Validation rows of the patient split with their preprocessed images (Test is dropped first)."""
    root = Path(CV_PROCESSED_DIR) / split
    metadata_path = root / "patient_split_metadata.csv"
    frame = pd.read_csv(metadata_path)
    frame = frame[frame["split"].isin(["train", "val"])].reset_index(drop=True)
    train_patients = set(frame.loc[frame["split"] == "train", "patient_group_id"])
    if train_patients & set(frame.loc[frame["split"] == "val", "patient_group_id"]):
        raise ValueError("Train/Validation patient overlap.")
    frame["image"] = [INPUTS[resize](root / Path(p.replace("\\", "/")))[0] for p in frame["destination_rel_path"]]
    frame["y"] = frame["label"].map(CLASS_TO_INDEX)
    return frame, sha256_file(metadata_path)


def loaders(frame, fit, score, augment, seed):
    """Batch size 1: native-aspect images differ in size and are never padded."""
    f, s = frame.loc[fit], frame.loc[score]
    fit_set = ImageListDataset(f["image"], f["y"], f["patient_group_id"],
                               patient_balanced_weights(f["patient_group_id"]), transform=augment)
    score_set = ImageListDataset(s["image"], s["y"], s["patient_group_id"])
    return (DataLoader(fit_set, batch_size=1, shuffle=True, generator=torch.Generator().manual_seed(seed)),
            DataLoader(score_set, batch_size=1, shuffle=False))


def new_model(cfg):
    model = build_model(DEVICE, train_layer4=cfg["model"]["train_layer4"])
    # With one image per batch BatchNorm statistics are meaningless: keep every BN frozen
    # (train_classifier puts BN layers without trainable weights in eval mode).
    for module in model.modules():
        if isinstance(module, nn.BatchNorm2d):
            module.requires_grad_(False)
    return model


def fit_model(cfg, frame, fit, score, seed, epochs, label):
    started = time.perf_counter()

    def log(batches, epoch):
        print(f"  {label} epoch {epoch}/{epochs} ({time.perf_counter() - started:.0f}s)", flush=True)
        return batches

    fit_loader, score_loader = loaders(frame, fit, score, make_augment(cfg["augmentation"]), seed)
    t = cfg["training"]
    torch.manual_seed(seed)  # the new head's initial weights
    return train_classifier(
        new_model(cfg), fit_loader, score_loader, DEVICE, learning_rate=t["learning_rate"],
        weight_decay=t["weight_decay"], accumulation_steps=t["accumulation_steps"], max_epochs=epochs,
        seed=seed, select_best=False, progress=log,
    ), score_loader


def select_epochs(cfg, frame, train_idx, out):
    sel = cfg["epoch_selection"]
    train = frame.loc[train_idx]
    folds = StratifiedGroupKFold(n_splits=sel["folds"], shuffle=True, random_state=sel["seed"]).split(
        train_idx, train["y"], train["patient_group_id"])
    histories = []
    for k, (fit, held) in enumerate(folds):
        result, _ = fit_model(cfg, frame, train_idx[fit], train_idx[held], sel["seed"], sel["max_epochs"], f"cv fold {k}")
        histories.append(result["history"].assign(fold=k))
    epochs, curve = choose_epochs(histories)
    pd.concat(histories).to_csv(out / "cv_folds.csv", index=False)
    curve.to_csv(out / "cv_curve.csv")
    print(curve.round(4).to_string(), f"\nchosen epochs: {epochs}", flush=True)
    return epochs


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("config", type=Path)
    cfg = yaml.safe_load(parser.parse_args().config.read_text(encoding="utf-8"))
    if cfg["input"]["preprocessing"] != PREPROCESSING_VERSION:
        raise ValueError(f"Config asks for preprocessing {cfg['input']['preprocessing']}, code is {PREPROCESSING_VERSION}.")

    out = ROOT / "models" / "cv" / cfg["name"]
    out.mkdir(parents=True, exist_ok=True)
    frame, metadata_sha = load_split(cfg["input"]["split"], cfg["input"]["resize"])
    train_idx = np.flatnonzero(frame["split"] == "train")
    val_idx = np.flatnonzero(frame["split"] == "val")
    print({"device": str(DEVICE), "train_images": len(train_idx), "val_images": len(val_idx), "test_loaded": False})

    epochs = cfg["training"]["epochs"]
    if epochs == "cv":
        epochs = select_epochs(cfg, frame, train_idx, out)
    resolved = {**cfg, "training": {**cfg["training"], "epochs": int(epochs), "epochs_from": cfg["training"]["epochs"]}}
    (out / "config.yaml").write_text(yaml.safe_dump(resolved, sort_keys=False), encoding="utf-8")

    val = frame.loc[val_idx]
    is_hcc = (frame["y"] == HCC_INDEX).to_numpy(dtype=int)
    patients = frame["patient_group_id"].astype(str).to_numpy()
    seed_p, per_seed = {}, {}
    for seed in cfg["training"]["seeds"]:
        result, val_loader = fit_model(cfg, frame, train_idx, val_idx, seed, int(epochs), f"seed {seed}")
        scored = evaluate(result["model"], val_loader, DEVICE)
        seed_p[seed] = scored["image_probabilities"]
        per_seed[seed] = scored["patient"]
        torch.save({
            "model_state_dict": result["model"].state_dict(),
            "architecture": cfg["model"]["architecture"],
            "class_to_index": CLASS_TO_INDEX,
            "config": resolved,
            "seed": seed,
            "epochs": int(epochs),
            "preprocessing": PREPROCESSING_VERSION,
            "split_metadata_sha256": metadata_sha,
            "git_commit": git_commit(),
            "val_patient_metrics": scored["patient"],
            "history": result["history"].to_dict("list"),
        }, out / f"seed{seed}.pt")
        print(f"seed {seed}: val patient AUC {scored['patient']['roc_auc']:.4f}, "
              f"log loss {scored['patient']['loss']:.4f}", flush=True)

    ensemble = np.mean(list(seed_p.values()), axis=0)
    by_patient = (pd.DataFrame({"patient": val["patient_group_id"].to_numpy(), "y": val["y"].to_numpy(), "p": ensemble})
                  .groupby("patient").agg(y=("y", "first"), p=("p", "mean")))
    y, p = by_patient["y"].to_numpy(), by_patient["p"].to_numpy()
    loss = log_loss((y == HCC_INDEX).astype(int), np.clip(p, 1e-7, 1 - 1e-7), labels=[0, 1])
    with_ci = patient_metrics(pd.Series(ensemble, index=val_idx), is_hcc, patients)
    summary = {
        "name": cfg["name"], "epochs": int(epochs), "seeds": list(seed_p),
        "val_patient_per_seed": {s: {k: m[k] for k in ("roc_auc", "loss", "accuracy", "hcc_sensitivity", "specificity")}
                                 for s, m in per_seed.items()},
        "val_patient_ensemble": {**compute_metrics(y, p, loss=loss), "auc_ci": with_ci["auc_ci"],
                                 "accuracy_ci": with_ci["accuracy_ci"], "image_auc": with_ci["image_auc"]},
        "test_loaded": False,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=float), encoding="utf-8")
    val.drop(columns="image").assign(**{f"p_seed{s}": v for s, v in seed_p.items()}, p_ensemble=ensemble).to_csv(
        out / "val_predictions.csv", index=False)
    print(json.dumps(summary["val_patient_ensemble"], indent=2, default=float))


if __name__ == "__main__":
    main()
