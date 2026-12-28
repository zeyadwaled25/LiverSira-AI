"""ResNet18 training and patient-level evaluation for the CV classifier.

Moved from the notebook of the first native-aspect baseline, which is kept in
the archive (``notebooks/cv/README.md``). Behaviour is unchanged: HCC is the positive class (index
0), each Train patient carries equal total loss weight, the patient
probability is the mean of its image probabilities, and the checkpoint with
the lowest patient-level Validation log loss is kept.
"""

import copy
import random
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torchvision.models import ResNet18_Weights, resnet18, vit_b_16

from liversira_ai.cv.data.preprocessing import image_to_normalized_tensor

HCC_INDEX = 0
HEMANGIOMA_INDEX = 1


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def build_model(device, freeze_backbone=True, train_layer4=False):
    """ImageNet ResNet18 with a new two-class head.

    The backbone is frozen by default; ``train_layer4`` unfreezes its last block.
    """
    model = resnet18(weights=ResNet18_Weights.DEFAULT)
    if freeze_backbone:
        for parameter in model.parameters():
            parameter.requires_grad = False
    if train_layer4:
        for parameter in model.layer4.parameters():
            parameter.requires_grad = True
    model.fc = nn.Linear(model.fc.in_features, 2)
    return model.to(device)


def mae_to_torchvision(key):
    """Name of a MAE ViT-B/16 encoder weight in torchvision's ``vit_b_16``, or None for the decoder."""
    if key.startswith(("decoder", "mask_token")):
        return None
    if not key.startswith("blocks."):
        return (key.replace("cls_token", "class_token").replace("pos_embed", "encoder.pos_embedding")
                .replace("patch_embed.proj.", "conv_proj.").replace("norm.", "encoder.ln."))
    _, block, rest = key.split(".", 2)
    for old, new in (("norm1.", "ln_1."), ("norm2.", "ln_2."), ("attn.qkv.", "self_attention.in_proj_"),
                     ("attn.proj.", "self_attention.out_proj."), ("mlp.fc1.", "mlp.0."), ("mlp.fc2.", "mlp.3.")):
        rest = rest.replace(old, new)
    return f"encoder.layers.encoder_layer_{block}.{rest}"


def build_usf_mae(checkpoint_path, device, train_blocks=3):
    """The USF-MAE ultrasound encoder (ViT-B/16, arXiv 2510.22990) with a new two-class head on its class token.

    Only the last ``train_blocks`` of its 12 blocks, the final norm and the
    head are trained. Three blocks are the last quarter of the network, as
    layer4 is in ``build_model(train_layer4=True)``.
    """
    state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    state = {mae_to_torchvision(k): v for k, v in state.get("model", state).items()}
    state.pop(None, None)
    model = vit_b_16(weights=None)
    model.heads = nn.Identity()
    model.load_state_dict(state)  # strict: every encoder weight must be found, and nothing else
    for parameter in model.parameters():
        parameter.requires_grad = False
    for part in (*model.encoder.layers[-train_blocks:], model.encoder.ln):
        for parameter in part.parameters():
            parameter.requires_grad = True
    model.heads = nn.Linear(model.hidden_dim, 2)
    return model.to(device)


class ImageListDataset(torch.utils.data.Dataset):
    """In-memory PIL images -> (normalized tensor, label, patient id, weight).

    ``transform`` (PIL -> PIL) runs before ImageNet normalization, e.g. augmentation.
    """

    def __init__(self, images, labels, patients, weights=None, transform=None):
        self.images, self.labels, self.patients = list(images), np.asarray(labels), list(patients)
        self.weights = np.ones(len(self.images), np.float32) if weights is None else np.asarray(weights, np.float32)
        self.transform = transform

    def __len__(self):
        return len(self.images)

    def __getitem__(self, i):
        image = self.transform(self.images[i]) if self.transform else self.images[i]
        return (image_to_normalized_tensor(image), torch.tensor(int(self.labels[i])), self.patients[i],
                torch.tensor(float(self.weights[i])))


def keep_frozen_batchnorm(model):
    """Put BatchNorm layers whose weights are frozen back in eval mode after ``model.train()``.

    Otherwise their running statistics would still update.
    """
    for module in model.modules():
        if isinstance(module, nn.modules.batchnorm._BatchNorm):
            if not any(p.requires_grad for p in module.parameters()):
                module.eval()


def patient_balanced_weights(patient_ids):
    """1 / images of the patient, normalized to mean 1: equal total weight per patient."""
    counts = pd.Series(patient_ids).groupby(pd.Series(patient_ids)).transform("count")
    raw = 1.0 / counts.to_numpy(dtype=np.float32)
    return raw / raw.mean()


def compute_metrics(y_true, hcc_probabilities, loss=None, threshold=0.5):
    """Metrics with HCC (index 0) as the positive class; ``confusion_matrix`` is a plain list."""
    y_true = np.asarray(y_true, dtype=int)
    hcc_probabilities = np.asarray(hcc_probabilities, dtype=float)
    predictions = np.where(hcc_probabilities >= threshold, HCC_INDEX, HEMANGIOMA_INDEX)
    cm = confusion_matrix(y_true, predictions, labels=[HCC_INDEX, HEMANGIOMA_INDEX])
    tp, fn, fp, tn = cm.ravel()
    both_classes = len(np.unique(y_true)) == 2

    result = {
        "accuracy": float(accuracy_score(y_true, predictions)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, predictions)),
        "hcc_sensitivity": float(recall_score(y_true, predictions, pos_label=HCC_INDEX, zero_division=0)),
        "specificity": float(recall_score(y_true, predictions, pos_label=HEMANGIOMA_INDEX, zero_division=0)),
        "precision": float(precision_score(y_true, predictions, pos_label=HCC_INDEX, zero_division=0)),
        "f1": float(f1_score(y_true, predictions, pos_label=HCC_INDEX, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true == HCC_INDEX, hcc_probabilities)) if both_classes else float("nan"),
        "pr_auc": float(average_precision_score(y_true == HCC_INDEX, hcc_probabilities)) if both_classes else float("nan"),
        "tp": int(tp), "fn": int(fn), "fp": int(fp), "tn": int(tn),
        "confusion_matrix": cm.tolist(),  # a list, so torch.load(weights_only=True) accepts it
    }
    if loss is not None:
        result["loss"] = float(loss)
    return result


@torch.no_grad()
def evaluate(model, loader, device):
    """Image- and patient-level metrics; the loader yields (images, labels, patient_ids, weights)."""
    model.eval()
    criterion = nn.CrossEntropyLoss()
    total_loss, labels_all, probabilities_all, patients_all = 0.0, [], [], []
    for images, labels, patient_ids, _weights in loader:
        images, labels = images.to(device, non_blocking=True), labels.to(device, non_blocking=True)
        logits = model(images)
        total_loss += float(criterion(logits, labels).item()) * len(images)
        labels_all.extend(labels.cpu().numpy().tolist())
        probabilities_all.extend(torch.softmax(logits, dim=1)[:, HCC_INDEX].cpu().numpy().tolist())
        patients_all.extend(list(patient_ids))

    image_metrics = compute_metrics(labels_all, probabilities_all, loss=total_loss / len(loader.dataset))

    frame = pd.DataFrame({"patient_group_id": patients_all, "label": labels_all, "hcc_probability": probabilities_all})
    if (frame.groupby("patient_group_id")["label"].nunique() != 1).any():
        raise ValueError("A patient has images with different labels.")
    by_patient = frame.groupby("patient_group_id", as_index=False).agg(
        label=("label", "first"), hcc_probability=("hcc_probability", "mean"), n_images=("hcc_probability", "size"),
    )
    y = by_patient["label"].to_numpy(dtype=int)
    p = by_patient["hcc_probability"].to_numpy(dtype=float)
    patient_loss = log_loss((y == HCC_INDEX).astype(int), np.clip(p, 1e-7, 1 - 1e-7), labels=[0, 1])

    return {
        "image": image_metrics,
        "patient": compute_metrics(y, p, loss=patient_loss),
        "patient_predictions": by_patient,
        "image_probabilities": np.asarray(probabilities_all),  # HCC probability, in loader order
    }


def train_classifier(
    model, train_loader, val_loader, device, *,
    learning_rate=1e-4, weight_decay=1e-4, max_epochs=15, patience=4,
    accumulation_steps=4, seed=42, progress=None, select_best=True,
):
    """Train with patient-weighted cross-entropy; keep the epoch with the lowest patient Validation log loss.

    The train loader yields (images, labels, patient_ids, sample_weights).
    ``progress(iterable, epoch)`` may wrap the batch loop (e.g. tqdm).
    With ``select_best=False`` it trains exactly ``max_epochs`` and keeps the
    last epoch: ``val_loader`` is then only scored, never used to choose.
    Returns the kept model (loaded), the history and its Validation result.
    """
    set_seed(seed)
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=learning_rate, weight_decay=weight_decay)
    criterion = nn.CrossEntropyLoss(reduction="none")

    history, best_state, best_validation, best_epoch = [], None, None, None
    best_loss, stale, started = float("inf"), 0, time.perf_counter()
    steps = len(train_loader)

    for epoch in range(1, max_epochs + 1):
        model.train()
        keep_frozen_batchnorm(model)
        optimizer.zero_grad(set_to_none=True)
        weighted_sum, weight_total = 0.0, 0.0
        batches = enumerate(train_loader)
        for step, (images, labels, _patients, weights) in (progress(batches, epoch) if progress else batches):
            images, labels, weights = (t.to(device, non_blocking=True) for t in (images, labels, weights))
            per_image = criterion(model(images), labels) * weights
            (per_image.mean() / accumulation_steps).backward()
            weighted_sum += float(per_image.sum().detach().item())
            weight_total += float(weights.sum().detach().item())

            last = step + 1 == steps
            if (step + 1) % accumulation_steps == 0 or last:
                remainder = (step + 1) % accumulation_steps
                if last and remainder:  # scale the final partial group to a full one
                    for parameter in trainable:
                        if parameter.grad is not None:
                            parameter.grad.mul_(accumulation_steps / remainder)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)

        validation = evaluate(model, val_loader, device)
        image, patient = validation["image"], validation["patient"]
        history.append({
            "epoch": epoch,
            "train_patient_weighted_loss": weighted_sum / max(weight_total, 1e-12),
            "val_image_loss": image["loss"], "val_patient_log_loss": patient["loss"],
            "val_image_accuracy": image["accuracy"], "val_patient_accuracy": patient["accuracy"],
            "val_patient_hcc_sensitivity": patient["hcc_sensitivity"], "val_patient_specificity": patient["specificity"],
            "val_patient_f1": patient["f1"], "val_patient_roc_auc": patient["roc_auc"],
        })
        if not select_best or patient["loss"] < best_loss:
            best_loss, best_epoch, stale = patient["loss"], epoch, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_validation = copy.deepcopy(validation)
        else:
            stale += 1
            if stale >= patience:
                break

    model.load_state_dict(best_state)
    model.eval()
    return {
        "model": model,
        "history": pd.DataFrame(history),
        "best_epoch": best_epoch,
        "best_patient_log_loss": best_loss,
        "best_validation": best_validation,
        "seconds": time.perf_counter() - started,
    }
