"""Tests for the CV training and evaluation code, with a tiny model on synthetic data."""

import numpy as np
import pytest
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from liversira_ai.cv.training import (
    compute_metrics,
    evaluate,
    keep_frozen_batchnorm,
    mae_to_torchvision,
    patient_balanced_weights,
    train_classifier,
)


class _Toy(Dataset):
    """Feature 0 carries the label; two images per patient."""

    def __init__(self, n=40, seed=0):
        rng = np.random.default_rng(seed)
        self.labels = np.array([(i // 2) % 2 for i in range(n)])
        self.x = rng.normal(size=(n, 4)).astype(np.float32)
        self.x[:, 0] += np.where(self.labels == 0, 2.0, -2.0)
        self.patients = [f"p{i // 2}" for i in range(n)]

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        return torch.from_numpy(self.x[i]), torch.tensor(self.labels[i]), self.patients[i], torch.tensor(1.0)


def test_compute_metrics_hcc_positive_and_plain_list() -> None:
    m = compute_metrics([0, 0, 1, 1], [0.9, 0.4, 0.2, 0.6])
    assert (m["tp"], m["fn"], m["fp"], m["tn"]) == (1, 1, 1, 1)
    assert m["confusion_matrix"] == [[1, 1], [1, 1]]
    assert m["roc_auc"] == 0.75


def test_patient_balanced_weights() -> None:
    w = patient_balanced_weights(["a", "a", "b"])
    assert w[0] == w[1] and w[2] == pytest.approx(2 * w[0]) and w.mean() == pytest.approx(1)


def test_keep_frozen_batchnorm_only_touches_frozen_layers() -> None:
    model = nn.Sequential(nn.BatchNorm1d(4), nn.BatchNorm1d(4))
    for p in model[0].parameters():
        p.requires_grad = False
    model.train()
    keep_frozen_batchnorm(model)
    assert not model[0].training and model[1].training


def test_evaluate_and_train_on_a_separable_toy() -> None:
    torch.manual_seed(0)
    model = nn.Linear(4, 2)
    train = DataLoader(_Toy(seed=0), batch_size=1, shuffle=True)
    val = DataLoader(_Toy(seed=1), batch_size=1)

    before = evaluate(model, val, "cpu")
    assert len(before["patient_predictions"]) == 20  # 40 images, 2 per patient

    result = train_classifier(model, train, val, "cpu", learning_rate=0.05, max_epochs=5, patience=5)
    assert result["best_validation"]["patient"]["roc_auc"] == 1.0
    assert result["best_epoch"] == result["history"]["val_patient_log_loss"].idxmin() + 1
    again = evaluate(result["model"], val, "cpu")["patient"]["loss"]
    assert again == pytest.approx(result["best_patient_log_loss"])  # the best state is the one returned


def test_fixed_epochs_keep_the_last_state_and_list_dataset() -> None:
    from PIL import Image
    from liversira_ai.cv.training import ImageListDataset, build_model

    data = ImageListDataset([Image.new("RGB", (8, 8), (v, v, v)) for v in (10, 200)], [0, 1], ["a", "b"])
    image, label, patient, weight = data[1]
    assert image.shape == (3, 8, 8) and int(label) == 1 and patient == "b" and float(weight) == 1.0

    torch.manual_seed(0)
    model = nn.Linear(4, 2)
    train = DataLoader(_Toy(seed=0), batch_size=4, shuffle=True)
    val = DataLoader(_Toy(seed=1), batch_size=4)
    result = train_classifier(model, train, val, "cpu", learning_rate=0.05, max_epochs=3, patience=1, select_best=False)
    assert len(result["history"]) == 3 and result["best_epoch"] == 3

    resnet = build_model("cpu", train_layer4=True)
    trainable = {n.split(".")[0] for n, p in resnet.named_parameters() if p.requires_grad}
    assert trainable == {"layer4", "fc"}


def test_mae_names_cover_the_whole_vit_encoder() -> None:
    from torchvision.models import vit_b_16

    block = [f"{layer}.{kind}" for layer in ("norm1", "norm2", "attn.qkv", "attn.proj", "mlp.fc1", "mlp.fc2")
             for kind in ("weight", "bias")]
    mae = ["cls_token", "pos_embed", "patch_embed.proj.weight", "patch_embed.proj.bias", "norm.weight", "norm.bias",
           *(f"blocks.{i}.{name}" for i in range(12) for name in block)]
    with torch.device("meta"):  # names only, no memory
        encoder = {name for name in vit_b_16().state_dict() if not name.startswith("heads.")}
    assert {mae_to_torchvision(name) for name in mae} == encoder
    assert all(mae_to_torchvision(name) is None
               for name in ("mask_token", "decoder_pos_embed", "decoder_blocks.0.norm1.weight", "decoder_norm.bias"))
