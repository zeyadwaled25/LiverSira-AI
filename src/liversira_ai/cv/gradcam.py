"""Grad-CAM on a ResNet's last block, and how much of it falls inside a box."""

import numpy as np
import torch
import torch.nn.functional as F


def grad_cam(model, tensor, target):
    """Grad-CAM (H x W, >= 0) of logit ``target`` at ``model.layer4``, upsampled to the input size."""
    captured = {}
    hook = model.layer4.register_forward_hook(lambda _m, _i, out: captured.update(a=out))
    try:
        with torch.enable_grad():
            logits = model(tensor.unsqueeze(0))
            activations = captured["a"]
            grads = torch.autograd.grad(logits[0, target], activations)[0]
    finally:
        hook.remove()
    cam = F.relu((grads.mean(dim=(2, 3), keepdim=True) * activations).sum(1, keepdim=True))
    cam = F.interpolate(cam, size=tensor.shape[1:], mode="bilinear", align_corners=False)[0, 0]
    return cam.detach().cpu().numpy()


def box_mask(shape, box):
    """Boolean H x W mask of a (top, left, bottom, right) box, clipped to the image."""
    top, left, bottom, right = (int(round(v)) for v in box)
    mask = np.zeros(shape, dtype=bool)
    mask[max(top, 0):max(bottom, 0), max(left, 0):max(right, 0)] = True
    return mask


def mass_in_box(cam, box):
    """Share of the CAM's total mass inside ``box`` (nan for an all-zero CAM)."""
    total = float(cam.sum())
    return float(cam[box_mask(cam.shape, box)].sum()) / total if total > 0 else float("nan")
