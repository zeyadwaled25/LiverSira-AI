"""One box around the lesion: the detector (Faster R-CNN, one class), its training data and its tests.

This is detector v4 (28 December 2026), moved from its notebook. Most of the code came from v3, word for word; v4
changed three training settings, trains three times and judges the last epoch, so nothing is chosen on Validation.
``scripts/cv/train_lesion_detector.py`` trains and evaluates it.

- The diagnosis is never an input or a target. It only splits the results by class.
- A **hit** is a box with IoU >= 0.5 against the box from the caliper marks.
- **Clean** images (``clean_twin``, ``near_twin``) never had marks on them. They are what a user uploads, so the
  rule counts them alone. Images with erased marks score higher, because the erased place still helps.
- **T3:** the erased area is moved away from the lesion on a clean image. The box must not follow it.

Images are RGB arrays, boxes are [x0, y0, x1, y1] in pixels. Test rows are dropped by ``load_tables`` unless they
are asked for by name.
"""

import json
import math
import random
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torchvision
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

from liversira_ai.cv.mark_erasing import decoy_mask, erase, image_seed, read_mask, read_rgb, shift_layout

ARCH = "fasterrcnn_resnet50_fpn_v2"
MIN_SIZE, MAX_SIZE = 640, 1066
IOU_HIT = 0.5
SUCCESS_HIT_RATE = 0.70  # of the clean images of each class
FOLLOW_MAX = 0.10        # T3, both classes together
N_BOOT = 1000
BOX_MARGIN = 1.15        # the box side is this many diameters (caliper_points.CFG["box_margin"])
BOOTSTRAP_SEED = 42
CLEAN_SOURCES = ("clean_twin", "near_twin")
CLASSES = ("HCC", "Hemangioma")


# ── data ──────────────────────────────────────────────────────

def load_tables(data_dir, splits=("train", "val")):
    """One row per image with its boxes. Rows of other splits are dropped here, before any image is read."""
    images, boxes = (pd.read_csv(Path(data_dir) / f"{name}.csv") for name in ("lesion_images", "lesion_boxes"))
    assert images.groupby("patient_group_id")["split"].nunique().max() == 1, "a patient is in two splits"
    images, boxes = (t[t["split"].isin(splits)].reset_index(drop=True) for t in (images, boxes))
    images["boxes"] = images["boxes_json"].apply(lambda s: np.array(json.loads(s), np.float32).reshape(-1, 4))
    images["diameters"] = images["diameters_px_json"].apply(lambda s: np.array(json.loads(s), np.float32))
    first = boxes.sort_values("caliper_rel").drop_duplicates("train_image_rel").set_index("train_image_rel")
    images["caliper_rel"] = images["train_image_rel"].map(first["caliper_rel"])
    images["inpaint_rel"] = images["train_image_rel"].map(first["inpaint_rel"])
    return images


def load_eval_image(data_dir, r):
    """What the model sees at evaluation: clean frames as they are, inpainted frames as equalized erased frames."""
    if r["image_source"] in CLEAN_SOURCES:
        return read_rgb(Path(data_dir) / r["train_image_rel"])
    return read_rgb(r["erased_path"])


def augment(rgb, boxes, rng):
    h, w = rgb.shape[:2]
    boxes = boxes.copy()
    if rng.random() < 0.5:  # horizontal flip only (depth direction kept)
        rgb = rgb[:, ::-1].copy()
        boxes[:, [0, 2]] = w - 1 - boxes[:, [2, 0]]
    if rng.random() < 0.7:
        s = float(rng.uniform(0.85, 1.15))
        tx, ty = float(rng.uniform(-0.08, 0.08) * w), float(rng.uniform(-0.08, 0.08) * h)
        A = np.array([[s, 0, (1 - s) * w / 2 + tx], [0, s, (1 - s) * h / 2 + ty]], np.float32)
        new = cv2.warpAffine(rgb, A, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        nb = boxes.copy()
        nb[:, [0, 2]] = boxes[:, [0, 2]] * s + A[0, 2]
        nb[:, [1, 3]] = boxes[:, [1, 3]] * s + A[1, 2]
        nb[:, [0, 2]] = nb[:, [0, 2]].clip(0, w - 1); nb[:, [1, 3]] = nb[:, [1, 3]].clip(0, h - 1)
        area0 = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1]) * s * s
        area1 = (nb[:, 2] - nb[:, 0]) * (nb[:, 3] - nb[:, 1])
        if np.all(area1 >= 0.6 * area0):
            rgb, boxes = new, nb
    f = rgb.astype(np.float32) / 255.0
    if rng.random() < 0.8:
        f = f * float(rng.uniform(0.8, 1.2)) + float(rng.uniform(-0.08, 0.08))
        f = np.clip(f, 0, 1) ** float(rng.uniform(0.8, 1.25))
    if rng.random() < 0.3:
        f = f * (1 + rng.normal(0, 0.08, f.shape[:2])[..., None].astype(np.float32))
    if rng.random() < 0.2:
        f = cv2.GaussianBlur(f, (3, 3), 0)
    return np.clip(f * 255, 0, 255).astype(np.uint8), boxes


class NumberedDraws:
    """Numbers the draws, so that an image drawn twice in an epoch does not get the same augmentation twice."""

    def __init__(self, sampler):
        self.sampler = sampler

    def __iter__(self):
        return ((n, i) for n, i in enumerate(self.sampler))

    def __len__(self):
        return len(self.sampler)


class LesionDataset(torch.utils.data.Dataset):
    """Training images. ``bank`` holds the decoy shapes; set ``epoch`` before each epoch.

    ``paired_p``: a clean image is swapped for its erased caliper copy. ``decoy_p``: an image gets a decoy.
    """

    def __init__(self, frame, data_dir, seed, bank, paired_p, decoy_p):
        self.f = frame.reset_index(drop=True)
        self.dir = Path(data_dir)
        self.epoch = 0
        self.seed = seed
        self.bank, self.paired_p, self.decoy_p = bank, paired_p, decoy_p

    def __len__(self):
        return len(self.f)

    def __getitem__(self, draw):
        n, i = draw
        r = self.f.iloc[i]
        boxes = r["boxes"].copy()
        rng = np.random.default_rng(self.seed * 100003 + self.epoch * 7919 + n)
        if r["image_source"] in CLEAN_SOURCES and isinstance(r.get("erased_path"), str) and rng.random() < self.paired_p:
            rgb = read_rgb(r["erased_path"])            # same frame, erased caliper version, same box
        else:
            rgb = load_eval_image(self.dir, r)
        if rng.random() < self.decoy_p:
            m = decoy_mask(rgb, boxes, rng, self.bank)
            if m is not None:
                rgb = erase(rgb, m, int(rng.integers(2 ** 31)))
        rgb, boxes = augment(rgb, boxes, rng)
        img = torch.from_numpy(np.ascontiguousarray(rgb)).permute(2, 0, 1).float() / 255.0
        target = {"boxes": torch.as_tensor(boxes, dtype=torch.float32),
                  "labels": torch.ones((len(boxes),), dtype=torch.int64),  # single class: lesion
                  "image_id": torch.tensor(i)}
        return img, target


def collate(batch):
    return tuple(zip(*batch))


# ── model and training ────────────────────────────────────────

def build_model(weights="DEFAULT"):
    """The network with one class. ``weights="DEFAULT"`` starts from COCO; use None when a checkpoint is loaded next."""
    model = getattr(torchvision.models.detection, ARCH)(
        weights=weights, weights_backbone=None, min_size=MIN_SIZE, max_size=MAX_SIZE, box_detections_per_img=20)
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, 2)  # background + lesion
    return model


def train(images, data_dir, bank, seed, cfg, device):
    """Train one model on the Train rows. Returns the model of the last epoch and one row per epoch.

    Validation is not looked at. ``cfg`` is the YAML config (``configs/cv/lesion_detector/v4.yaml``).
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    tr = images[images["split"] == "train"].copy()
    ds = LesionDataset(tr, data_dir, seed, bank, cfg["paired_p"], cfg["decoy_p"])
    weights = np.where(tr.image_source.isin(CLEAN_SOURCES), cfg["clean_weight"], 1.0)
    sampler = torch.utils.data.WeightedRandomSampler(torch.as_tensor(weights, dtype=torch.double), num_samples=len(tr),
                                                     replacement=True, generator=torch.Generator().manual_seed(seed))
    dl = torch.utils.data.DataLoader(ds, batch_size=cfg["batch_size"], sampler=NumberedDraws(sampler), collate_fn=collate,
                                     num_workers=cfg["workers"], drop_last=True, persistent_workers=False)  # new workers see ds.epoch
    model = build_model().to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.SGD(params, lr=cfg["learning_rate"], momentum=0.9, weight_decay=cfg["weight_decay"])
    total = max(1, cfg["epochs"] * len(dl))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda it: min(1.0, (it + 1) / cfg["warmup_iterations"]) * 0.5 * (1 + math.cos(math.pi * min(it, total) / total)))
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    history = []
    for epoch in range(cfg["epochs"]):
        model.train()
        ds.epoch = epoch
        t0, losses = time.time(), []
        for ims, tgts in dl:
            ims = [i.to(device) for i in ims]
            tgts = [{k: v.to(device) for k, v in t.items()} for t in tgts]
            with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                loss = sum(model(ims, tgts).values())
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, 10.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            losses.append(float(loss.detach()))
        history.append({"seed": seed, "epoch": epoch + 1, "train_loss": float(np.mean(losses)), "sec": round(time.time() - t0)})
        print(history[-1], flush=True)
    assert all(torch.isfinite(v).all() for v in model.state_dict().values()), f"seed {seed}: the training diverged"
    return model, pd.DataFrame(history)


# ── boxes and scores ──────────────────────────────────────────

def iou(a, b):
    ix0, iy0, ix1, iy1 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


@torch.no_grad()
def predict(model, frame, data_dir, image_fn=None, batch=8):
    """The box with the highest score and that score, for each image; (None, 0.0) when there is no box."""
    model.eval()
    device = next(model.parameters()).device
    out = []
    rows = frame.reset_index(drop=True)
    for s in range(0, len(rows), batch):
        ims = []
        for _, r in rows.iloc[s:s + batch].iterrows():
            rgb = load_eval_image(data_dir, r) if image_fn is None else image_fn(r)
            ims.append(torch.from_numpy(np.ascontiguousarray(rgb)).permute(2, 0, 1).float().div(255).to(device))
        with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
            preds = model(ims)
        for p in preds:
            if len(p["boxes"]):
                k = int(torch.argmax(p["scores"]))
                out.append((p["boxes"][k].float().cpu().numpy(), float(p["scores"][k])))
            else:
                out.append((None, 0.0))
    return out


def score_predictions(frame, preds, gt_col="boxes"):
    rows = []
    for (_, r), (pb, sc) in zip(frame.reset_index(drop=True).iterrows(), preds):
        gts = r[gt_col]
        if pb is None:
            best_iou, gi = 0.0, 0
        else:
            ious = [iou(pb, g) for g in gts]
            gi = int(np.argmax(ious)); best_iou = float(ious[gi])
        gt_d = float(r["diameters"][gi]) if len(r["diameters"]) > gi else np.nan
        pred_d = float(max(pb[2] - pb[0], pb[3] - pb[1]) / BOX_MARGIN) if pb is not None else np.nan
        rows.append({"train_image_rel": r["train_image_rel"], "label": r["label"], "patient_group_id": r["patient_group_id"],
                     "image_source": r["image_source"], "n_boxes": len(gts), "iou": best_iou, "hit": best_iou >= IOU_HIT,
                     "score": sc, "pred_box": None if pb is None else [round(float(v), 1) for v in pb],
                     "gt_diameter_px": gt_d, "pred_diameter_px": pred_d,
                     "diameter_abs_err_px": abs(pred_d - gt_d) if pb is not None else np.nan,
                     "diameter_rel_err": abs(pred_d - gt_d) / gt_d if pb is not None and gt_d > 0 else np.nan})
    return pd.DataFrame(rows)


def patient_bootstrap_ci(df, col="hit", n_boot=N_BOOT, seed=BOOTSTRAP_SEED):
    """95% CI of an image-level rate, resampling patients (images of one patient are not independent)."""
    if df.empty:
        return [np.nan, np.nan]
    g = df.groupby("patient_group_id")[col].agg(["sum", "count"])
    s, c = g["sum"].to_numpy(float), g["count"].to_numpy(float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(g), size=(n_boot, len(g)))
    rates = s[idx].sum(1) / np.maximum(c[idx].sum(1), 1)
    return [round(float(np.quantile(rates, 0.025)), 4), round(float(np.quantile(rates, 0.975)), 4)]


def summarize(df, ci=True):
    def one(g):
        return {"n_images": int(len(g)), "n_patients": int(g.patient_group_id.nunique()),
                "mean_iou": round(float(g.iou.mean()), 4), "hit_rate_iou50": round(float(g.hit.mean()), 4),
                **({"hit_rate_95ci_patients": patient_bootstrap_ci(g)} if ci else {}),
                "diameter_mae_px": round(float(g.diameter_abs_err_px.mean()), 2),
                "diameter_median_rel_err": round(float(g.diameter_rel_err.median()), 4)}
    out = {"all": one(df)}
    for lab, g in df.groupby("label"):
        out[str(lab)] = one(g)
        clean = g[g.image_source.isin(CLEAN_SOURCES)]
        if len(clean):
            out[f"{lab}|clean"] = one(clean)
        er = g[~g.image_source.isin(CLEAN_SOURCES)]
        if len(er):
            out[f"{lab}|erased"] = one(er)
    for src, g in df.groupby("image_source"):
        out[f"source={src}"] = one(g)
    return out


def evaluate(model, images, data_dir, raw_root):
    """One row per image and per way of showing it: hit or not, and for T3 whether the box follows the moved area.

    ``shown``: "as in v3" (clean images as they are, the others erased), "raw caliper", "erased caliper" or "T3".
    """
    data_dir, raw_root = Path(data_dir), Path(raw_root)

    def score(frame, image_fn=None):
        return score_predictions(frame, predict(model, frame, data_dir, image_fn=image_fn))

    pairs = images[images.image_source.isin(CLEAN_SOURCES)].copy()

    # T3, as in v3: the frame's own erase layout, moved off the lesion on the clean image
    shifted_rows, shifts = [], {}
    for _, r in pairs.iterrows():
        Rs, off = shift_layout(read_mask(r["R_path"]), r["boxes"], np.random.default_rng(image_seed("T3" + r["train_image_rel"])))
        if Rs is None:
            continue
        shifts[r["train_image_rel"]] = Rs
        shifted_rows.append({**r.to_dict(), "shifted_boxes": r["boxes"] + np.array([off[0], off[1], off[0], off[1]], np.float32)})
    sf = pd.DataFrame(shifted_rows)
    preds = predict(model, sf, data_dir, image_fn=lambda r: erase(read_rgb(data_dir / r["train_image_rel"]), shifts[r["train_image_rel"]],
                                                                 image_seed("T3e" + r["train_image_rel"])))
    moved = score_predictions(sf, preds)
    moved["follows"] = score_predictions(sf, preds, gt_col="shifted_boxes")["hit"]

    return pd.concat([
        score(images).assign(shown="as in v3"),  # clean images as they are, the others erased
        score(pairs, lambda r: read_rgb(raw_root / r["caliper_rel"])).assign(shown="raw caliper"),
        score(pairs, lambda r: read_rgb(r["erased_path"])).assign(shown="erased caliper"),
        moved.assign(shown="T3"),
    ], ignore_index=True)


def measured(p):
    """The images behind each number of the result, with 1 or 0 in `value`. Only the images that have a clean copy count."""
    p = p[p["image_source"].isin(CLEAN_SOURCES)]
    p = p.assign(value=np.where(p["shown"] == "T3", p["follows"], p["hit"]).astype(int))
    tests = {"clean": "as in v3", "with marks": "raw caliper", "erased": "erased caliper", "T3": "T3"}
    return {**{f"{c} {name}": p[(p["label"] == c) & (p["shown"] == shown)] for c in CLASSES for name, shown in tests.items()},
            "both classes T3": p[p["shown"] == "T3"]}


def decide(rates, app_seed=0):
    """v4's rule, fixed before its runs: it must hold for the mean of the runs and for the run of ``app_seed`` alone.

    ``rates``: one row per seed, one column per name of ``measured``.
    """
    assert app_seed in rates.index and rates.notna().all(axis=None), "a run or a measurement is missing"
    hidden, marks = [], []
    for who, r in {"mean of the runs": rates.mean(), f"seed {app_seed}": rates.loc[app_seed]}.items():
        for c in CLASSES:
            if r[f"{c} clean"] < SUCCESS_HIT_RATE:
                hidden.append(f"{who}, {c}: {r[f'{c} clean']:.1%} on clean images, less than {SUCCESS_HIT_RATE:.0%}")
            if r[f"{c} with marks"] < SUCCESS_HIT_RATE:
                marks.append(f"{who}, {c}: {r[f'{c} with marks']:.1%} on images with marks, less than {SUCCESS_HIT_RATE:.0%}")
        if r["both classes T3"] > FOLLOW_MAX:
            hidden.append(f"{who}, T3: the box follows the moved areas in {r['both classes T3']:.1%} of images, more than {FOLLOW_MAX:.0%}")
    return {"show_box": not hidden, "show_box_on_images_with_marks": not hidden and not marks,
            "box_hidden_because": hidden, "hidden_on_marks_because": marks}


def hit_table(predictions):
    """Counts, totals and rates per seed for every name of ``measured``; one row per seed."""
    parts = {seed: measured(p) for seed, p in predictions.groupby("seed")}
    count = pd.DataFrame({seed: {name: int(t["value"].sum()) for name, t in part.items()} for seed, part in parts.items()}).T
    of = pd.DataFrame({seed: {name: len(t) for name, t in part.items()} for seed, part in parts.items()}).T
    return count, of, count / of


def mean_intervals(predictions):
    """95% interval of the mean over the seeds, for every name of ``measured``, from resampling patients."""
    out = {}
    for name, t in measured(predictions).items():
        per_image = t.groupby(["patient_group_id", "train_image_rel"], as_index=False)["value"].mean()
        out[name] = patient_bootstrap_ci(per_image, col="value")
    return out
