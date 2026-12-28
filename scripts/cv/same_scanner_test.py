"""Is there lesion signal when the scanner and the scale are the same, and does the frozen classifier (C2) use it?

    python scripts/cv/same_scanner_test.py

The earlier lesion-against-tissue experiments left two things free that help a tissue crop tell the classes apart: the
scanner and the size of the crop (``liversira_ai.cv.lesion_signal``). When their saved probabilities are compared
inside one scanner family, the lead of the lesion grows. That look came after the results and has 39 HCC patients, so
it is a hypothesis. This tests it on other patients.

**Part 1: lesion against tissue.** Images with Philips-like marks only, exactly two marks, one window size in pixels
for every image, gray, one JPEG compression. ResNet18 (layer4 and the head) in 5 patient-grouped folds, 3 seeds.

**Part 2: C2.** The frozen classifier scores each Validation image three times: as it is, with the lesion covered by
nearby tissue, and with an equal area of ordinary tissue covered the same way. C2 is not changed.

**Rules, fixed on 28 December 2026 before any run**

- Part 1, primary: on the patients of neither earlier experiment, lesion AUC - tissue AUC has a 95% interval entirely
  above 0. If it does not pass, the lesion signal is written as not confirmed, and no other setting is tried on these
  patients. If it passes, the next step is a new classifier next to C2, trained on the lesion's window.
- Part 1, secondary: the same difference between patients with lesions of similar size (5 groups).
- Part 2: covering the lesion takes away at least 10% of the gap between the two classes in C2's log-odds, beyond what
  covering tissue takes away, with a 95% interval entirely above 0.

Test rows are dropped before any image is read. Needs ``lesion_bbox_dataset_v6``, C2's weights (``git lfs pull``), the
``cv`` extra and a GPU (about an hour). Finished runs are kept in ``models/cv/same_scanner_runs`` and not repeated.
Writes ``report.json`` and two tables of probabilities to ``results/cv/lesion_signal/same_scanner``.
"""

import argparse
import io
import json
import math
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image, ImageFilter, ImageOps
from sklearn.model_selection import StratifiedGroupKFold
from torchvision.models import ResNet18_Weights, resnet18

from liversira_ai.common.paths import CV_PROCESSED_DIR, CV_RAW_DIR, ROOT
from liversira_ai.cv.calipers import fan_mask, graphics_mask, matched_tissue_box
from liversira_ai.cv.data.preprocessing import image_to_normalized_tensor, preprocess_image_square
from liversira_ai.cv.inference import load_ensemble
from liversira_ai.cv.lesion_signal import auc, by_patient, colored_marks, compare, philips_like
from liversira_ai.cv.mark_erasing import build_cache

V6 = Path(CV_PROCESSED_DIR) / "lesion_bbox_dataset_v6"
RAW = Path(CV_RAW_DIR) / "original_data"
RESULTS = ROOT / "results" / "cv" / "lesion_signal"
RUNS = ROOT / "models" / "cv" / "same_scanner_runs"

SEEDS, FOLDS, EPOCHS, BATCH = (0, 1, 2), 5, 15, 32
LR = WEIGHT_DECAY = 1e-4
WINDOWS = (192, 160, 128)  # pixels; the largest one that enough images can hold is used, chosen from geometry alone
MIN_SHARE = 0.60           # of each class must have a tissue window
JPEG_QUALITY = 50
SIZE_GROUPS = 5
N_BOOT = 4000
VERSIONS = ("as it is", "lesion covered", "tissue covered")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MEAN, STD = (torch.tensor(v, device=DEVICE).view(1, 3, 1, 1) for v in ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)))


# ── patients and windows ──────────────────────────────────────

def load_boxes():
    """Two-mark images of Train and Validation, with their raw file and the copy whose marks are erased."""
    boxes = pd.read_csv(V6 / "lesion_boxes.csv")
    assert boxes.groupby("patient_group_id")["split"].nunique().max() == 1, "a patient is in two splits"
    boxes = boxes[boxes["split"].isin(["train", "val"])].reset_index(drop=True)  # Test is dropped here
    boxes["hcc"] = (boxes["label"] == "HCC").astype(int)
    boxes["points"] = boxes["points_json"].map(lambda s: np.array(json.loads(s), float))
    boxes["template6"] = boxes["point_kinds_json"].map(philips_like)
    boxes["raw"] = boxes["caliper_rel"].map(lambda r: RAW / r)
    boxes = boxes[boxes["n_marks"] == 2].reset_index(drop=True)
    boxes["erased"] = build_cache(V6, RAW, boxes, V6 / "cache_v3")["erased_path"]  # the detector's erase step, one for both classes
    seen = pd.concat([pd.read_csv(RESULTS / f"{name}_probabilities.csv", usecols=["patient_group_id"]) for name in ("clean_images", "discs")])
    boxes["new"] = ~boxes["patient_group_id"].isin(set(seen["patient_group_id"]))
    return boxes


def read(path, mode="RGB"):
    with Image.open(path) as im:
        return np.asarray(ImageOps.exif_transpose(im).convert(mode))


def lesion_geometry(row):
    centre = (row.points.min(0) + row.points.max(0)) / 2  # x, y
    return centre, float(row.diameter_px)


def clamp_window(centre, side, height, width):
    left = int(round(min(max(centre[0] - side / 2, 0), width - side)))
    top = int(round(min(max(centre[1] - side / 2, 0), height - side)))
    return top, left, top + side, left + side


def places(row):
    """Is the mark colored, and for each window size the lesion and tissue windows (None when there is no place)."""
    rgb = read(row.raw)
    height, width = rgb.shape[:2]
    centre, diameter = lesion_geometry(row)
    allowed = fan_mask(rgb) & ~graphics_mask(rgb)
    keep_off = diameter / 2 + 20  # the lesion, its marks and a thin rim
    t, b = (int(np.clip(centre[1] + s * keep_off, 0, height)) for s in (-1, 1))
    left, right = (int(np.clip(centre[0] + s * keep_off, 0, width)) for s in (-1, 1))
    allowed[t:b + 1, left:right + 1] = False
    out = {}
    for side in WINDOWS:
        if side <= min(height, width):
            box = clamp_window(centre, side, height, width)
            out[side] = (box, matched_tissue_box(allowed, box, seed=row.Index))
        else:
            out[side] = (None, None)
    return colored_marks(rgb, row.points), out


def cut(erased, windows):
    """The two gray crops of one image after one JPEG save, or None without a place for the tissue window."""
    lesion, tissue = windows
    if tissue is None:
        return None
    buffer = io.BytesIO()
    Image.fromarray(read(erased, "L")).save(buffer, "JPEG", quality=JPEG_QUALITY)
    gray = read(buffer, "L")
    return [gray[t:b, left:right].copy() for t, left, b, right in (lesion, tissue)]


# ── training ──────────────────────────────────────────────────

def to_input(x):
    return (x.expand(-1, 3, -1, -1) - MEAN) / STD


def augment(x, generator):
    """RandomResizedCrop(0.7 to 1.0, ratio 0.9 to 1.1) to 224, horizontal flip, brightness and contrast +-20%."""
    u = torch.rand(len(x), 7, device=x.device, generator=generator)
    area, ratio = 0.7 + 0.3 * u[:, 0], torch.exp((2 * u[:, 1] - 1) * math.log(1.1))
    w, h = (area * ratio).sqrt().clamp(max=1), (area / ratio).sqrt().clamp(max=1)
    theta = torch.zeros(len(x), 2, 3, device=x.device)
    theta[:, 0, 0], theta[:, 0, 2] = torch.where(u[:, 4] < 0.5, -w, w), (1 - w) * (2 * u[:, 2] - 1)
    theta[:, 1, 1], theta[:, 1, 2] = h, (1 - h) * (2 * u[:, 3] - 1)
    x = F.grid_sample(x, F.affine_grid(theta, (len(x), 1, 224, 224), align_corners=False), padding_mode="border", align_corners=False)
    x = x * (0.8 + 0.4 * u[:, 5]).view(-1, 1, 1, 1)
    mean = x.mean((1, 2, 3), keepdim=True)
    return ((x - mean) * (0.8 + 0.4 * u[:, 6]).view(-1, 1, 1, 1) + mean).clamp(0, 1)


def balanced_weights(y, patients):
    """Equal total weight for every patient inside a class, and for both classes."""
    frame = pd.DataFrame({"y": y, "p": patients})
    w = 1 / frame.groupby("p")["y"].transform("size")
    w = w / w.groupby(frame["y"]).transform("sum")
    return torch.tensor((w / w.mean()).to_numpy(np.float32), device=DEVICE)


def fit_and_score(x, y, patients, fit, held, seed):
    """P(HCC) of the held-out images after the last epoch."""
    torch.manual_seed(seed)
    model = resnet18(weights=ResNet18_Weights.DEFAULT)
    for p in model.parameters():
        p.requires_grad = False
    for p in model.layer4.parameters():
        p.requires_grad = True
    model.fc = torch.nn.Linear(512, 2)
    model.to(DEVICE)
    frozen = [m for m in model.modules() if isinstance(m, torch.nn.BatchNorm2d) and not m.weight.requires_grad]
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=LR, weight_decay=WEIGHT_DECAY)
    generator = torch.Generator(DEVICE).manual_seed(seed)
    images, target, weight = x[fit].to(DEVICE), torch.tensor(1 - y[fit], device=DEVICE), balanced_weights(y[fit], patients[fit])
    for _ in range(EPOCHS):
        model.train()
        for m in frozen:
            m.eval()
        for batch in torch.randperm(len(fit), device=DEVICE, generator=generator).split(BATCH):
            if len(batch) < 2:
                continue
            logits = model(to_input(augment(images[batch].float() / 255, generator)))
            loss = (F.cross_entropy(logits, target[batch], reduction="none") * weight[batch]).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
    model.eval()
    with torch.no_grad():
        parts = [model(to_input(F.interpolate(x[held[k:k + 128]].to(DEVICE).float() / 255, size=224, mode="bilinear", align_corners=False))).softmax(1)[:, 0].cpu()
                 for k in range(0, len(held), 128)]
    return torch.cat(parts).numpy()


def part1(boxes):
    """Lesion windows against tissue windows; returns the report and the table of probabilities."""
    with ThreadPoolExecutor(8) as pool:
        colored, found = zip(*pool.map(places, boxes.itertuples()))
    boxes["matched"] = boxes["template6"] & ~np.array(colored)
    share = pd.DataFrame({side: [f[side][1] is not None for f in found] for side in WINDOWS})[boxes["matched"]].groupby(boxes["label"]).mean()
    window = next((side for side in WINDOWS if share[side].min() >= MIN_SHARE), WINDOWS[-1])
    print(share.round(2).rename_axis("share with a tissue window", axis=1).to_string(), f"\nwindow: {window} px", flush=True)

    with ThreadPoolExecutor(8) as pool:
        crops = list(pool.map(lambda i: cut(boxes.at[i, "erased"], found[i][window]), boxes.index))
    data = boxes[[c is not None for c in crops]].reset_index(drop=True)
    x = {name: torch.from_numpy(np.stack([c[k] for c in crops if c is not None])[:, None]) for k, name in enumerate(("lesion", "tissue"))}
    y, patients = data["hcc"].to_numpy(), data["patient_group_id"].to_numpy(str)
    matched, new = data["matched"].to_numpy(), data["new"].to_numpy()
    counts = {name: data[keep].groupby("label").agg(images=("hcc", "size"), patients=("patient_group_id", "nunique")).to_dict("index")
              for name, keep in {"Philips-like": matched, "Philips-like, new patients (primary)": matched & new, "every scanner": matched | True}.items()}
    print(json.dumps(counts, indent=1), flush=True)

    # Two training sets, scored on the same held-out Philips-like patients: those images only (primary), or every scanner's
    runs, rows, others = {}, np.flatnonzero(matched), np.flatnonzero(~matched)
    for training in ("same scanner", "mixed scanners"):
        for name in x:
            for seed in SEEDS:
                path = RUNS / f"w{window}_{training.replace(' ', '_')}_{name}_seed{seed}.npy"
                if not path.is_file():
                    started, p = time.time(), np.full(len(data), np.nan)
                    for fit, held in StratifiedGroupKFold(FOLDS, shuffle=True, random_state=seed).split(rows, y[rows], patients[rows]):
                        fit, held = rows[fit], rows[held]
                        if training == "mixed scanners":
                            fit = np.r_[fit, others[~np.isin(patients[others], patients[held])]]
                        assert not set(patients[fit]) & set(patients[held])
                        p[held] = fit_and_score(x[name], y, patients, fit, held, seed)
                    np.save(path, p)
                    print(f"{training} | {name} | seed {seed} | {time.time() - started:.0f} s", flush=True)
                runs[training, name, seed] = np.load(path)
                assert len(runs[training, name, seed]) == len(data) and np.isfinite(runs[training, name, seed][rows]).all(), f"delete {path} and run again"

    def table_of(training, keep, seeds=SEEDS):
        mean = {name: np.mean([runs[training, name, s] for s in seeds], axis=0)[keep] for name in x}
        return by_patient(patients[keep], y[keep], data["diameter_px"][keep], mean["lesion"], mean["tissue"])

    table = {}
    for training in ("same scanner", "mixed scanners"):
        for who, keep in (("new patients", matched & new), ("all Philips-like", matched)):
            t = table_of(training, keep)
            table[f"{training} | {who}"] = compare(t, n_boot=N_BOOT)
            table[f"{training} | {who}, similar size"] = compare(t, SIZE_GROUPS, n_boot=N_BOOT)
    per_seed = {}
    for s in SEEDS:
        t = table_of("same scanner", matched & new, (s,))
        per_seed[s] = {name: round(auc(t["y"], t[name]), 4) for name in x}
    print(pd.DataFrame(table).T.round(3).to_string(), flush=True)
    report = {
        "window_px": window, "counts": counts,
        "primary": bool(table["same scanner | new patients"]["95% low"] > 0),
        "secondary": bool(table["same scanner | new patients, similar size"]["95% low"] > 0),
        "table": {k: {n: round(float(v), 4) for n, v in row.items()} for k, row in table.items()}, "auc_per_seed": per_seed,
    }
    columns = {c: data[c] for c in ("label", "patient_group_id", "split", "caliper_rel", "diameter_px", "matched", "new")}
    return report, pd.DataFrame({**columns, **{f"p_hcc {t} {n} seed{s}": p for (t, n, s), p in runs.items()}})


# ── does C2 use the lesion? ───────────────────────────────────

def cover(rgb, box, source):
    """``rgb`` with the square ``box`` replaced by the square ``source``: brightness of the ring around ``box``, soft edges."""
    out, (t, left, b, right) = rgb.astype(np.float32), box
    patch = out[source[0]:source[2], source[1]:source[3]].copy()
    ring = np.zeros(rgb.shape[:2], bool)
    ring[max(t - 10, 0):b + 10, max(left - 10, 0):right + 10] = True
    ring[t:b, left:right] = False
    patch += np.median(out[ring], axis=0) - np.median(patch.reshape(-1, 3), axis=0)
    soft = Image.new("L", (right - left, b - t), 0)
    soft.paste(255, (6, 6, right - left - 6, b - t - 6))
    alpha = np.asarray(soft.filter(ImageFilter.GaussianBlur(3)), np.float32)[..., None] / 255
    out[t:b, left:right] = alpha * patch + (1 - alpha) * out[t:b, left:right]
    return np.clip(out, 0, 255).astype(np.uint8)


def three_versions(row):
    """The image, the image with the lesion covered, the image with tissue covered; None when a place is missing."""
    raw, rgb = read(row.raw), read(row.erased)
    height, width = rgb.shape[:2]
    centre, diameter = lesion_geometry(row)
    side = int(round(diameter + 40))
    if side >= min(height, width):
        return None
    box = clamp_window(centre, side, height, width)
    allowed = fan_mask(raw) & ~graphics_mask(raw)
    allowed[box[0]:box[2], box[1]:box[3]] = False
    source = matched_tissue_box(allowed, box, seed=row.Index)
    if source is None:
        return None
    allowed[source[0]:source[2], source[1]:source[3]] = False
    control = matched_tissue_box(allowed, box, seed=row.Index + 1)
    if control is None:
        return None
    return [image_to_normalized_tensor(preprocess_image_square(Image.fromarray(im))[0])
            for im in (rgb, cover(rgb, box, source), cover(rgb, control, source))]


def log_odds(p):
    p = p.clip(1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def taken_away(t):
    """Share of the gap between the classes that is lost: lesion covered, tissue covered."""
    mean = t.groupby("hcc")[list(VERSIONS)].mean()
    gap = mean.loc[1] - mean.loc[0]
    return [1 - gap[n] / gap["as it is"] for n in VERSIONS[1:]]


def part2(boxes):
    """Any network reacts when a visible structure disappears, so what counts is the gap between the classes."""
    c2, threshold = load_ensemble()  # checks the frozen hashes
    c2.to(DEVICE)
    val = boxes[boxes["split"] == "val"].reset_index(drop=True)
    with ThreadPoolExecutor(8) as pool:
        tensors = list(pool.map(three_versions, val.itertuples()))
    rows = val[[t is not None for t in tensors]].reset_index(drop=True)[["label", "patient_group_id", "caliper_rel", "diameter_px", "hcc"]]
    with torch.no_grad():
        for k, name in enumerate(VERSIONS):
            stack = [t[k] for t in tensors if t is not None]
            rows[name] = torch.cat([c2(torch.stack(stack[i:i + 64]).to(DEVICE)).cpu() for i in range(0, len(stack), 64)]).numpy()
    for name in VERSIONS:
        rows["log-odds, " + name] = log_odds(rows[name])
        rows["change, " + name] = (rows[name] - rows["as it is"]).abs()
        rows["flips, " + name] = (rows[name] >= threshold) != (rows["as it is"] >= threshold)
    table = rows.groupby("patient_group_id").agg(hcc=("hcc", "first"), **{n: (f"log-odds, {n}", "mean") for n in VERSIONS})
    rng = np.random.default_rng(0)
    one, zero = (np.flatnonzero(table["hcc"] == v) for v in (1, 0))
    draws = [taken_away(table.iloc[np.r_[rng.choice(one, len(one)), rng.choice(zero, len(zero))]]) for _ in range(N_BOOT)]
    lost_lesion, lost_tissue = taken_away(table)
    low, high = np.percentile([a - b for a, b in draws], [2.5, 97.5])
    means = rows.groupby("patient_group_id")[["hcc", *VERSIONS]].mean()
    report = {
        "c2_uses_the_lesion": bool(low > 0 and lost_lesion - lost_tissue >= 0.10),
        "patient_auc": {n: round(auc(means["hcc"], means[n]), 4) for n in VERSIONS},
        "images": len(rows), "patients": len(table),
        "share_of_gap_lost": {"lesion covered": round(lost_lesion, 4), "tissue covered": round(lost_tissue, 4),
                              "difference_95ci": [round(float(low), 4), round(float(high), 4)]},
        "changed_decisions": {n: int(rows[f"flips, {n}"].sum()) for n in VERSIONS[1:]},
    }
    return report, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cpu", action="store_true", help="run without a GPU (many hours)")
    args = parser.parse_args()
    if DEVICE.type != "cuda" and not args.cpu:
        raise SystemExit("no GPU found; give --cpu to run without one")
    out = RESULTS / "same_scanner"
    out.mkdir(parents=True, exist_ok=True)
    RUNS.mkdir(parents=True, exist_ok=True)
    boxes = load_boxes()
    report = {}
    report["part1"], table = part1(boxes)
    table.to_csv(out / "part1_probabilities.csv", index=False)  # part 1 is saved before part 2 starts
    (out / "report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print("Part 1, primary:", "PASSES: the lesion carries signal that tissue does not" if report["part1"]["primary"]
          else "does not pass: the lesion signal is not confirmed")
    print("Part 1, similar size:", "passes" if report["part1"]["secondary"] else "does not pass", flush=True)
    report["part2"], table = part2(boxes)
    table.to_csv(out / "part2_c2_probabilities.csv", index=False)
    (out / "report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print("Part 2:", "C2 uses the lesion" if report["part2"]["c2_uses_the_lesion"] else "C2's separation of the classes does not come from the lesion")
    print(json.dumps(report["part2"], indent=1))


if __name__ == "__main__":
    main()
