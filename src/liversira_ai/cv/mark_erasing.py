"""Erase caliper marks from an image in one way for every image, and make erased places that mean nothing.

The lesion detector is trained on images whose marks were erased. If erasing leaves a trace, the detector can find the
trace instead of the lesion. Detector v3 (Task 2, part C) answered with three steps, moved here word for word from
its notebook:

- **One erase operation** (``erase``) for real marks, decoys and tests: the area is filled from the tissue around it
  (TELEA), then gets speckle like its surroundings (``regrain``).
- **Decoys** (``decoy_mask``): the shapes of real erased marks, erased again in other places of a training image: away
  from the lesion, inside it (too small) or around it (too large).
- **The T3 test** (``shift_layout``): the erased area of an image is moved away from the lesion. A detector that
  follows it is reading the trace.

Images are RGB arrays. Masks are boolean arrays, True where the image is erased.
"""

import hashlib
import math
import zlib
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

SEED = 42  # the set of decoys, the erase noise and the places used in T3; not the training
REGRAIN = True
DECOY_MODES = {"off_lesion": 0.5, "inside_lesion": 0.3, "wrong_scale": 0.2}
TRACE_DILATE, TRACE_BLOCK = 2, None  # the smallest area that passed v3's leak test on Train twins


def read_rgb(path):
    """Same decoder as Part A (PIL + EXIF), so raw and erased frames agree pixel for pixel outside the mask."""
    with Image.open(path) as im:
        return np.ascontiguousarray(np.asarray(ImageOps.exif_transpose(im).convert("RGB")))


def write_png(path, rgb):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)):
        raise IOError(f"could not write {path}")


def read_mask(path):
    m = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if m is None:
        raise IOError(path)
    return m > 0


def regrain(rgb, mask, rng, strength=1.0):
    """v2: hide the smooth TELEA fill (chroma of the surround + speckle-like noise with the ring's spread)."""
    if mask is None or not mask.any():
        return rgb
    m = (mask > 0).astype(np.uint8)
    f = rgb.astype(np.float32)
    gray = f.mean(2)
    chroma = f - gray[..., None]
    hp = gray - cv2.GaussianBlur(gray, (0, 0), 2.0)
    near = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    big = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (19, 19)))
    n, lab = cv2.connectedComponents(big)
    noise = rng.normal(0, 1, gray.shape).astype(np.float32)
    noise = cv2.GaussianBlur(noise, (0, 0), float(rng.uniform(0.8, 1.2)))
    noise /= noise.std() + 1e-6
    add = np.zeros_like(gray)
    for k in range(1, n):
        comp = lab == k
        hole = comp & (m > 0)
        fringe = comp & (near > 0)
        ring = comp & (near == 0)
        if ring.sum() < 20 or not hole.any():
            continue
        r = hp[ring]
        sd = 1.4826 * float(np.median(np.abs(r - np.median(r))))
        add[hole] = noise[hole] * sd * strength
        chroma[fringe] = np.median(chroma[ring], axis=0)
    edge = (near > 0) & (m == 0)
    gmed = cv2.medianBlur(np.clip(gray, 0, 255).astype(np.uint8), 5).astype(np.float32)
    gray = np.where(edge, gmed, gray)
    alpha = np.maximum(cv2.GaussianBlur(m.astype(np.float32), (0, 0), 1.0), m.astype(np.float32))
    out = (gray + add * alpha)[..., None] + chroma
    return np.clip(out, 0, 255).astype(np.uint8)


def erase(rgb, R, seed):
    """The ONE erase operation used for real traces, decoys and tests: TELEA over R, then regrain."""
    if R is None or not R.any():
        return rgb.copy()
    out = cv2.inpaint(np.ascontiguousarray(rgb), R.astype(np.uint8) * 255, 3, cv2.INPAINT_TELEA)
    return regrain(out, R, np.random.default_rng(seed)) if REGRAIN else out


def _block_cover(base, bs):
    h, w = base.shape
    H, W = (h + bs - 1) // bs, (w + bs - 1) // bs
    pad = np.zeros((H * bs, W * bs), np.uint8)
    pad[:h, :w] = base
    blk = pad.reshape(H, bs, W, bs).max(axis=(1, 3))
    return np.kron(blk, np.ones((bs, bs), np.uint8))[:h, :w].astype(bool)


def trace_region(raw, inp, dilate, block, is_jpeg):
    """R = pixels Part A changed (its erase mask), dilated; + the JPEG blocks they touch (ringing of the mark)."""
    base = (np.abs(raw.astype(np.int16) - inp.astype(np.int16)).max(2) > 2).astype(np.uint8)
    if dilate:
        base_d = cv2.dilate(base, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * dilate + 1, 2 * dilate + 1)))
    else:
        base_d = base
    R = base_d > 0
    if block and is_jpeg:
        R |= _block_cover(base, block)
    return R


def image_seed(key):
    """The same random numbers for the same image in every run."""
    return (SEED * 1000003 + zlib.crc32(str(key).encode())) % (2 ** 32)


def image_key(rel):
    """File name of an image in the cache."""
    return hashlib.sha1(str(rel).encode()).hexdigest()[:16]


def build_cache(data_dir, raw_root, images, cache_dir, dilate=TRACE_DILATE, block=TRACE_BLOCK):
    """Erase every caliper image once and keep it with its mask; returns ``images`` with ``erased_path`` and ``R_path``."""
    data_dir, raw_root = Path(data_dir), Path(raw_root)
    cache_dir = Path(cache_dir)
    tag = f"d{dilate}_b{block or 0}_rg{int(REGRAIN)}"
    eq_dir, r_dir = cache_dir / tag / "erased", cache_dir / tag / "R"
    eq_dir.mkdir(parents=True, exist_ok=True)
    r_dir.mkdir(parents=True, exist_ok=True)
    todo = images.dropna(subset=["caliper_rel", "inpaint_rel"]).drop_duplicates("caliper_rel")
    for _, r in todo.iterrows():
        k = image_key(r.caliper_rel)
        if (eq_dir / f"{k}.png").exists() and (r_dir / f"{k}.png").exists():
            continue
        raw, inp = read_rgb(raw_root / r.caliper_rel), read_rgb(data_dir / r.inpaint_rel)
        if raw.shape != inp.shape:
            raise ValueError(f"raw/inpaint shape mismatch: {r.caliper_rel}")
        R = trace_region(raw, inp, dilate, block, str(r.caliper_rel).lower().endswith((".jpg", ".jpeg")))
        write_png(eq_dir / f"{k}.png", erase(raw, R, image_seed(r.caliper_rel)))
        if not cv2.imwrite(str(r_dir / f"{k}.png"), R.astype(np.uint8) * 255):
            raise IOError(f"could not write {r_dir / f'{k}.png'}")
    images = images.copy()
    images["erased_path"] = images.caliper_rel.map(lambda c: str(eq_dir / f"{image_key(c)}.png") if isinstance(c, str) else None)
    images["R_path"] = images.caliper_rel.map(lambda c: str(r_dir / f"{image_key(c)}.png") if isinstance(c, str) else None)
    return images


def build_bank(images, max_layouts=1500):
    """The shapes of real erased marks, from Train images only."""
    bank = []
    rows = images[(images.split == "train")].dropna(subset=["R_path"]).drop_duplicates("caliper_rel")
    rows = rows.sample(n=min(max_layouts, len(rows)), random_state=SEED)
    for p in rows.R_path:
        try:
            R = read_mask(p)
        except IOError:
            continue
        ys, xs = np.where(R)
        if len(ys) < 10:
            continue
        crop = R[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
        bank.append(crop.copy())
    return bank


def scan_field(rgb):
    g = rgb.max(2)
    m = (g > 8).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((11, 11), np.uint8))
    return cv2.erode(m, np.ones((9, 9), np.uint8)) > 0


def _pick_layout(bank, target, rng, tol=0.25, tries=40):
    """A layout whose size is close to `target` px (resized by <= 1+tol), randomly flipped / turned by 90 deg."""
    best = None
    for _ in range(tries):
        L = bank[int(rng.integers(len(bank)))]
        s = target / max(L.shape)
        if 1 / (1 + tol) <= s <= 1 + tol:
            best = (L, s); break
        if best is None or abs(math.log(s)) < abs(math.log(best[1])):
            best = (L, s)
    L, s = best
    s = float(np.clip(s, 1 / (1 + tol), 1 + tol))
    L = np.rot90(L, int(rng.integers(4)))
    if rng.random() < 0.5:
        L = L[:, ::-1]
    nh, nw = max(1, int(round(L.shape[0] * s))), max(1, int(round(L.shape[1] * s)))
    return cv2.resize(L.astype(np.uint8) * 255, (nw, nh), interpolation=cv2.INTER_AREA) > 0


def decoy_mask(rgb, gt_boxes, rng, bank, modes=None, n_layouts=None):
    """Union mask of 1-2 real erase layouts placed off the lesion, inside it (too small) or around it (too big)."""
    if not bank:
        return None
    h, w = rgb.shape[:2]
    roi = scan_field(rgb)
    modes = modes or DECOY_MODES
    names, probs = list(modes), np.array(list(modes.values()), float)
    n_layouts = n_layouts or (1 if rng.random() < 0.7 else 2)
    out = np.zeros((h, w), bool)
    gts = [g for g in np.asarray(gt_boxes).reshape(-1, 4)]
    for _ in range(n_layouts):
        mode = names[int(rng.choice(len(names), p=probs / probs.sum()))]
        g = gts[int(rng.integers(len(gts)))] if gts else None
        side = float(max(g[2] - g[0], g[3] - g[1])) if g is not None else 0.25 * min(h, w)
        if mode == "inside_lesion" and g is not None:
            L = _pick_layout(bank, side * rng.uniform(0.30, 0.65), rng)
            cx, cy = (g[0] + g[2]) / 2 + rng.uniform(-0.1, 0.1) * side, (g[1] + g[3]) / 2 + rng.uniform(-0.1, 0.1) * side
        elif mode == "wrong_scale" and g is not None:
            L = _pick_layout(bank, side * rng.uniform(1.35, 1.9), rng)
            cx, cy = (g[0] + g[2]) / 2 + rng.uniform(-0.1, 0.1) * side, (g[1] + g[3]) / 2 + rng.uniform(-0.1, 0.1) * side
        else:  # off_lesion, any real size
            L = _pick_layout(bank, max(12.0, side * rng.uniform(0.5, 1.5)), rng)
            cx = cy = None
            if L.shape[0] >= h or L.shape[1] >= w:
                continue
            for _try in range(30):
                x0 = int(rng.integers(0, max(1, w - L.shape[1]))); y0 = int(rng.integers(0, max(1, h - L.shape[0])))
                bx = (x0, y0, x0 + L.shape[1], y0 + L.shape[0])
                clear = all(bx[2] < b[0] - 0.1 * (b[2] - b[0]) or bx[0] > b[2] + 0.1 * (b[2] - b[0]) or
                            bx[3] < b[1] - 0.1 * (b[3] - b[1]) or bx[1] > b[3] + 0.1 * (b[3] - b[1]) for b in gts)
                if clear and roi[y0:bx[3], x0:bx[2]][L[:bx[3] - y0, :bx[2] - x0]].mean() >= 0.85:
                    cx, cy = x0 + L.shape[1] / 2, y0 + L.shape[0] / 2
                    break
            if cx is None:
                continue
        x0, y0 = int(round(cx - L.shape[1] / 2)), int(round(cy - L.shape[0] / 2))
        xa, ya, xb, yb = max(0, x0), max(0, y0), min(w, x0 + L.shape[1]), min(h, y0 + L.shape[0])
        if xb <= xa or yb <= ya:
            continue
        out[ya:yb, xa:xb] |= L[ya - y0:yb - y0, xa - x0:xb - x0]
    out &= roi
    return out if out.any() else None


def shift_layout(R, gt_boxes, rng, tries=60):
    """Move the frame's own erase layout so that its bounding box is clear of every lesion box."""
    h, w = R.shape
    ys, xs = np.where(R)
    if not len(ys):
        return None, None
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    for _ in range(tries):
        dx = int(rng.integers(-x0, w - x1 + 1)); dy = int(rng.integers(-y0, h - y1 + 1))
        bx = (x0 + dx, y0 + dy, x1 + dx, y1 + dy)
        if all(bx[2] < b[0] or bx[0] > b[2] or bx[3] < b[1] or bx[1] > b[3] for b in gt_boxes):
            M = np.float32([[1, 0, dx], [0, 1, dy]])
            return cv2.warpAffine(R.astype(np.uint8), M, (w, h), flags=cv2.INTER_NEAREST) > 0, (dx, dy)
    return None, None
