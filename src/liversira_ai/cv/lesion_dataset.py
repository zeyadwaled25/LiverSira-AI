"""The steps that made ``lesion_bbox_dataset_v6``: one lesion box per caliper image, and the same image without marks.

Moved word for word from the notebook of Task 2, part A (v6, 15 December 2026).
``scripts/cv/build_lesion_boxes.py`` runs them over the whole data set. For each caliper image:

1. **Clean copy.** An image of the same patient that is pixel for pixel the same except for the marks
   (``clean_twin``), or the same frame exported separately, moved or compressed again
   (``near_twin``: registered, then compared outside the marks).
2. **Points and box.** ``caliper_points.py``, helped by the clean copy when there is one.
3. **Erased image.** The marks, their digits and dotted line are filled from the tissue around them.

An unclear case is written to ``rejected.csv`` with its reason. Nothing is guessed.
"""

import hashlib
import json
import math
import warnings
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageOps

from liversira_ai.cv import caliper_points
from liversira_ai.cv.caliper_points import (
    detect_caliper_points, doppler_or_ceus, marker_color, marker_radius, points_to_box, scan_roi, to_gray,
)

CFG = {
    **caliper_points.CFG,
    # twin-guided detection (exact clean twin available)
    "twin_min_score": 15.0, "twin_min_arm": 20.0, "twin_diff_tol": 30, "twin_mask_dilate": 9,
    # caliper erase mask + inpainting
    "mask_outline_px": 2, "line_halfwidth_px": 2,
    "digit_attach_min_dist": 5, "digit_attach_max_dist": 26, "inpaint_radius": 3,
    # twin matching
    "thumb_size": 64, "shortlist": 3, "diff_tol": 12, "max_diff_frac": 0.01, "min_gap": 0.005,
    "allow_resized_twin": True, "max_aspect_diff": 0.01,
    # near twin (same frame, but other export: overlay text, compression, small shift/scale)
    "near_twin": True, "near_shortlist": 4, "near_overlay_dilate": 9, "near_reg_scale": 0.5,
    "near_ecc_iters": 60, "near_ecc_eps": 1e-5, "near_max_shift_frac": 0.10, "near_max_scale_dev": 0.06,
    "near_ncc_blur": 1.0,
    "near_min_ncc": 0.92,            # whole scan, outside the overlay
    "near_min_box_ncc": 0.88,        # inside the lesion box (+15%), outside the overlay
    "near_max_diff_frac": 0.03, "near_diff_tol": 25,
    "near_twin_points_tol": 40,      # twin-difference point search on the registered near twin
}
NEAR_TWIN_LOG_MIN_NCC = 0.70         # candidates above this are written to near_twin_candidates.csv
TRAIN_IMAGE_MODE = "clean_when_available"   # Hemangioma -> clean twin when it exists; otherwise inpainted
HEM_WITHOUT_TWIN = "inpaint"                # or "reject" to keep only Hemangioma images with a clean twin
IMG_EXT = {".jpg", ".jpeg", ".png"}


def list_images(folder: Path):
    return sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMG_EXT) if folder.is_dir() else []


def read_bgr(path: Path):
    with Image.open(path) as im:
        rgb = np.asarray(ImageOps.exif_transpose(im).convert("RGB"))
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def write_image(path: Path, image):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), image):
        raise IOError(f"Could not write image: {path}")


def safe_stem(patient_id: str, source_path: Path):
    token = hashlib.sha1(source_path.name.encode("utf-8")).hexdigest()[:10]
    return f"{patient_id}__{source_path.stem}__{token}"


def build_caliper_mask(bgr, points, M, cfg=CFG, pairs=None):
    """Erase mask: marker pixels, digits next to them, and the dotted line of each measured diameter.
    v6: `pairs` (from points_to_box) limits the dotted line to the two points of each diameter; v5 drew a line
    between every pair of points (6 lines for 4 points) and could erase bright tissue on the 4 wrong lines."""
    h, w = M.shape
    if pairs is None:  # v5 behaviour (used only when the pairing is unknown)
        pairs = [(i, j) for i in range(len(points)) for j in range(i + 1, len(points))]
    bright = (M >= cfg["mask_level"]).astype(np.uint8)
    mask = np.zeros((h, w), np.uint8)
    n, labels, st, cen = cv2.connectedComponentsWithStats(bright, 8)
    for p in points:
        x, y, R = int(p["x"]), int(p["y"]), marker_radius(p["kind"], cfg) + 3
        y0, y1, x0, x1 = max(0, y - R), min(h, y + R + 1), max(0, x - R), min(w, x + R + 1)
        mask[y0:y1, x0:x1] |= bright[y0:y1, x0:x1]
        cv2.circle(mask, (x, y), 2, 1, -1)  # hollow centre of the marker
        # a small bright blob touching the marker (e.g. a digit glued to an arm) is removed whole
        for i in set(np.unique(labels[y0:y1, x0:x1])) - {0}:
            if st[i][2] <= 3 * R + 12 and st[i][3] <= 3 * R + 12:
                mask[labels == i] = 1
    # digit labels ('1', '2', 'A') next to a marker
    for i in range(1, n):
        ww, hh, area = int(st[i][2]), int(st[i][3]), int(st[i][4])
        if not (1 <= ww <= 9 and 4 <= hh <= 15 and 3 <= area <= 80):
            continue
        cx, cy = cen[i]
        if any(cfg["digit_attach_min_dist"] <= math.hypot(cx - p["x"], cy - p["y"]) <= cfg["digit_attach_max_dist"]
               for p in points):
            mask[labels == i] = 1
    # dotted measurement line of each measured diameter
    band = np.zeros((h, w), np.uint8)
    for i, j in pairs:
        cv2.line(band, (int(points[i]["x"]), int(points[i]["y"])), (int(points[j]["x"]), int(points[j]["y"])),
                 1, 2 * int(cfg["line_halfwidth_px"]) + 1)
    mask |= band & bright
    d = int(cfg["mask_outline_px"])
    if d > 0:  # dark outline around white/coloured markers
        mask = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * d + 1, 2 * d + 1)))
    return mask * 255


def inpaint_marks(bgr, mark_mask, cfg=CFG):
    if mark_mask is None or not np.any(mark_mask):
        return bgr.copy()
    return cv2.inpaint(bgr, mark_mask, int(cfg["inpaint_radius"]), cv2.INPAINT_TELEA)


def small_thumb(gray, size):
    return cv2.resize(gray, (size, size), interpolation=cv2.INTER_AREA).astype(np.float32)


def load_clean_items(clean_dir: Path, cfg=CFG):
    items = []
    for p in list_images(clean_dir):
        try:
            bgr = read_bgr(p)
        except Exception:
            continue
        g = to_gray(bgr)
        items.append({"path": p, "bgr": bgr, "gray": g, "thumb": small_thumb(g, cfg["thumb_size"])})
    return items


def find_twin(cal_bgr, clean_items, cfg=CFG):
    cal_gray = to_gray(cal_bgr)
    h, w = cal_gray.shape
    cands = []
    for it in clean_items:
        if it["gray"].shape == cal_gray.shape:
            cands.append((it, it["gray"], it["bgr"], False))
        elif cfg["allow_resized_twin"]:
            hh, ww = it["gray"].shape
            if abs(ww / hh - w / h) <= cfg["max_aspect_diff"] * (w / h):
                cands.append((it, cv2.resize(it["gray"], (w, h), interpolation=cv2.INTER_AREA),
                              cv2.resize(it["bgr"], (w, h), interpolation=cv2.INTER_AREA), True))
    if not cands:
        return None, {"reason": "no_clean" if not clean_items else "no_same_size", "best_frac": np.nan, "second_frac": np.nan}
    thumb = small_thumb(cal_gray, cfg["thumb_size"])
    short = sorted(cands, key=lambda c: float(np.mean(np.abs(thumb - c[0]["thumb"]))))[: cfg["shortlist"]]
    scores = sorted(((float((cv2.absdiff(cal_gray, g) > cfg["diff_tol"]).mean()), str(it["path"]), it, b, rs)
                     for it, g, b, rs in short), key=lambda z: (z[0], z[1]))
    best, second = scores[0][0], (scores[1][0] if len(scores) > 1 else 1.0)
    info = {"best_frac": round(best, 6), "second_frac": round(second, 6)}
    if best > cfg["max_diff_frac"]:
        return None, {**info, "reason": "too_different"}
    if len(scores) > 1 and (second - best) < cfg["min_gap"]:
        return None, {**info, "reason": "ambiguous"}
    _, _, it, b, resized = scores[0]
    return {"path": it["path"], "bgr": b, "resized": resized}, {
        **info, "reason": ("ok" if len(scores) > 1 else "single_candidate") + ("_resized" if resized else "")}


def twin_guided_points(cal_bgr, twin_bgr, cfg=CFG, diff_tol=None):
    """Marker positions restricted to where the caliper image differs from its clean twin."""
    d = np.abs(cal_bgr.astype(np.int16) - twin_bgr.astype(np.int16)).max(axis=2)
    diff = (d > (cfg["twin_diff_tol"] if diff_tol is None else diff_tol)).astype(np.uint8)
    k = int(cfg["twin_mask_dilate"])
    region = cv2.dilate(diff, np.ones((k, k), np.uint8))
    pts, M = detect_caliper_points(cal_bgr, cfg, restrict_mask=region,
                                   min_score=cfg["twin_min_score"], min_arm=cfg["twin_min_arm"])
    return pts, M, diff


def detector_pair_validation(cal_bgr, clean_bgr, detected_mask, points, cfg=CFG):
    """Proxy check of the erase mask and inpainting against the exact clean twin."""
    cal_g, clean_g = to_gray(cal_bgr), to_gray(clean_bgr)
    gt = (np.abs(cal_bgr.astype(np.int16) - clean_bgr.astype(np.int16)).max(axis=2) > cfg["twin_diff_tol"])
    gt = cv2.morphologyEx(gt.astype(np.uint8), cv2.MORPH_OPEN, np.ones((2, 2), np.uint8)) > 0
    det = detected_mask > 0
    out = {"gt_mark_pixels": int(gt.sum()), "det_mark_pixels": int(det.sum())}
    if not gt.any():
        return {**out, "mask_recall": np.nan, "raw_mae_marks": np.nan, "inpaint_mae_marks": np.nan}
    region = cv2.dilate(gt.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    inp = inpaint_marks(cal_bgr, detected_mask, cfg)
    diff_raw = np.abs(cal_g.astype(np.int16) - clean_g.astype(np.int16))
    diff_inp = np.abs(to_gray(inp).astype(np.int16) - clean_g.astype(np.int16))
    return {**out, "mask_recall": float((gt & det).sum() / gt.sum()),
            "raw_mae_marks": float(diff_raw[region].mean()), "inpaint_mae_marks": float(diff_inp[region].mean())}


def diff_blob_points(cal_bgr, clean_bgr, threshold=40):
    """Detector-independent mark centres: cross-sized blobs where the caliper frame differs from its twin
    (same rule as liversira_ai.cv.calipers.true_marks in the repository)."""
    changed = (np.abs(cal_bgr.astype(np.int16) - clean_bgr.astype(np.int16)).max(axis=2) > threshold).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(changed, 8)
    keep = np.zeros(n, bool)
    keep[1:] = st[1:, cv2.CC_STAT_AREA] >= 12          # drop dots of the measurement line and JPEG specks
    changed = cv2.dilate(keep[lab].astype(np.uint8), np.ones((3, 3), np.uint8))  # join arms and outline only
    n, lab, st, _ = cv2.connectedComponentsWithStats(changed, 8)
    roi = cv2.dilate(scan_roi(to_gray(clean_bgr)), np.ones((21, 21), np.uint8)) > 0   # text lives outside the scan
    cands = []
    for i in range(1, n):
        x, y, w, h, area = st[i]
        cx, cy = x + w / 2.0, y + h / 2.0
        # a cross: square-ish, 7-30 px, sparse (its arms fill well under the whole bounding box)
        if 7 <= h <= 30 and 7 <= w <= 30 and 0.6 <= h / w <= 1.6 and area <= 0.75 * w * h and roi[int(cy), int(cx)]:
            cands.append({"x": cx, "y": cy, "size": max(w, h)})
    # a digit label sits next to a clearly bigger mark: drop it
    out = [c for c in cands
           if not any(o is not c and o["size"] >= 1.3 * c["size"] and math.hypot(o["x"] - c["x"], o["y"] - c["y"]) <= 26
                      for o in cands)]
    return [{"x": c["x"], "y": c["y"]} for c in out]


def match_points(pred, gt, radius=6.0):
    """Greedy one-to-one matching by distance; returns tp, fp, fn."""
    pairs = sorted(((math.hypot(p["x"] - g["x"], p["y"] - g["y"]), i, j)
                    for i, p in enumerate(pred) for j, g in enumerate(gt)))
    used_p, used_g, tp = set(), set(), 0
    for d, i, j in pairs:
        if d > radius:
            break
        if i in used_p or j in used_g:
            continue
        used_p.add(i); used_g.add(j); tp += 1
    return tp, len(pred) - tp, len(gt) - tp


def standalone_detector_eval(cal_bgr, clean_bgr, twin_points, cfg=CFG):
    """Run the detector WITHOUT twin guidance and score it against (a) the twin-guided points and
    (b) detector-independent difference blobs."""
    sa, _ = detect_caliper_points(cal_bgr, cfg)
    blobs = diff_blob_points(cal_bgr, clean_bgr)
    row = {"n_standalone": len(sa), "n_twin_guided": len(twin_points), "n_diff_blobs": len(blobs)}
    for name, gt in (("twin", twin_points), ("blob", blobs)):
        tp, fp, fn = match_points(sa, gt)
        row.update({f"tp_vs_{name}": tp, f"fp_vs_{name}": fp, f"fn_vs_{name}": fn,
                    f"exact_vs_{name}": bool(fp == 0 and fn == 0 and len(gt) > 0)})
    return row


def _ncc(a, b, m):
    if m.sum() < 500:
        return -1.0
    x = a[m].astype(np.float64); y = b[m].astype(np.float64)
    x -= x.mean(); y -= y.mean()
    d = math.sqrt(float((x * x).sum()) * float((y * y).sum()))
    return float((x * y).sum() / d) if d > 0 else -1.0


def overlay_exclusion(cal_bgr, points, M, cfg=CFG):
    """Pixels that are (or may be) caliper overlay: erase mask of the detected marks, strongly coloured pixels,
    dilated. They are left out of every near-twin comparison."""
    h, w = M.shape
    ex = np.zeros((h, w), np.uint8)
    if points:
        ex |= (build_caliper_mask(cal_bgr, points, M, cfg) > 0).astype(np.uint8)
    b, g, r = [cal_bgr[..., i].astype(np.int16) for i in range(3)]
    ex |= ((np.maximum(np.maximum(r, g), b) - np.minimum(np.minimum(r, g), b)) >= 60).astype(np.uint8)
    k = int(cfg["near_overlay_dilate"]) | 1
    return cv2.dilate(ex, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))) > 0


def _fit_canvas(img, h, w):
    """Resize keeping the aspect ratio so it fits (h, w), centred on a black canvas."""
    ih, iw = img.shape[:2]
    s = min(h / ih, w / iw)
    r = cv2.resize(img, (max(1, int(round(iw * s))), max(1, int(round(ih * s)))), interpolation=cv2.INTER_AREA)
    out = np.zeros((h, w) + img.shape[2:], img.dtype)
    y0, x0 = (h - r.shape[0]) // 2, (w - r.shape[1]) // 2
    out[y0:y0 + r.shape[0], x0:x0 + r.shape[1]] = r
    return out


def register_to_caliper(cal_gray, cand_gray, valid, cfg=CFG, refine=True):
    """Affine warp W (caliper coords -> candidate coords) from phase correlation + ECC at reduced size.
    Use with cv2.warpAffine(cand, W, (w, h), flags=INTER_LINEAR | WARP_INVERSE_MAP)."""
    s = float(cfg["near_reg_scale"])
    a = cv2.resize(cal_gray, None, fx=s, fy=s, interpolation=cv2.INTER_AREA).astype(np.float32)
    b = cv2.resize(cand_gray, (a.shape[1], a.shape[0]), interpolation=cv2.INTER_AREA).astype(np.float32)
    vm = cv2.resize(valid.astype(np.uint8), (a.shape[1], a.shape[0]), interpolation=cv2.INTER_NEAREST)
    win = cv2.createHanningWindow((a.shape[1], a.shape[0]), cv2.CV_32F)
    (dx, dy), _ = cv2.phaseCorrelate(a, b, win)
    W = np.array([[1, 0, dx], [0, 1, dy]], np.float32)
    crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, int(cfg["near_ecc_iters"]), float(cfg["near_ecc_eps"]))
    ok = "phase"
    try:
        _, W2 = cv2.findTransformECC(a, b, W.copy(), cv2.MOTION_AFFINE, crit, vm, 5)
        W, ok = W2, "ecc_affine"
    except cv2.error:
        try:
            _, W2 = cv2.findTransformECC(a, b, W.copy(), cv2.MOTION_TRANSLATION, crit, vm, 5)
            W, ok = W2, "ecc_translation"
        except cv2.error:
            pass
    W = W.astype(np.float32)
    W[:, 2] /= s
    # refine at full resolution: sub-pixel errors decorrelate fine speckle and lower the NCC of a true twin
    if not refine:
        return W.astype(np.float64), ok
    try:
        crit_f = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, float(cfg["near_ecc_eps"]))
        _, W2 = cv2.findTransformECC(cal_gray.astype(np.float32), cand_gray.astype(np.float32), W.copy(),
                                     cv2.MOTION_AFFINE, crit_f, valid.astype(np.uint8), 5)
        W, ok = W2, ok + "+full"
    except cv2.error:
        pass
    return W.astype(np.float64), ok


def score_near_candidate(cal_bgr, cand_bgr, valid, cfg=CFG, refine=True):
    h, w = cal_bgr.shape[:2]
    if cand_bgr.shape[:2] != (h, w):
        cand_bgr = _fit_canvas(cand_bgr, h, w)
    cal_g, cand_g = to_gray(cal_bgr), to_gray(cand_bgr)
    W, method = register_to_caliper(cal_g, cand_g, valid, cfg, refine=refine)
    A = W[:, :2]
    scale = math.sqrt(abs(float(np.linalg.det(A))))
    rot = abs(float(A[0, 1] - A[1, 0])) / 2.0
    shift = float(np.hypot(W[0, 2], W[1, 2]))
    flags = cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP
    warped = cv2.warpAffine(cand_bgr, W, (w, h), flags=flags, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    inside = cv2.warpAffine(np.full((h, w), 255, np.uint8), W, (w, h), flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP,
                            borderMode=cv2.BORDER_CONSTANT, borderValue=0) > 0
    V = valid & cv2.erode(inside.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    wg = to_gray(warped)
    # NCC on lightly smoothed images: robust to re-compression and residual sub-pixel error, still near 0 for
    # a different frame of the same anatomy (its speckle is different)
    ncc = _ncc(cv2.GaussianBlur(cal_g, (0, 0), cfg["near_ncc_blur"]), cv2.GaussianBlur(wg, (0, 0), cfg["near_ncc_blur"]), V)
    frac = float((np.abs(cal_g.astype(np.int16) - wg.astype(np.int16))[V] > cfg["near_diff_tol"]).mean()) if V.any() else 1.0
    geom_ok = (abs(scale - 1.0) <= cfg["near_max_scale_dev"] and rot <= 0.05
               and shift <= cfg["near_max_shift_frac"] * min(h, w))
    return {"warped": warped, "V": V, "ncc": ncc, "diff_frac": frac, "scale": scale, "rot": rot, "shift_px": shift,
            "method": method, "geom_ok": bool(geom_ok)}


def find_near_twin(cal_bgr, clean_items, points, M, cfg=CFG):
    """Best registered clean frame of the same patient, compared outside the caliper overlay.
    Returns (near or None, info, candidate_log)."""
    if not clean_items:
        return None, {"near_reason": "no_clean"}, []
    gray = to_gray(cal_bgr)
    roi = cv2.erode(scan_roi(gray, cfg), np.ones((15, 15), np.uint8)) > 0
    valid = roi & ~overlay_exclusion(cal_bgr, points, M, cfg)
    thumb = small_thumb(gray, cfg["thumb_size"])
    short = sorted(clean_items, key=lambda it: float(np.mean(np.abs(thumb - it["thumb"]))))[: cfg["near_shortlist"]]
    scored, log = [], []
    for it in short:
        try:
            sc = score_near_candidate(cal_bgr, it["bgr"], valid, cfg, refine=False)  # fast ranking at half size
        except Exception as exc:  # registration can fail on blank frames
            log.append({"candidate": it["path"].name, "error": str(exc)[:120]}); continue
        sc["item"] = it
        scored.append(sc)
        log.append({"candidate": it["path"].name, "ncc": round(sc["ncc"], 4), "diff_frac": round(sc["diff_frac"], 4),
                    "scale": round(sc["scale"], 4), "rot": round(sc["rot"], 4), "shift_px": round(sc["shift_px"], 1),
                    "method": sc["method"], "geom_ok": sc["geom_ok"]})
    if not scored:
        return None, {"near_reason": "registration_failed"}, log
    scored.sort(key=lambda z: -z["ncc"])
    try:  # full-resolution refinement of the best candidate only
        ref = score_near_candidate(cal_bgr, scored[0]["item"]["bgr"], valid, cfg, refine=True)
        ref["item"] = scored[0]["item"]
        if ref["ncc"] >= scored[0]["ncc"]:
            scored[0] = ref
            log.append({"candidate": ref["item"]["path"].name + " (refined)", "ncc": round(ref["ncc"], 4),
                        "diff_frac": round(ref["diff_frac"], 4), "scale": round(ref["scale"], 4), "rot": round(ref["rot"], 4),
                        "shift_px": round(ref["shift_px"], 1), "method": ref["method"], "geom_ok": ref["geom_ok"]})
    except Exception:
        pass
    best = scored[0]
    info = {"near_best_ncc": round(best["ncc"], 4), "near_best_diff_frac": round(best["diff_frac"], 4),
            "near_second_ncc": round(scored[1]["ncc"], 4) if len(scored) > 1 else np.nan,
            "near_scale": round(best["scale"], 4), "near_shift_px": round(best["shift_px"], 1),
            "near_method": best["method"], "near_candidate": best["item"]["path"].name}
    if not best["geom_ok"]:
        return None, {**info, "near_reason": "geometry_out_of_range"}, log
    if best["ncc"] < cfg["near_min_ncc"] or best["diff_frac"] > cfg["near_max_diff_frac"]:
        return None, {**info, "near_reason": "not_same_frame"}, log
    return {"path": best["item"]["path"], "bgr": best["warped"], "V": best["V"]}, {**info, "near_reason": "ok"}, log


def near_twin_box_ncc(cal_bgr, near, box, cfg=CFG):
    """NCC inside the lesion box (+15%), outside the overlay: the lesion itself must match, not only the frame."""
    h, w = cal_bgr.shape[:2]
    x0, y0, x1, y1 = box
    cx, cy, half = (x0 + x1) / 2, (y0 + y1) / 2, 1.15 * max(x1 - x0, y1 - y0) / 2
    m = np.zeros((h, w), bool)
    m[max(0, int(cy - half)):min(h, int(cy + half) + 1), max(0, int(cx - half)):min(w, int(cx + half) + 1)] = True
    s = cfg["near_ncc_blur"]
    return _ncc(cv2.GaussianBlur(to_gray(cal_bgr), (0, 0), s), cv2.GaussianBlur(to_gray(near["bgr"]), (0, 0), s),
                m & near["V"])


def load_split_map(path: Path):
    if not path.is_file():
        warnings.warn(f"Split metadata not found: {path}. Split will be 'unassigned'; do not train until it is supplied.")
        return {}, False
    meta = pd.read_csv(path)
    required = {"patient_group_id", "split"}
    if not required.issubset(meta.columns):
        raise ValueError(f"Split metadata must contain {sorted(required)}")
    meta = meta.dropna(subset=["patient_group_id", "split"]).copy()
    meta["patient_group_id"] = meta["patient_group_id"].astype(str)
    meta["split"] = meta["split"].astype(str).str.lower().replace({"validation": "val", "valid": "val"})
    if not set(meta["split"]).issubset({"train", "val", "test"}):
        raise ValueError("split must contain only train/val/test")
    conflicts = meta.groupby("patient_group_id")["split"].nunique()
    if (conflicts > 1).any():
        raise ValueError(f"Patient appears in multiple splits: {conflicts[conflicts > 1].index.tolist()[:10]}")
    return meta.drop_duplicates("patient_group_id").set_index("patient_group_id")["split"].to_dict(), True


def process_patient(task):
    label, patient_dir, clean_dir, split, in_split, raw_root, out_dir, cfg = task
    patient_dir, clean_dir, raw_root, out_dir = Path(patient_dir), Path(clean_dir), Path(raw_root), Path(out_dir)
    pid = patient_dir.name
    acc, rej, ev, st, ev_sa, near_log = [], [], [], [], [], []
    clean_items = None
    for image_path in list_images(patient_dir):
        rel = str(image_path.relative_to(raw_root)).replace("\\", "/")
        base = {"label": label, "patient_group_id": pid, "split": split, "in_original_split": in_split, "caliper_rel": rel}

        def reject(reason, **extra):
            rej.append({**base, "reason": reason, **extra})
            st.append({**base, "status": reason})

        try:
            cal = read_bgr(image_path)
        except Exception as exc:
            reject("unreadable_image", details=str(exc)[:200]); continue
        h, w = cal.shape[:2]
        if clean_items is None:
            clean_items = load_clean_items(clean_dir, cfg)
        twin, twin_info = find_twin(cal, clean_items, cfg)

        near, near_info = None, {"near_reason": "exact_twin" if twin is not None else "not_searched"}
        point_source = "detector"
        points, M = [], None
        sa_points, sa_M = None, None
        if twin is not None:
            points, M, _ = twin_guided_points(cal, twin["bgr"], cfg)
            point_source = "twin_difference"
            if len(points) not in (2, 4):
                points, M = detect_caliper_points(cal, cfg)
                point_source = "detector_after_twin_check"
        else:
            sa_points, sa_M = detect_caliper_points(cal, cfg)
            points, M = sa_points, sa_M
            if cfg.get("near_twin", False) and clean_items:
                near, near_info, log = find_near_twin(cal, clean_items, sa_points, sa_M, cfg)
                for row in log:
                    if row.get("ncc", -1) >= NEAR_TWIN_LOG_MIN_NCC or "error" in row:
                        near_log.append({"label": label, "patient_group_id": pid, "split": split, "caliper_rel": rel, **row})
                if near is not None:
                    pts_n, M_n, _ = twin_guided_points(cal, near["bgr"], cfg, diff_tol=cfg["near_twin_points_tol"])
                    if len(pts_n) in (2, 4):
                        points, M, point_source = pts_n, M_n, "near_twin_difference"
        pts_json = json.dumps([[p["x"], p["y"]] for p in points])
        common = {"img_w": w, "img_h": h, "detected_n": len(points), "detected_points_json": pts_json,
                  "point_scores_json": json.dumps([p["score"] for p in points]), "point_source": point_source,
                  "twin_reason": twin_info.get("reason"), **near_info}

        mode, red, blue, warm = doppler_or_ceus(cal, points, cfg)
        if mode is not None:
            reject("doppler_or_ceus", mode=mode, red_frac=round(red, 6), blue_frac=round(blue, 6),
                   warm_tint=round(warm, 1), **common); continue

        colors = [marker_color(cal, M, p, cfg) for p in points]
        box, info = points_to_box(points, colors, cal.shape, cfg)
        if box is None and point_source == "near_twin_difference":
            # near-twin points gave no valid box: fall back to the stand-alone detector
            points, M, point_source = sa_points, sa_M, "detector"
            colors = [marker_color(cal, M, p, cfg) for p in points]
            box, info = points_to_box(points, colors, cal.shape, cfg)
            pts_json = json.dumps([[p["x"], p["y"]] for p in points])
            common.update({"detected_n": len(points), "detected_points_json": pts_json, "point_source": point_source,
                           "point_scores_json": json.dumps([p["score"] for p in points])})
        if box is None:
            reject(info.get("reason", "invalid_box_geometry"), **{k: v for k, v in info.items() if k not in ("reason", "pairs")},
                   **common)
            continue
        x0, y0, x1, y1 = box
        if near is not None:
            bncc = near_twin_box_ncc(cal, near, box, cfg)
            near_info["near_box_ncc"] = round(bncc, 4)
            if bncc < cfg["near_min_box_ncc"]:
                near_info["near_reason"] = "lesion_box_mismatch"
                near = None
                if point_source == "near_twin_difference":  # do not keep points that came from a rejected twin
                    points, M, point_source = sa_points, sa_M, "detector"
                    colors = [marker_color(cal, M, p, cfg) for p in points]
                    box, info = points_to_box(points, colors, cal.shape, cfg)
                    pts_json = json.dumps([[p["x"], p["y"]] for p in points])
                    if box is None:
                        reject(info.get("reason", "invalid_box_geometry"), **{**common, **near_info}); continue
                    x0, y0, x1, y1 = box

        mask = build_caliper_mask(cal, points, M, cfg, pairs=info.get("pairs"))
        stem = safe_stem(pid, image_path)
        inpaint = inpaint_marks(cal, mask, cfg)
        inpaint_rel = f"images/{label}/inpaint/{stem}.png"
        write_image(out_dir / inpaint_rel, inpaint)
        clean_rel = ""
        if twin is not None:
            clean_rel = f"images/{label}/clean/{pid}__{Path(twin['path']).stem}.png"
            if not (out_dir / clean_rel).exists():
                write_image(out_dir / clean_rel, twin["bgr"])
        elif near is not None:
            clean_rel = f"images/{label}/near_clean/{stem}.png"   # registered into this caliper frame's coordinates
            write_image(out_dir / clean_rel, near["bgr"])
        if TRAIN_IMAGE_MODE == "clean_when_available" and clean_rel:
            train_rel, image_source = clean_rel, ("clean_twin" if twin is not None else "near_twin")
        elif label == "Hemangioma" and HEM_WITHOUT_TWIN == "reject":
            reject("hemangioma_without_clean_twin", **common); continue
        else:
            train_rel, image_source = inpaint_rel, "inpainted"

        acc.append({**base, "train_image_rel": train_rel, "image_source": image_source,
                    "inpaint_rel": inpaint_rel, "clean_rel": clean_rel, "img_w": w, "img_h": h,
                    "x_min": x0, "y_min": y0, "x_max": x1, "y_max": y1,
                    "bbox_w_px": round(x1 - x0, 1), "bbox_h_px": round(y1 - y0, 1),
                    "diameter_px": info["diameter_px"], "second_diameter_px": info["second_diameter_px"],
                    "square_side_px": info["square_side_px"], "box_clipped": info["clipped"],
                    "n_marks": len(points), "points_json": pts_json, "pairs_json": json.dumps(info.get("pairs")),
                    "point_kinds_json": json.dumps([int(p["kind"]) for p in points]),
                    "point_scores_json": json.dumps([p["score"] for p in points]),
                    "min_point_score": float(min(p["score"] for p in points)),
                    "point_source": point_source, "mask_pixels": int((mask > 0).sum()),
                    "twin_reason": twin_info["reason"], "twin_best_frac": twin_info.get("best_frac", np.nan),
                    "twin_second_frac": twin_info.get("second_frac", np.nan),
                    "near_twin_source": str(Path(near["path"]).relative_to(raw_root)).replace("\\", "/") if near is not None else "",
                    **{k: v for k, v in near_info.items() if k != "near_candidate"}})
        st.append({**base, "status": "kept"})
        if twin is not None:
            try:
                ev.append({"label": label, "patient_group_id": pid, "caliper_rel": rel,
                           "twin_rel": str(Path(twin["path"]).relative_to(raw_root)).replace("\\", "/"),
                           "point_source": point_source,
                           **detector_pair_validation(cal, twin["bgr"], mask, points, cfg)})
            except Exception as exc:
                ev.append({"label": label, "patient_group_id": pid, "caliper_rel": rel, "evaluation_error": str(exc)[:200]})
        if twin is not None and point_source == "twin_difference":
            try:
                ev_sa.append({"label": label, "patient_group_id": pid, "split": split, "caliper_rel": rel,
                              **standalone_detector_eval(cal, twin["bgr"], points, cfg)})
            except Exception as exc:
                ev_sa.append({"label": label, "patient_group_id": pid, "caliper_rel": rel, "evaluation_error": str(exc)[:200]})
    return acc, rej, ev, st, ev_sa, near_log


def _box_iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def merge_boxes_per_image(boxes, dup_iou=0.5):
    """Several caliper measurements can map to the same clean twin: one training row per image.
    Boxes of the same lesion saved twice (IoU >= dup_iou) are kept once (the larger one)."""
    image_rows = []
    for train_rel, group in boxes.groupby("train_image_rel", sort=True):
        if group.patient_group_id.nunique() != 1 or group.label.nunique() != 1 or group.split.nunique() != 1:
            raise AssertionError(f"Conflicting patient/class/split for shared training image: {train_rel}")
        g = group.assign(_area=(group.x_max - group.x_min) * (group.y_max - group.y_min)).sort_values("_area", ascending=False)
        keep_c, keep_d = [], []
        for _, r in g.iterrows():
            c = [float(r.x_min), float(r.y_min), float(r.x_max), float(r.y_max)]
            if all(_box_iou(c, k) < dup_iou for k in keep_c):
                keep_c.append(c); keep_d.append(float(r.diameter_px))
        image_rows.append({"train_image_rel": train_rel, "label": group.label.iloc[0],
                           "patient_group_id": group.patient_group_id.iloc[0], "split": group.split.iloc[0],
                           "image_source": group.image_source.iloc[0], "img_w": int(group.img_w.iloc[0]),
                           "img_h": int(group.img_h.iloc[0]), "n_boxes": len(keep_c),
                           "n_caliper_images": int(len(group)),
                           "boxes_json": json.dumps(keep_c), "diameters_px_json": json.dumps(keep_d),
                           "caliper_rels_json": json.dumps(group.caliper_rel.tolist())})
    return pd.DataFrame(image_rows)


def standalone_summary(sa):
    """Point precision / recall of the stand-alone detector on exact-twin frames (v6, reproducible)."""
    if sa.empty or "tp_vs_twin" not in sa:
        return {}
    s = sa.dropna(subset=["tp_vs_twin"])
    out = {"n_frames": int(len(s))}
    for name in ("twin", "blob"):
        tp, fp, fn = s[f"tp_vs_{name}"].sum(), s[f"fp_vs_{name}"].sum(), s[f"fn_vs_{name}"].sum()
        out[f"vs_{name}"] = {"precision": round(float(tp / max(tp + fp, 1)), 4),
                             "recall": round(float(tp / max(tp + fn, 1)), 4),
                             "exact_frame_rate": round(float(s[f"exact_vs_{name}"].mean()), 4)}
    out["note"] = ("vs_twin: reference = twin-guided points (detector restricted to the twin difference); "
                   "vs_blob: reference = cross-sized difference blobs (independent of the detector). "
                   "Hemangioma only: HCC has no exact twins.")
    return out
