"""Where the lesion is, from the caliper marks on an ultrasound image: mark points, then a square box.

These are the rules that built ``lesion_bbox_dataset_v6`` (Task 2, part A, 15 December 2026), moved
from that notebook word for word. Images are BGR arrays, as OpenCV reads them. ``box_from_marks`` is
the one-call version for an RGB array.

- A mark is a small bright cross ("+" or "x") of any color. Text on the screen is left out.
- Two marks are one diameter. Four marks are two diameters that cross inside one lesion.
- The box is a square, 1.15 x the longest diameter. Every other case is refused, not guessed.

Checked on the 457 Hemangioma images that exist with and without marks: 98.0% of the images have
exactly the points found with the help of the clean image, and 88.2% exactly the points of a check
that does not use this detector. HCC has no pixel-exact clean copy, so this check is not possible
there, and the numbered sheets for a check by eye have not been filled in yet.

``calipers.py`` holds the first, simpler mark detector. The crops of the lesion-against-tissue
experiments and ``scripts/cv/audit.py`` use that one, so it stays as it was.
"""

import math

import cv2
import numpy as np

CFG = {
    # scan field
    "scan_gray_threshold": 8, "scan_close_kernel": 11,
    # caliper detector: oriented 4-arm matched filter on a 'mark-ness' (white top-hat of max(R,G,B)) map
    "tophat_kernel": 9,
    "radii": ((1, 3), (2, 4), (2, 6), (3, 8), (4, 10), (5, 12)),
    "angles": (0.0, 45.0),           # 0 = '+' marker, 45 = 'x' marker
    "min_score": 30.0, "min_arm": 40.0, "nms_px": 9, "edge_px": 10,
    "black_level": 12, "black_win": 31, "max_black_frac": 0.35,
    "strong_score": 90.0, "strong_max_black_frac": 0.75,
    "rel_score_min": 0.45, "text_bin": 60, "text_min_neighbors": 3,
    # pairing and box geometry
    "box_margin": 1.15, "min_diameter_px": 12,
    "max_pair_midpoint_gap_frac": 0.25, "min_cross_angle_deg": 45.0, "min_axis_ratio": 0.25,
    "max_pair_color_dist": 60.0,       # used only to prefer a pairing among 4 points
    "max_box_side_frac": 0.90, "min_visible_box_frac": 0.75,
    "mask_level": 35,                  # a bright pixel of a mark
    # Doppler / CEUS exclusion
    "flow_red_min_frac": 2e-5, "flow_blue_min_frac": 1.2e-4, "flow_top_exclude_frac": 0.06,
    "ceus_warm_min": 20.0,
}


def to_gray(bgr):
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)


def scan_roi(gray, cfg=CFG):
    """Filled mask of the largest non-black component (the ultrasound sector)."""
    h, w = gray.shape
    raw = (gray > cfg["scan_gray_threshold"]).astype(np.uint8) * 255
    k = int(cfg["scan_close_kernel"]) | 1
    closed = cv2.morphologyEx(raw, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(closed, 8)
    if n <= 1:
        return np.full((h, w), 255, np.uint8)
    idx = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    comp = (labels == idx).astype(np.uint8) * 255
    cnts, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(comp)
    cv2.drawContours(filled, [max(cnts, key=cv2.contourArea)], -1, 255, cv2.FILLED)
    return filled


def mark_map(bgr, cfg=CFG):
    """Bright thin structures of any colour: white top-hat of max(B,G,R)."""
    v = bgr.max(axis=2).astype(np.uint8)
    k = int(cfg["tophat_kernel"])
    th = cv2.morphologyEx(v, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    return th.astype(np.float32)


def _line_offsets(angle_deg, r1, r2):
    a = math.radians(angle_deg)
    offs = []
    for r in np.arange(r1, r2 + 0.01, 0.5):
        o = (int(round(-r * math.sin(a))), int(round(r * math.cos(a))))
        if o not in offs:
            offs.append(o)
    return offs


def _line_mean(Mp, pad, h, w, offs):
    acc = np.zeros((h, w), np.float32)
    for dy, dx in offs:
        acc += Mp[pad + dy:pad + dy + h, pad + dx:pad + dx + w]
    return acc / len(offs)


def cross_response(M, cfg=CFG):
    """score = weakest of the 4 arms minus strongest of the 4 in-between directions (max over scale/angle)."""
    h, w = M.shape
    best = np.full(M.shape, -1e9, np.float32)
    best_arm = np.zeros(M.shape, np.float32)
    best_idx = np.zeros(M.shape, np.int16)
    Mb = cv2.GaussianBlur(M, (3, 3), 0.7)
    pad = max(r2 for _, r2 in cfg["radii"]) + 2
    Mp = cv2.copyMakeBorder(Mb, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)
    idx = 0
    for r1, r2 in cfg["radii"]:
        for th in cfg["angles"]:
            amin = omax = None
            for q in range(4):
                a = _line_mean(Mp, pad, h, w, _line_offsets(th + 90 * q, r1, r2))
                o = _line_mean(Mp, pad, h, w, _line_offsets(th + 45 + 90 * q, max(r1, 2.5), max(r2, 3)))
                amin = a if amin is None else np.minimum(amin, a)
                omax = o if omax is None else np.maximum(omax, o)
            score = amin - omax
            better = score > best
            best[better] = score[better]
            best_arm[better] = amin[better]
            best_idx[better] = idx
            idx += 1
    return best, best_arm, best_idx


def detect_caliper_points(bgr, cfg=CFG, restrict_mask=None, min_score=None, min_arm=None):
    """Return (points, M). Each point: x, y, score, arm, kind (kind % 2 == 0 -> '+', 1 -> 'x')."""
    gray = to_gray(bgr)
    h, w = gray.shape
    min_score = cfg["min_score"] if min_score is None else min_score
    min_arm = cfg["min_arm"] if min_arm is None else min_arm
    roi = scan_roi(gray, cfg)
    black = (gray <= cfg["black_level"]).astype(np.float32)
    bw = int(cfg["black_win"])
    black_frac = cv2.boxFilter(black, -1, (bw, bw), normalize=True, borderType=cv2.BORDER_CONSTANT)
    e = int(cfg["edge_px"])
    inner = np.zeros((h, w), bool); inner[e:h - e, e:w - e] = True
    M = mark_map(bgr, cfg)
    score, arm, idx = cross_response(M, cfg)
    on_tissue = (roi > 0) & (black_frac <= cfg["max_black_frac"])
    strong_near_black = (score >= cfg["strong_score"]) & (black_frac <= cfg["strong_max_black_frac"])
    ok = (score >= min_score) & (arm >= min_arm) & inner & (on_tissue | strong_near_black)
    if restrict_mask is not None:
        ok &= restrict_mask > 0
    k = 2 * int(cfg["nms_px"]) + 1
    local_max = score >= cv2.dilate(score, np.ones((k, k), np.uint8))
    ys, xs = np.where(ok & local_max)
    cands = sorted(((float(score[y, x]), int(x), int(y), int(idx[y, x]), float(arm[y, x])) for y, x in zip(ys, xs)),
                   reverse=True)
    sel = []
    for s, x, y, i, a in cands:
        if all(math.hypot(x - q["x"], y - q["y"]) > cfg["nms_px"] for q in sel):
            sel.append({"x": x, "y": y, "score": round(s, 1), "arm": round(a, 1), "kind": i})
    if sel and restrict_mask is None:
        # On-screen text: a candidate with several character-sized blobs on the same baseline is a letter.
        binm = (M >= cfg["text_bin"]).astype(np.uint8)
        n, _, st, cen = cv2.connectedComponentsWithStats(binm, 8)
        chars = [(cen[i][0], cen[i][1]) for i in range(1, n)
                 if 4 <= st[i][3] <= 16 and 2 <= st[i][2] <= 16 and st[i][4] >= 6]
        sel = [q for q in sel
               if sum(1 for cx, cy in chars if abs(cy - q["y"]) <= 5 and 6 < abs(cx - q["x"]) <= 60)
               < cfg["text_min_neighbors"]]
    if sel:
        top = max(q["score"] for q in sel)
        sel = [q for q in sel if q["score"] >= cfg["rel_score_min"] * top]
    sel.sort(key=lambda q: (q["y"], q["x"]))
    return sel, M


def marker_radius(kind, cfg=CFG):
    return int(cfg["radii"][int(kind) // len(cfg["angles"])][1])


def marker_color(bgr, M, p, cfg=CFG):
    """Chroma (B-G-R minus its mean) of the marker's own bright pixels."""
    x, y, R = int(p["x"]), int(p["y"]), marker_radius(p["kind"], cfg) + 1
    h, w = M.shape
    y0, y1, x0, x1 = max(0, y - R), min(h, y + R + 1), max(0, x - R), min(w, x + R + 1)
    sel = M[y0:y1, x0:x1] >= cfg["mask_level"]
    if sel.sum() < 3:
        return np.zeros(3, np.float32)
    px = bgr[y0:y1, x0:x1][sel].astype(np.float32)
    c = np.median(px, axis=0)
    return c - c.mean()


def flow_features(bgr, points, cfg=CFG):
    """Fractions of saturated red / blue pixels inside the scan (minus marker areas), and warm CEUS tint."""
    gray = to_gray(bgr)
    h, w = gray.shape
    roi = cv2.erode(scan_roi(gray, cfg), np.ones((15, 15), np.uint8))
    roi[: int(round(h * cfg["flow_top_exclude_frac"]))] = 0
    for p in points:
        cv2.circle(roi, (int(p["x"]), int(p["y"])), marker_radius(p["kind"], cfg) + 6, 0, -1)
    roi = roi > 0
    b, g, r = [bgr[..., i].astype(np.int16) for i in range(3)]
    k = np.ones((2, 2), np.uint8)
    red = cv2.morphologyEx(((r - g >= 60) & (r - b >= 60) & (r >= 120)).astype(np.uint8), cv2.MORPH_OPEN, k) > 0
    blue = cv2.morphologyEx(((b - r >= 60) & (b - g >= 30) & (b >= 120)).astype(np.uint8), cv2.MORPH_OPEN, k) > 0
    n = max(int(roi.sum()), 1)
    valid = roi & (gray > 30)
    warm = float(np.median((r - b)[valid])) if valid.sum() > 500 else 0.0
    return float((red & roi).sum() / n), float((blue & roi).sum() / n), warm


def doppler_or_ceus(bgr, points, cfg=CFG):
    red, blue, warm = flow_features(bgr, points, cfg)
    if warm >= cfg["ceus_warm_min"]:
        return "ceus", red, blue, warm
    if red >= cfg["flow_red_min_frac"] or blue >= cfg["flow_blue_min_frac"]:
        return "doppler", red, blue, warm
    return None, red, blue, warm


def _angle_between(v1, v2):
    c = abs(float(np.dot(v1, v2))) / max(np.linalg.norm(v1) * np.linalg.norm(v2), 1e-6)
    return math.degrees(math.acos(min(1.0, c)))


def points_to_box(points, colors, image_shape, cfg=CFG):
    """2 points = one diameter; 4 points = two diameters of the same lesion. Returns (box, info)."""
    pts = np.array([[p["x"], p["y"]] for p in points], float)
    styles = [int(p["kind"]) % len(cfg["angles"]) for p in points]
    h, w = image_shape[:2]
    n = len(pts)
    if n not in (2, 4):
        return None, {"reason": f"invalid_caliper_point_count_{n}"}
    if n == 2:
        # Colour is NOT required to match here: several scanners draw the active caliper in another colour.
        d = float(np.linalg.norm(pts[0] - pts[1]))
        if d < cfg["min_diameter_px"]:
            return None, {"reason": "diameter_too_short", "diameter_px": d}
        center, side, diam, gap, second = pts.mean(axis=0), d * cfg["box_margin"], d, 0.0, np.nan
        pairs = [(0, 1)]
    else:
        choices = []
        for a, b in [((0, 1), (2, 3)), ((0, 2), (1, 3)), ((0, 3), (1, 2))]:
            la = float(np.linalg.norm(pts[a[0]] - pts[a[1]]))
            lb = float(np.linalg.norm(pts[b[0]] - pts[b[1]]))
            gap = float(np.linalg.norm(pts[list(a)].mean(0) - pts[list(b)].mean(0)))
            consistent = int(styles[a[0]] == styles[a[1]]) + int(styles[b[0]] == styles[b[1]])
            consistent += int(np.linalg.norm(colors[a[0]] - colors[a[1]]) <= cfg["max_pair_color_dist"])
            consistent += int(np.linalg.norm(colors[b[0]] - colors[b[1]]) <= cfg["max_pair_color_dist"])
            ang = _angle_between(pts[a[1]] - pts[a[0]], pts[b[1]] - pts[b[0]])
            d_max, d_min = max(la, lb), min(la, lb)
            valid = (d_min >= cfg["min_diameter_px"] and gap <= max(8.0, cfg["max_pair_midpoint_gap_frac"] * d_max)
                     and ang >= cfg["min_cross_angle_deg"] and d_min / d_max >= cfg["min_axis_ratio"])
            choices.append((-int(valid), -consistent, gap, a, b, la, lb, ang))
        # geometry first (two diameters crossing at one centre); marker style/colour only breaks ties
        choices.sort(key=lambda z: (z[0], z[1], z[2]))
        if choices[0][0] == 0:  # no valid pairing: report why, using the most compact pairing
            choices.sort(key=lambda z: z[2])
        _, _, gap, a, b, la, lb, ang = choices[0]
        pairs = [tuple(a), tuple(b)]
        diam, second = max(la, lb), min(la, lb)
        if second < cfg["min_diameter_px"]:
            return None, {"reason": "diameter_too_short", "diameter_px": second}
        if gap > max(8.0, cfg["max_pair_midpoint_gap_frac"] * diam):
            return None, {"reason": "four_points_not_one_lesion", "midpoint_gap_px": round(gap, 1)}
        if ang < cfg["min_cross_angle_deg"] or second / diam < cfg["min_axis_ratio"]:
            return None, {"reason": "four_points_not_crossing_diameters", "angle_deg": round(ang, 1)}
        lo, hi = pts.min(0), pts.max(0)
        center = (lo + hi) / 2.0
        side = max(float(hi[0] - lo[0]), float(hi[1] - lo[1]), diam) * cfg["box_margin"]
    side = max(float(side), float(cfg["min_diameter_px"]))
    x0, y0 = center - side / 2
    x1, y1 = center + side / 2
    cx0, cy0, cx1, cy1 = max(0.0, x0), max(0.0, y0), min(float(w - 1), x1), min(float(h - 1), y1)
    visible = max(0.0, cx1 - cx0) * max(0.0, cy1 - cy0) / (side * side)
    if visible < cfg["min_visible_box_frac"]:
        return None, {"reason": "box_mostly_outside_image", "visible_frac": round(visible, 3)}
    if side > min(h, w) * cfg["max_box_side_frac"]:
        return None, {"reason": "box_unusually_large"}
    return [round(float(v), 1) for v in (cx0, cy0, cx1, cy1)], {
        "reason": "ok", "diameter_px": round(diam, 2), "second_diameter_px": round(second, 2) if n == 4 else np.nan,
        "square_side_px": round(side, 2), "midpoint_gap_px": round(gap, 2), "clipped": bool(visible < 0.999),
        "visible_frac": round(visible, 3), "pairs": [[int(i), int(j)] for i, j in pairs]}


def box_from_marks(rgb, cfg=CFG):
    """The lesion box that the marks on one RGB image give: ``(box, info)``.

    ``box`` is ``[x0, y0, x1, y1]`` in the image's pixels, or None. ``info["reason"]`` is "ok" or why
    there is no box, and ``info["n_marks"]`` is the number of marks found.
    """
    bgr = np.ascontiguousarray(np.asarray(rgb, dtype=np.uint8)[..., ::-1])
    points, M = detect_caliper_points(bgr, cfg)
    if doppler_or_ceus(bgr, points, cfg)[0] is not None:
        return None, {"reason": "doppler_or_ceus", "n_marks": len(points)}
    box, info = points_to_box(points, [marker_color(bgr, M, p, cfg) for p in points], bgr.shape, cfg)
    return box, {**info, "n_marks": len(points)}
