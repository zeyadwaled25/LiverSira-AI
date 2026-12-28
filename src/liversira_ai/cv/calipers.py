"""Lesion location from the radiologists' caliper marks in SMC-LUD.

SMC-LUD ships, next to the clean frames, "caliper" frames on which a
radiologist measured the lesion. The marks are small crosses: mostly white
with a black outline, sometimes green or yellow, sometimes a thin cross with
no outline. Their positions give the lesion's extent without any new manual
annotation. The same rules are applied to both classes.

This is the first mark detector. ``caliper_points`` came later, finds the marks
in more images and makes the lesion boxes. This module still gives the check for
colored images (``colored_fraction``), the places for tissue crops and the
helpers of the lesion-against-tissue experiments.

Its accuracy is measured against Hemangioma caliper frames that match a clean
frame pixel for pixel (the difference is the marks):
``results/cv/lesion_boxes/first_mark_detector.json``. No HCC caliper frame has
such an exact twin. For 174 of them ``lesion_dataset`` found the same view in a
clean file that was exported separately.
"""

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

MAX_COLORED_FRACTION = 0.005  # above this the frame is Doppler or CEUS, not B-mode
BOX_MARGIN = 1.5  # box side = largest distance between marks x margin
MARK_RADIUS = 10  # pixels around a mark centre that removal repaints
DISC_RADIUS = 40  # radius of the disc that hides a mark, in pixels of the 224-pixel crop


def colored_fraction(rgb):
    """Share of strongly colored pixels (channel spread >= 60)."""
    rgb = np.asarray(rgb, dtype=np.int16)
    return float(((rgb.max(2) - rgb.min(2)) >= 60).mean())


def is_b_mode(rgb, max_colored=MAX_COLORED_FRACTION):
    return colored_fraction(rgb) <= max_colored


def _labelled(mask, dilate):
    if dilate:
        mask = ndimage.binary_dilation(mask, iterations=dilate)
    lab, _ = ndimage.label(mask, structure=np.ones((3, 3)))
    return lab, ndimage.find_objects(lab)


def _outlined_marks(rgb):
    """White or colored strokes touching a black outline: the common mark style."""
    hi, lo = rgb.max(2), rgb.min(2)
    stroke = (lo >= 230) | ((hi - lo >= 60) & (hi >= 100))
    cand = stroke & ndimage.binary_dilation(hi <= 40, structure=np.ones((3, 3)))
    lab, objects = _labelled(cand, 2)
    marks = []
    for i, sl in enumerate(objects, 1):
        h, w = sl[0].stop - sl[0].start, sl[1].stop - sl[1].start
        if 5 <= h <= 30 and 5 <= w <= 30 and 0.5 <= h / w <= 2.0:
            ys, xs = np.nonzero((lab[sl] == i) & cand[sl])
            if len(ys) >= 6:
                marks.append((sl[0].start + ys.mean(), sl[1].start + xs.mean()))
    return marks


def _thin_crosses(rgb, arm=3):
    """Thin white or yellow crosses without an outline."""
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    bright = (rgb.min(2) >= 200) | ((r >= 170) & (g >= 170) & (b <= 110))
    h_run = ndimage.binary_opening(bright, structure=np.ones((1, 2 * arm + 1)))
    v_run = ndimage.binary_opening(bright, structure=np.ones((2 * arm + 1, 1)))
    lab, objects = _labelled(h_run | v_run, 1)
    marks = []
    for i, sl in enumerate(objects, 1):
        h, w = sl[0].stop - sl[0].start, sl[1].stop - sl[1].start
        if not (6 <= h <= 24 and 6 <= w <= 24 and 0.6 <= h / w <= 1.6):
            continue
        comp = lab[sl] == i
        on = comp & bright[sl]
        # a cross has both arms and is mostly empty; a bright speckle blob is filled
        if not ((h_run[sl] & comp).any() and (v_run[sl] & comp).any() and on.sum() <= 0.45 * h * w):
            continue
        row, col = on.sum(1).argmax(), on.sum(0).argmax()
        if on[row].sum() < 0.6 * w or on[:, col].sum() < 0.6 * h:
            continue
        if not (h / 3 <= row <= 2 * h / 3 and w / 3 <= col <= 2 * w / 3):
            continue
        y0, x0 = max(sl[0].start - 3, 0), max(sl[1].start - 3, 0)
        ring = rgb[y0:sl[0].stop + 3, x0:sl[1].stop + 3].max(2)
        if rgb[sl].max(2)[on].mean() - np.median(ring) < 80:
            continue
        marks.append((sl[0].start + row, sl[1].start + col))
    return marks


def detect_marks(rgb):
    """Caliper mark centres as (row, col), from an RGB array."""
    rgb = np.asarray(rgb, dtype=np.int16)
    marks = _outlined_marks(rgb)
    for p in _thin_crosses(rgb):
        if all(abs(p[0] - q[0]) > 8 or abs(p[1] - q[1]) > 8 for q in marks):
            marks.append(p)
    return marks


def lesion_box(marks, margin=BOX_MARGIN):
    """Square (top, left, bottom, right) around 2 to 4 marks, or None.

    Side = the largest distance between marks x ``margin``, centred on their
    mean. One rule for both classes, so box shape carries no annotation style.
    """
    if not 2 <= len(marks) <= 4:
        return None
    points = np.asarray(marks, dtype=float)
    span = max(np.hypot(*(points[i] - points[j])) for i in range(len(points)) for j in range(i + 1, len(points)))
    half = span * margin / 2
    cy, cx = points.mean(0)
    return (cy - half, cx - half, cy + half, cx + half)


def inner_box(marks, fraction=0.7, clearance=MARK_RADIUS, min_side=32):
    """Square inside the lesion that no mark reaches, or None.

    Centred on the marks' mean, side = ``fraction`` x the largest distance
    between marks, then shrunk until every mark centre is at least
    ``clearance`` pixels outside it. Needs 2 to 4 marks; None if the square
    would be smaller than ``min_side``.
    """
    if not 2 <= len(marks) <= 4:
        return None
    points = np.asarray(marks, dtype=float)
    span = max(np.hypot(*(points[i] - points[j])) for i in range(len(points)) for j in range(i + 1, len(points)))
    centre = points.mean(0)
    reach = np.abs(points - centre).max(1).min()  # nearest mark, in square (Chebyshev) distance
    half = min(fraction * span / 2, reach - clearance)
    if 2 * half < min_side:
        return None
    return (centre[0] - half, centre[1] - half, centre[0] + half, centre[1] + half)


def remove_marks(rgb, marks, radius=MARK_RADIUS):
    """Repaint mark pixels near each mark from the surrounding tissue.

    Within ``radius`` of a mark, pixels that look like a mark (white, colored
    or black outline) are filled by normalized Gaussian smoothing of the other
    pixels. The same rule runs for both classes.
    """
    full = np.asarray(rgb, dtype=np.uint8).copy()
    if not marks:
        return full
    # Work in a window around the marks; the widest smoothing reaches ~3 x 8 px.
    pad = radius + 25
    ys, xs = [p[0] for p in marks], [p[1] for p in marks]
    y0, x0 = max(int(min(ys)) - pad, 0), max(int(min(xs)) - pad, 0)
    y1, x1 = min(int(max(ys)) + pad + 1, full.shape[0]), min(int(max(xs)) + pad + 1, full.shape[1])
    full[y0:y1, x0:x1] = _repaint(full[y0:y1, x0:x1], [(y - y0, x - x0) for y, x in marks], radius)
    return full


def _repaint(rgb, marks, radius):
    rgb = rgb.astype(np.float32)
    hi, lo = rgb.max(2), rgb.min(2)
    mark_like = (lo >= 200) | (hi - lo >= 60) | (hi <= 40)
    near = np.zeros(hi.shape, dtype=bool)
    yy, xx = np.ogrid[:hi.shape[0], :hi.shape[1]]
    for y, x in marks:
        near |= (yy - y) ** 2 + (xx - x) ** 2 <= radius ** 2
    hole = near & mark_like
    valid = (~hole).astype(np.float32)
    for sigma in (2, 4, 8):
        weight = ndimage.gaussian_filter(valid, sigma)
        for c in range(3):
            filled = ndimage.gaussian_filter(rgb[..., c] * valid, sigma) / np.maximum(weight, 1e-6)
            rgb[..., c] = np.where(hole & (weight > 1e-3), filled, rgb[..., c])
        valid = np.where(hole & (weight > 1e-3), 1.0, valid)
        hole = valid == 0
    return np.clip(rgb, 0, 255).astype(np.uint8)


def crop_resize(rgb, box, size=224):
    """Crop the square box, shifted inside the frame if needed, and resize it."""
    rgb = np.asarray(rgb)
    top, left, bottom, right = box
    side = int(round(min(bottom - top, rgb.shape[0], rgb.shape[1])))
    top = int(round(min(max(top, 0), rgb.shape[0] - side)))
    left = int(round(min(max(left, 0), rgb.shape[1] - side)))
    patch = Image.fromarray(np.ascontiguousarray(rgb[top:top + side, left:left + side]).astype(np.uint8))
    return patch.resize((size, size), resample=Image.Resampling.BILINEAR)


def tissue_box(rgb, box, seed=0, tries=300, side=None):
    """A square elsewhere in the frame: inside the fan and clear of ``box``.

    ``side`` defaults to the side of ``box``. Inside the fan means mean
    brightness >= 30 and at most 10% near-black pixels. Returns None when no
    such place exists.
    """
    rgb = np.asarray(rgb, dtype=np.int16)
    hi = rgb.max(2)
    side = box[2] - box[0] if side is None else side
    rows, cols = hi.shape
    if side >= min(rows, cols):
        return None
    rng = np.random.default_rng(seed)
    for _ in range(tries):
        top, left = rng.uniform(0, rows - side), rng.uniform(0, cols - side)
        candidate = (top, left, top + side, left + side)
        clear = (candidate[2] <= box[0] or candidate[0] >= box[2] or candidate[3] <= box[1] or candidate[1] >= box[3])
        if not clear:
            continue
        region = hi[int(top):int(top + side), int(left):int(left + side)]
        if region.mean() >= 30 and (region <= 15).mean() <= 0.1:
            return candidate
    return None


def fan_mask(rgb, tolerance=3):
    """Pixels inside the ultrasound fan.

    The dark background and flat dark menu boxes that touch the frame border are
    outside; the fan is the largest region left, shrunk by 3 pixels. A shadow
    that runs into the background is left out too, so the mask errs on the small side.
    """
    hi = np.asarray(rgb).max(2).astype(np.int16)
    background = np.bincount(hi.ravel(), minlength=256)[:41].argmax()
    dark = ndimage.uniform_filter(hi.astype(np.float32), 5) <= background + tolerance
    flat = ndimage.maximum_filter(hi, 7) - ndimage.minimum_filter(hi, 7) <= 2
    lab, _ = ndimage.label(dark | (flat & (hi <= 40)))
    border = np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]])
    inside = ~np.isin(lab, border[border > 0])
    lab, n = ndimage.label(ndimage.binary_opening(inside, iterations=6))  # cut thin bridges to text and logos
    if n == 0:
        return np.zeros(hi.shape, dtype=bool)
    largest = lab == 1 + np.bincount(lab.ravel())[1:].argmax()
    return ndimage.binary_erosion(largest, structure=np.ones((3, 3)), iterations=3, border_value=1)


def graphics_mask(rgb, min_pixels=5):
    """Pixels of burned-in graphics: marks, their digits and letters, dotted lines, text.

    Strongly colored or greenish pixels, white strokes on a black outline, and
    strokes thinner than 5 pixels that are at least 90 brighter than their
    surroundings. Kept in groups of ``min_pixels`` or more; pixels up to 4 apart
    are one group, so the dots of a dotted line count together. Sharp bright
    reflectors in tissue are caught as well.
    """
    rgb = np.asarray(rgb, dtype=np.int16)
    hi, lo = rgb.max(2), rgb.min(2)
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    colored = (hi >= 80) & ((hi - lo >= 60) | (g - np.maximum(r, b) >= 15))
    outlined = (lo >= 230) & ndimage.binary_dilation(hi <= 40, structure=np.ones((3, 3)))
    thin = (hi >= 170) & (hi - ndimage.grey_opening(hi, size=(5, 5)) >= 90)
    mask = colored | outlined | thin
    lab, n = ndimage.label(ndimage.binary_dilation(mask, structure=np.ones((3, 3)), iterations=2))
    size = np.bincount(lab[mask], minlength=n + 1)
    return mask & (size[lab] >= min_pixels)


def matched_tissue_box(allowed, box, seed=0):
    """A square the size of ``box`` at the nearest depth, or None.

    Every pixel of it is ``allowed`` (a boolean mask) and it does not overlap
    ``box``. Depth is the image row; places at the same distance in depth are
    drawn at random by ``seed``. ``box`` holds integers.
    """
    top, left, bottom, right = box
    side = bottom - top
    if side >= min(allowed.shape):
        return None
    blocked = np.pad(~allowed, ((1, 0), (1, 0))).astype(np.int64).cumsum(0).cumsum(1)
    inside = blocked[side:, side:] - blocked[:-side, side:] - blocked[side:, :-side] + blocked[:-side, :-side]
    rows, cols = np.nonzero(inside == 0)
    clear = (rows >= bottom) | (rows + side <= top) | (cols >= right) | (cols + side <= left)
    rows, cols = rows[clear], cols[clear]
    if len(rows) == 0:
        return None
    offset = np.abs(rows - top)
    k = np.random.default_rng(seed).choice(np.flatnonzero(offset == offset.min()))
    return int(rows[k]), int(cols[k]), int(rows[k]) + side, int(cols[k]) + side


def covered_crop(rgb, box, centres, radius=DISC_RADIUS, size=224, gray=128):
    """``crop_resize`` in grayscale, with a gray disc of ``radius`` output pixels at each centre.

    ``centres`` are (row, col) as fractions of the box side, so the discs of
    one crop can be drawn at the same places in another. Grayscale because JPEG
    spreads the color of a mark up to 16 pixels past it, further than the disc.
    """
    crop = crop_resize(rgb, box, size).convert("L").convert("RGB")
    draw = ImageDraw.Draw(crop)
    for y, x in centres:
        y, x = y * size, x * size
        draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=(gray, gray, gray))
    return crop


def dhash(image, size=16):
    """Difference hash of a grayscale thumbnail, as a bool array of size*size bits."""
    gray = np.asarray(image.convert("L").resize((size + 1, size), Image.Resampling.BILINEAR), dtype=np.int16)
    return (gray[:, 1:] > gray[:, :-1]).ravel()


def true_marks(caliper, clean, threshold=40):
    """Mark centres from a caliper frame and its clean twin: the cross-sized blobs where they differ."""
    changed = np.abs(np.asarray(caliper, np.int16) - np.asarray(clean, np.int16)).max(2) > threshold
    labelled, _ = ndimage.label(ndimage.binary_dilation(changed, iterations=2), structure=np.ones((3, 3)))
    marks = []
    for sl in ndimage.find_objects(labelled):
        h, w = sl[0].stop - sl[0].start, sl[1].stop - sl[1].start
        if 5 <= h <= 30 and 5 <= w <= 30 and 0.5 <= h / w <= 2:  # cross-sized, not measurement text
            marks.append(((sl[0].start + sl[0].stop) / 2, (sl[1].start + sl[1].stop) / 2))
    return marks


def clean_twin(caliper, cleans, max_changed=0.005, threshold=40):
    """Index of the same-shape clean frame that differs from ``caliper`` in at most ``max_changed`` of pixels, or None."""
    caliper = np.asarray(caliper, np.int16)
    best, best_changed = None, max_changed
    for i, clean in enumerate(cleans):
        if clean.shape == caliper.shape:
            changed = (np.abs(caliper - np.asarray(clean, np.int16)).max(2) > threshold).mean()
            if changed <= best_changed:
                best, best_changed = i, changed
    return best
