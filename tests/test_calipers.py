"""Tests for caliper-mark detection and lesion crops, on synthetic frames only."""

import numpy as np
import pytest
from PIL import Image

from liversira_ai.cv.calipers import (
    colored_fraction,
    crop_resize,
    detect_marks,
    dhash,
    lesion_box,
    remove_marks,
    tissue_box,
)


def _tissue(rows=200, cols=260, seed=0):
    rng = np.random.default_rng(seed)
    gray = rng.integers(60, 120, (rows, cols))
    return np.repeat(gray[..., None], 3, axis=2).astype(np.uint8)


def _outlined_cross(frame, y, x, arm=6):
    frame[y - arm - 1:y + arm + 2, x - 2:x + 3] = 0  # black outline
    frame[y - 2:y + 3, x - arm - 1:x + arm + 2] = 0
    frame[y - arm:y + arm + 1, x] = 255  # white stroke
    frame[y, x - arm:x + arm + 1] = 255


def _thin_cross(frame, y, x, arm=5):
    frame[y - arm:y + arm + 1, x] = 255
    frame[y, x - arm:x + arm + 1] = 255


def test_detects_both_mark_styles_but_not_a_bright_blob() -> None:
    frame = _tissue()
    _outlined_cross(frame, 50, 50)
    _thin_cross(frame, 60, 180)
    frame[140:148, 100:108] = 255  # filled bright speckle, not a mark
    marks = detect_marks(frame)
    assert len(marks) == 2
    found = sorted((round(y), round(x)) for y, x in marks)
    assert abs(found[0][0] - 50) <= 2 and abs(found[0][1] - 50) <= 2
    assert abs(found[1][0] - 60) <= 2 and abs(found[1][1] - 180) <= 2


def test_lesion_box_rule() -> None:
    assert lesion_box([(10, 10)]) is None
    assert lesion_box([(0, 0)] * 5) is None
    top, left, bottom, right = lesion_box([(50, 40), (50, 80)], margin=1.5)
    assert (bottom - top, right - left) == (60, 60)  # 40 px apart x 1.5
    assert (top + bottom) / 2 == 50 and (left + right) / 2 == 60


def test_remove_marks_repaints_the_mark_only() -> None:
    frame = _tissue()
    _outlined_cross(frame, 50, 50)
    cleaned = remove_marks(frame, [(50, 50)])
    assert cleaned[44:57, 44:57].max() < 200 and cleaned[44:57, 44:57].min() > 40
    assert np.array_equal(cleaned[100:, 100:], frame[100:, 100:])  # far away: untouched


def test_crops_and_tissue_box() -> None:
    frame = _tissue()
    box = (20, 20, 80, 80)
    assert crop_resize(frame, box).size == (224, 224)
    assert crop_resize(frame, (-30, 230, 30, 290)).size == (224, 224)  # shifted inside the frame

    other = tissue_box(frame, box, seed=1)
    assert other is not None and other[2] - other[0] == pytest.approx(60)
    assert other[2] <= 20 or other[0] >= 80 or other[3] <= 20 or other[1] >= 80

    black = np.zeros_like(frame)
    assert tissue_box(black, box) is None


def test_colored_fraction_and_dhash() -> None:
    frame = _tissue()
    assert colored_fraction(frame) == 0
    frame[:20, :20] = (0, 0, 255)
    assert colored_fraction(frame) == pytest.approx(400 / frame[..., 0].size)

    yy, xx = np.mgrid[:200, :260]
    smooth = Image.fromarray((128 + 100 * np.sin(xx / 25) * np.cos(yy / 30)).astype(np.uint8))
    other = Image.fromarray((128 + 100 * np.cos(xx / 15) * np.sin(yy / 40)).astype(np.uint8))
    assert (dhash(smooth) != dhash(smooth.resize((130, 100)))).sum() <= 10  # same picture, other size
    assert (dhash(smooth) != dhash(other)).sum() > 60


def test_inner_box_keeps_marks_out() -> None:
    from liversira_ai.cv.calipers import inner_box

    marks = [(100, 60), (100, 160)]  # 100 px apart, horizontal
    top, left, bottom, right = inner_box(marks, fraction=0.7, clearance=10)
    assert bottom - top == pytest.approx(70) and (left + right) / 2 == 110
    for y, x in marks:
        assert x <= left - 10 or x >= right + 10  # clear of the crop

    # a short second diameter forces the square to shrink
    top, left, bottom, right = inner_box(marks + [(80, 110), (120, 110)], clearance=10, min_side=10)
    assert bottom - top == pytest.approx(20)  # nearest mark 20 px away, minus 10 clearance, both sides
    assert inner_box(marks + [(80, 110), (120, 110)], clearance=10) is None  # below min_side 32
    assert inner_box(marks + [(95, 110), (105, 110)], clearance=10) is None  # too small
    assert inner_box([(0, 0)]) is None


def test_tissue_box_with_another_side() -> None:
    frame = _tissue()
    other = tissue_box(frame, (20, 20, 120, 120), seed=0, side=40)
    assert other is not None and other[2] - other[0] == pytest.approx(40)


def _fan_frame():
    """Tissue in a trapezoid on a flat dark background."""
    frame = np.full((240, 300, 3), 2, dtype=np.uint8)
    yy, xx = np.mgrid[:240, :300]
    fan = (yy >= 20) & (yy < 220) & (np.abs(xx - 150) <= 40 + 0.5 * (yy - 20))
    frame[fan] = _tissue(240, 300)[fan]
    return frame, fan


def test_fan_mask_stays_inside_the_fan() -> None:
    from liversira_ai.cv.calipers import fan_mask

    frame, fan = _fan_frame()
    frame[5:15, 5:60] = 200  # a logo outside the fan
    frame[:60, 60:135] = 12  # a menu box over the fan's corner
    fan[:60, 60:135] = False
    frame[100:130, 140:170] = 2  # a dark vessel inside it
    mask = fan_mask(frame)
    assert not (mask & ~fan).any()
    assert mask.sum() > 0.85 * fan.sum()
    assert mask[115, 155]


def test_graphics_mask_finds_marks_digits_and_dots() -> None:
    from liversira_ai.cv.calipers import graphics_mask

    clean = _tissue()
    assert not graphics_mask(clean).any()
    frame = clean.copy()
    _outlined_cross(frame, 50, 50)
    frame[95:105, 120:122] = 220  # a "1"
    frame[150:153, 200:203] = (150, 220, 110)  # a green dot
    frame[95:105, 180:182] = (107, 156, 134)  # a teal "1"
    frame[180, 40:100:5] = 230  # a dotted line, one pixel per dot
    frame[20, 200] = 230  # a lone bright pixel is speckle, not a dotted line
    mask = graphics_mask(frame)
    assert mask[50, 46] and mask[100, 120] and mask[151, 201] and mask[100, 180]
    assert mask[180, 40:100:5].all() and not mask[20, 200]
    mask[40:61, 40:61] = mask[95:105, 120:122] = mask[150:153, 200:203] = mask[95:105, 180:182] = mask[180] = False
    assert not mask.any()


def test_matched_tissue_box_prefers_the_same_depth() -> None:
    from liversira_ai.cv.calipers import matched_tissue_box

    allowed = np.ones((200, 300), dtype=bool)
    box = (80, 100, 140, 160)
    top, left, bottom, right = matched_tissue_box(allowed, box, seed=0)
    assert (top, bottom - top, right - left) == (80, 60, 60)
    assert right <= 100 or left >= 160
    assert matched_tissue_box(allowed, box, seed=0) == (top, left, bottom, right)

    allowed[:, 160:] = allowed[:, :100] = False  # nothing beside the box, only above and below
    allowed[145, 120] = False  # no room left below
    assert matched_tissue_box(allowed, box) == (20, 100, 80, 160)  # the nearest free place, 60 rows up
    allowed[30, 120] = allowed[70, 120] = False
    assert matched_tissue_box(allowed, box) is None


def test_covered_crop_draws_the_same_discs_on_any_crop() -> None:
    from liversira_ai.cv.calipers import DISC_RADIUS, covered_crop

    frame = _tissue()
    _outlined_cross(frame, 50, 40)
    _outlined_cross(frame, 50, 80)
    frame[70:75, 60:65, 2] += 12  # a faint color stain left by JPEG
    centres = [(0.5, 1 / 6), (0.5, 5 / 6)]
    lesion = np.asarray(covered_crop(frame, (20, 30, 80, 90), centres))
    tissue = np.asarray(covered_crop(frame, (100, 150, 160, 210), centres))
    yy, xx = np.mgrid[:224, :224]
    disc = np.minimum(np.hypot(yy - 112, xx - 224 / 6), np.hypot(yy - 112, xx - 5 * 224 / 6)) <= DISC_RADIUS - 1
    assert (lesion[disc] == 128).all() and (tissue[disc] == 128).all()
    assert lesion[~disc].max() < 200  # no white stroke left
    assert (lesion.max(2) == lesion.min(2)).all()  # no color left
