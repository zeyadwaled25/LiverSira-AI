"""Tests for the lesion's place from caliper marks: caliper_points, lesion_dataset and mark_erasing."""

import json

import numpy as np
import pandas as pd
import pytest
from PIL import Image

cv2 = pytest.importorskip("cv2")  # the optional "cv" extra

from liversira_ai.cv.caliper_points import box_from_marks, detect_caliper_points, points_to_box  # noqa: E402
from liversira_ai.cv.lesion_dataset import find_near_twin, load_clean_items, merge_boxes_per_image, process_patient  # noqa: E402
from liversira_ai.cv.lesion_dataset import CFG  # noqa: E402
from liversira_ai.cv.mark_erasing import build_bank, decoy_mask, erase, shift_layout, trace_region  # noqa: E402


def frame(height=400, width=520, seed=0):
    """Speckle inside a dark border, like a B-mode image."""
    rng = np.random.default_rng(seed)
    speckle = cv2.GaussianBlur(rng.normal(90, 45, (height, width)).astype(np.float32), (0, 0), 1.6) * 1.6 - 50
    image = np.clip(speckle, 0, 150).astype(np.uint8)
    image[:20] = image[-20:] = 0
    image[:, :20] = image[:, -20:] = 0
    return np.repeat(image[..., None], 3, axis=2)


def cross(image, x, y, arm=6, color=(255, 255, 255)):
    for thickness, c in ((3, (0, 0, 0)), (1, color)):
        cv2.line(image, (x - arm, y), (x + arm, y), c, thickness)
        cv2.line(image, (x, y - arm), (x, y + arm), c, thickness)


def test_two_marks_give_a_square_around_them() -> None:
    image = frame()
    cross(image, 200, 200)
    cross(image, 280, 200)
    box, info = box_from_marks(image)
    assert info["n_marks"] == 2 and info["reason"] == "ok"
    assert box == pytest.approx([194, 154, 286, 246], abs=2)  # centre (240, 200), side 80 x 1.15


def test_colored_marks_and_two_crossing_diameters() -> None:
    image = frame()
    for x, y in ((200, 200), (300, 200), (250, 165), (250, 235)):
        cross(image, x, y, color=(255, 255, 0))
    box, info = box_from_marks(image)
    assert info["n_marks"] == 4 and info["diameter_px"] == pytest.approx(100, abs=2)
    assert box == pytest.approx([192.5, 142.5, 307.5, 257.5], abs=2)


def test_no_marks_one_mark_and_two_lesions_give_no_box() -> None:
    assert box_from_marks(frame()) == (None, {"reason": "invalid_caliper_point_count_0", "n_marks": 0})
    one = frame()
    cross(one, 200, 200)
    assert box_from_marks(one)[1] == {"reason": "invalid_caliper_point_count_1", "n_marks": 1}
    points = [{"x": x, "y": y, "kind": 0} for x, y in ((60, 60), (100, 60), (300, 300), (340, 300))]
    box, info = points_to_box(points, [np.zeros(3)] * 4, (400, 520))
    assert box is None and info["reason"].startswith("four_points_not")


def test_a_doppler_image_is_refused() -> None:
    image = frame()
    cross(image, 200, 200)
    cross(image, 280, 200)
    image[230:260, 300:340] = (200, 20, 20)
    assert box_from_marks(image) == (None, {"reason": "doppler_or_ceus", "n_marks": 2})


@pytest.fixture
def patient(tmp_path):
    """One patient: a clean image, the same frame with marks, and the same frame moved by (4, 3) pixels with marks."""
    clean, other = frame(seed=1), frame(seed=2)
    marked = clean.copy()
    moved = cv2.warpAffine(clean, np.float32([[1, 0, 4], [0, 1, 3]]), (520, 400))
    for image in (marked, moved):
        cross(image, 220, 180)
        cross(image, 300, 180)
    for folder, name, image in (("clean", "a", clean), ("clean", "b", other), ("caliper", "same", marked), ("caliper", "moved", moved)):
        path = tmp_path / "raw" / folder / "P1" / f"{name}.png"
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(image).save(path)
    return tmp_path, clean, marked


def test_one_patient_gets_clean_copies_boxes_and_erased_images(patient) -> None:
    root, clean, marked = patient
    raw, out = root / "raw", root / "out"
    accepted, rejected, _, status, alone, _ = process_patient(
        ("Hemangioma", str(raw / "caliper" / "P1"), str(raw / "clean" / "P1"), "train", True, str(raw), str(out), CFG))
    rows = pd.DataFrame(accepted).set_index(pd.Series([r["caliper_rel"].split("/")[-1] for r in accepted]))
    assert not rejected and len(status) == 2
    assert rows["image_source"].to_dict() == {"same.png": "clean_twin", "moved.png": "near_twin"}
    assert rows.loc["same.png", ["x_min", "y_min", "x_max", "y_max"]].tolist() == pytest.approx([214, 134, 306, 226], abs=2)
    assert rows.loc["moved.png", "near_shift_px"] == pytest.approx(5, abs=0.5)
    assert alone[0]["exact_vs_twin"]  # the reader alone finds the same two marks
    erased = np.asarray(Image.open(out / rows.loc["same.png", "inpaint_rel"])).astype(int)
    marks = np.abs(marked.astype(int) - clean).max(2) > 60
    assert np.abs(erased - clean).max(2)[marks].mean() < 0.4 * np.abs(marked.astype(int) - clean).max(2)[marks].mean()

    merged = merge_boxes_per_image(rows.reset_index(drop=True))
    assert len(merged) == 2 and [len(json.loads(b)) for b in merged["boxes_json"]] == [1, 1]


def test_another_frame_of_the_patient_is_not_a_near_twin(patient) -> None:
    root, _, marked = patient
    bgr = marked[..., ::-1].copy()
    points, response = detect_caliper_points(bgr)
    items = [i for i in load_clean_items(root / "raw" / "clean" / "P1") if i["path"].stem == "b"]
    near, info, _ = find_near_twin(bgr, items, points, response)
    assert near is None and info["near_reason"] in ("not_same_frame", "geometry_out_of_range")


def test_erase_removes_every_trace_of_the_mark_itself(patient) -> None:
    _, clean, marked = patient
    area = trace_region(marked, clean, dilate=2, block=None, is_jpeg=False)
    assert area.any() and np.array_equal(erase(marked, area, 7), erase(clean, area, 7))  # only "erased here" is left
    outside = ~cv2.dilate(area.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
    assert np.array_equal(erase(marked, area, 7)[outside], marked[outside])


def test_decoys_and_the_moved_trace_stay_off_the_lesion(tmp_path) -> None:
    shape = np.zeros((400, 520), bool)
    shape[178:183, 214:227] = shape[178:183, 294:307] = True
    cv2.imwrite(str(tmp_path / "R.png"), shape.astype(np.uint8) * 255)
    bank = build_bank(pd.DataFrame({"split": ["train", "val"], "caliper_rel": ["a", "b"], "R_path": [str(tmp_path / "R.png")] * 2}))
    assert len(bank) == 1 and bank[0].shape == (5, 93)  # Train only, cut to the shape
    lesion = np.array([[214, 134, 306, 226]], np.float32)
    for seed in range(20):
        decoy = decoy_mask(frame(), lesion, np.random.default_rng(seed), bank, modes={"off_lesion": 1.0})
        assert decoy is None or not decoy[134:227, 214:307].any()
        moved, (dx, dy) = shift_layout(shape, lesion, np.random.default_rng(seed))
        assert not moved[134:226, 214:306].any()
        assert np.array_equal(np.argwhere(moved) - np.argwhere(shape), np.tile([dy, dx], (shape.sum(), 1)))
