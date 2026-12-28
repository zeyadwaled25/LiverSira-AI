"""Tests for the lesion detector's data, scores and rule, and for the app's answer (lesion_location)."""

import hashlib
import json

import numpy as np
import pandas as pd
import pytest
import torch
import yaml
from PIL import Image

pytest.importorskip("cv2")  # the optional "cv" extra

from liversira_ai.cv import lesion_detector as ld  # noqa: E402
from liversira_ai.cv.lesion_location import Locator, agreed_box, checked_box, load_detectors  # noqa: E402
from test_lesion_boxes import cross, frame  # noqa: E402

BOX = [200.0, 150.0, 280.0, 230.0]


class FixedBox(torch.nn.Module):
    """Stands in for one run of the detector: always the same box."""

    def __init__(self, box):
        super().__init__()
        self.box = box
        self.anchor = torch.nn.Parameter(torch.zeros(1))

    def forward(self, images):
        found = torch.tensor([self.box, [0, 0, 5, 5]] if self.box else [], dtype=torch.float32).reshape(-1, 4)
        return [{"boxes": found, "scores": torch.tensor([0.9, 0.1][:len(found)])} for _ in images]


def shifted(box, d):
    return [v + d for v in box]


# ── the app's answer ──────────────────────────────────────────

def test_three_models_that_agree_give_the_median_box() -> None:
    boxes = [BOX, shifted(BOX, 4), shifted(BOX, 10)]
    assert agreed_box(boxes) == shifted(BOX, 4)
    assert agreed_box([BOX, BOX, shifted(BOX, 60)]) is None  # one run looks elsewhere
    assert agreed_box([BOX, None, BOX]) is None and agreed_box([]) is None


def test_locate_without_marks_uses_the_models_and_hides_the_box_until_it_is_confirmed() -> None:
    image = Image.fromarray(frame())
    runs = [FixedBox(BOX), FixedBox(shifted(BOX, 4)), FixedBox(shifted(BOX, 8))]
    answer = Locator(runs).locate(image)
    assert (answer["status"], answer["source"], answer["box"]) == ("found", "three_models", shifted(BOX, 4))
    assert answer["show_to_user"] is False and answer["image_size"] == [520, 400]
    assert Locator(runs, show_model_box=True).locate(image)["show_to_user"] is True

    unsure = Locator([*runs[:2], FixedBox(None)]).locate(image)
    assert (unsure["status"], unsure["box"], unsure["reason"]) == ("not_sure", None, "models_disagree") and unsure["message"]
    assert Locator().locate(image)["reason"] == "models_missing"


def test_locate_reads_the_marks_and_never_runs_the_models_on_a_marked_image() -> None:
    class Fails(FixedBox):
        def forward(self, images):
            raise AssertionError("the detector must not run on an image with marks")

    locator, image = Locator([Fails(BOX)] * 3), frame()
    cross(image, 200, 200)
    one = locator.locate(Image.fromarray(image))
    assert (one["status"], one["reason"]) == ("not_sure", "unclear_marks")
    cross(image, 280, 200)
    two = locator.locate(Image.fromarray(image))
    assert (two["status"], two["source"], two["show_to_user"]) == ("found", "caliper_marks", True)
    assert two["box"] == pytest.approx([194, 154, 286, 246], abs=2)


def test_a_doctors_box_always_wins() -> None:
    answer = Locator([FixedBox(BOX)] * 3).locate(Image.fromarray(frame()), doctor_box=(300, 260, 180, 90))
    assert (answer["source"], answer["box"], answer["show_to_user"]) == ("doctor", [180, 90, 300, 260], True)
    assert checked_box((-20, 10, 900, 60), 520, 400) == [0, 10, 519, 60]  # cut at the image's edge
    for bad in ((1, 2, 3), (10, 10, 12, 300), (600, 10, 700, 90), (0, 0, float("nan"), 50)):
        with pytest.raises(ValueError):
            checked_box(bad, 520, 400)


def test_a_colored_image_is_refused() -> None:
    image = frame()
    image[100:200, 100:300] = (220, 120, 30)
    answer = Locator([FixedBox(BOX)] * 3).locate(Image.fromarray(image))
    assert (answer["status"], answer["box"], answer["reason"]) == ("rejected", None, "colored_image")


def test_weights_are_checked_before_use(tmp_path) -> None:
    (tmp_path / "seed0").mkdir()
    weights = tmp_path / "seed0" / "last_model.pt"
    settings = {"checkpoints": {"seed0/last_model.pt": "0" * 64, "seed1/last_model.pt": "0" * 64}, "show_model_box": False}
    (tmp_path / "detector.json").write_text(json.dumps(settings), encoding="utf-8")
    assert load_detectors(tmp_path)[0] == []  # no weights at all: the marks and the doctor still work
    torch.save(ld.build_model(weights=None).state_dict(), weights)
    with pytest.raises(FileNotFoundError):
        load_detectors(tmp_path)  # one of two runs
    settings["checkpoints"].pop("seed1/last_model.pt")
    (tmp_path / "detector.json").write_text(json.dumps(settings), encoding="utf-8")
    with pytest.raises(ValueError):
        load_detectors(tmp_path)  # another file
    settings["checkpoints"]["seed0/last_model.pt"] = hashlib.sha256(weights.read_bytes()).hexdigest()
    (tmp_path / "detector.json").write_text(json.dumps(settings), encoding="utf-8")
    locator = Locator.load(tmp_path, device=torch.device("cpu"))
    assert len(locator.models) == 1 and not locator.models[0].training
    assert len(locator.model_boxes(frame(120, 160))) == 1


def test_the_committed_settings_keep_the_model_box_hidden() -> None:
    from liversira_ai.cv.lesion_location import MODEL_DIR

    settings = json.loads((MODEL_DIR / "detector.json").read_text(encoding="utf-8"))
    assert len(settings["checkpoints"]) == 3 and all(len(sha) == 64 for sha in settings["checkpoints"].values())
    confirmed = MODEL_DIR.parents[2] / "results" / "cv" / "lesion_detector" / "location_test.json"
    if settings["show_model_box"]:  # only after the check on images that were not used before
        assert json.loads(confirmed.read_text(encoding="utf-8"))["passes"] is True


# ── the detector ──────────────────────────────────────────────

def test_a_repeated_image_looks_different_and_the_same_seed_repeats_it(tmp_path) -> None:
    Image.fromarray(frame()).save(tmp_path / "a.png")
    rows = pd.DataFrame({"train_image_rel": ["a.png"], "image_source": ["clean_twin"], "boxes": [np.array([BOX], np.float32)]})
    data = ld.LesionDataset(rows, tmp_path, seed=0, bank=[np.ones((5, 40), bool)], paired_p=0.0, decoy_p=0.3)
    first, second, again = (data[(n, 0)] for n in (0, 1, 0))
    assert not torch.equal(first[0], second[0]) and torch.equal(first[0], again[0])
    assert first[1]["boxes"].shape == (1, 4) and first[1]["labels"].tolist() == [1]
    assert list(ld.NumberedDraws([5, 5, 2])) == [(0, 5), (1, 5), (2, 2)]


def test_test_rows_are_dropped_unless_asked_for(tmp_path) -> None:
    images = pd.DataFrame({"train_image_rel": ["a", "b"], "label": "HCC", "patient_group_id": ["p", "q"], "split": ["train", "test"],
                           "image_source": "inpainted", "boxes_json": "[[1, 2, 3, 4]]", "diameters_px_json": "[2]"})
    images.to_csv(tmp_path / "lesion_images.csv", index=False)
    images.assign(caliper_rel="c", inpaint_rel="i").to_csv(tmp_path / "lesion_boxes.csv", index=False)
    assert ld.load_tables(tmp_path)["split"].tolist() == ["train"]
    assert ld.load_tables(tmp_path, splits=("test",))["patient_group_id"].tolist() == ["q"]


def predictions(clean_hits):
    """One seed: 10 clean images per class, all other tests passed."""
    rows = [{"seed": 0, "label": c, "patient_group_id": f"{c}{i}", "train_image_rel": f"{c}{i}", "image_source": "clean_twin",
             "shown": shown, "hit": i < (clean_hits[c] if shown == "as in v3" else 10), "follows": False}
            for c in ld.CLASSES for shown in ("as in v3", "raw caliper", "erased caliper", "T3") for i in range(10)]
    return pd.DataFrame(rows)


def test_the_rule_needs_both_classes() -> None:
    count, of, rates = ld.hit_table(predictions({"HCC": 9, "Hemangioma": 7}))
    assert (count.loc[0, "HCC clean"], of.loc[0, "HCC clean"], rates.loc[0, "Hemangioma clean"]) == (9, 10, 0.7)
    assert ld.decide(rates)["show_box"] is True
    failed = ld.decide(ld.hit_table(predictions({"HCC": 9, "Hemangioma": 6}))[2])
    assert failed["show_box"] is False and all("Hemangioma" in reason for reason in failed["box_hidden_because"])


def test_iou_and_scores() -> None:
    assert ld.iou([0, 0, 10, 10], [5, 0, 15, 10]) == pytest.approx(1 / 3)
    rows = pd.DataFrame({"train_image_rel": ["a", "b"], "label": "HCC", "patient_group_id": "p", "image_source": "clean_twin",
                         "boxes": [np.array([BOX])] * 2, "diameters": [np.array([80 / 1.15])] * 2})
    scored = ld.score_predictions(rows, [(np.array(shifted(BOX, 5)), 0.9), (None, 0.0)])
    assert scored["hit"].tolist() == [True, False] and scored.loc[0, "diameter_abs_err_px"] == pytest.approx(0, abs=1e-3)


def test_the_config_has_every_setting_that_training_reads() -> None:
    with open("configs/cv/lesion_detector/v4.yaml", encoding="utf-8") as file:
        cfg = yaml.safe_load(file)
    assert {"name", "data", "expected_images", "seeds", "app_seed", "epochs", "batch_size", "learning_rate", "weight_decay",
            "warmup_iterations", "workers", "paired_p", "decoy_p", "clean_weight"} == set(cfg)
    assert cfg["app_seed"] in cfg["seeds"] and isinstance(cfg["weight_decay"], float)
