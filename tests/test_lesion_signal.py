"""Tests for the fair comparison of lesion and tissue crops, and for the scripts that open Test only once."""

import json
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

from liversira_ai.common.paths import ROOT
from liversira_ai.cv.lesion_signal import auc, by_patient, colored_marks, compare, grouped_auc, philips_like


def test_auc_equals_scikit_learn_with_ties() -> None:
    rng = np.random.default_rng(0)
    y, score = rng.integers(0, 2, 200), rng.integers(0, 12, 200)
    assert auc(y, score) == pytest.approx(roc_auc_score(y, score))


def test_grouped_auc_ignores_what_the_groups_explain() -> None:
    # the score only tells the group, and one class sits mostly in group 1
    group = np.array([0] * 50 + [1] * 50)
    y = np.array([1] * 10 + [0] * 40 + [1] * 40 + [0] * 10)
    assert auc(y, group) > 0.75
    assert grouped_auc(y, group.astype(float), group) == 0.5


def patients(n=120, seed=0):
    """Tissue knows only the scanner-like noise; the lesion crop also knows the class."""
    rng = np.random.default_rng(seed)
    y = np.repeat(np.arange(n) % 2, 2)
    noise = rng.normal(0, 1, 2 * n)
    return by_patient(np.repeat(np.arange(n), 2), y, rng.uniform(20, 120, 2 * n), noise + 2.5 * y, noise)


def test_compare_finds_a_lesion_signal_and_stays_quiet_without_one() -> None:
    table = patients()
    assert len(table) == 120 and set(table.columns) == {"y", "size", "lesion", "tissue"}
    found = compare(table, n_boot=300)
    assert found["95% low"] > 0 and found["lesion - tissue"] == pytest.approx(found["lesion AUC"] - found["tissue AUC"])
    assert compare(table, size_groups=5, n_boot=300)["95% low"] > 0
    nothing = compare(table.assign(lesion=table["tissue"]), n_boot=300)
    assert nothing["lesion - tissue"] == nothing["95% low"] == nothing["95% high"] == 0


def test_mark_style_and_color() -> None:
    assert philips_like("[6, 6]") and philips_like("[4, 6]") and not philips_like("[4, 7]")
    image = np.full((60, 60, 3), 80, np.uint8)
    image[28:33, 30] = 255
    points = np.array([[30.0, 30.0]])
    assert not colored_marks(image, points)
    image[28:33, 30] = (60, 230, 80)
    assert colored_marks(image, points)


def test_the_saved_experiment_still_gives_its_reported_result() -> None:
    from liversira_ai.cv.shortcut_probes import paired_auc_difference

    p = pd.read_csv(ROOT / "results" / "cv" / "lesion_signal" / "clean_images_probabilities.csv")
    mean = {c: p[[f"p_hcc USF-MAE {c} seed{s}" for s in range(3)]].mean(axis=1) for c in ("lesion", "tissue")}
    result = paired_auc_difference(mean["lesion"], mean["tissue"], (p["label"] == "HCC").to_numpy(int), p["patient_group_id"].to_numpy(str))
    assert round(result["auc_difference"], 4) == 0.0532 and [round(x, 4) for x in result["ci"]] == [0.0151, 0.0929]


@pytest.mark.parametrize("command, words", [
    (["scripts/cv/evaluate_test.py"], "already ran"),
    (["scripts/cv/evaluate_lesion_location.py", "--split", "test"], "supervisor"),
])
def test_test_is_not_opened_by_mistake(command, words) -> None:
    if "lesion" in command[0]:
        pytest.importorskip("cv2")
    run = subprocess.run([sys.executable, *command], cwd=ROOT, capture_output=True, text=True)
    assert run.returncode != 0 and words in run.stderr


def test_same_scanner_pieces() -> None:
    pytest.importorskip("cv2")
    from scripts.cv.same_scanner_test import balanced_weights, clamp_window, cover, taken_away

    assert clamp_window((10, 200), 100, 300, 400) == (150, 0, 250, 100)  # moved inside the image
    y, who = np.array([1, 1, 1, 0]), np.array(["a", "a", "b", "c"])
    w = balanced_weights(y, who).cpu().numpy()
    assert w[0] + w[1] == pytest.approx(w[2]) and w[:3].sum() == pytest.approx(w[3])

    image = np.full((200, 200, 3), 90, np.uint8)
    image[80:120, 80:120] = 20  # a dark lesion
    image[10:70, 10:70] = 140   # brighter tissue, used as the patch
    covered = cover(image, (70, 70, 130, 130), (10, 10, 70, 70))
    assert abs(int(covered[100, 100, 0]) - 90) <= 2  # at the brightness around the lesion
    assert np.array_equal(covered[:60], image[:60])

    names = ["as it is", "lesion covered", "tissue covered"]
    t = pd.DataFrame([[1, 4.0, 1.0, 4.0], [0, -4.0, -1.0, -4.0]], columns=["hcc", *names])
    assert taken_away(t) == pytest.approx([0.75, 0.0])


def test_every_saved_result_can_be_read() -> None:
    folder = ROOT / "results" / "cv"
    for path in folder.rglob("*.json"):
        json.loads(path.read_text(encoding="utf-8"))
    for path in folder.rglob("*.csv"):
        assert len(pd.read_csv(path)) > 0, path
