"""The frozen classifier (C2) on the Test split. It ran once, on 1 December 2026, and does not run again.

    python scripts/cv/evaluate_test.py --split val --out FOLDER    # a dry run on Validation

The Test run was made from a notebook; this is its code. It wrote ``results/cv/test_results.json``, and while that
file exists, the script refuses to touch Test. Nothing was chosen or changed after the run.

1. **Primary: image level**, because the app scores one image: metrics at the image threshold.
2. **Patient level:** the mean P(HCC) over a patient's images, at the patient threshold.
3. **Shortcut tests**, as in ``scripts/cv/audit.py``: the aspect swap (share of decisions that flip) and the AUC from
   the four 32 x 32 corners alone.

The hashes of the frozen model (``docs/cv/model_card.md``, commit ``cf55862``) are checked before any image is read.
The 95% intervals resample patients; a drawn patient brings all of its images.
"""

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.cv.audit import hcc_margin, load_model, model_inputs, train_hemangioma_ratio  # noqa: E402

from liversira_ai.common.paths import CV_PROCESSED_DIR, ROOT  # noqa: E402
from liversira_ai.cv.calibration import by_patient, ensemble_probability, expected_calibration_error, log_loss  # noqa: E402
from liversira_ai.cv.evaluation import with_intervals  # noqa: E402

C2 = ROOT / "models" / "cv" / "square_layer4_rrc"
FROZEN = {
    "seed0.pt": "28114d035dd31888661b7b508ec335a081bc80b0e206c787e3c507dafbec9dc5",
    "seed1.pt": "aac9fe32bbeccda057bd9c43fb42f4b2fc228add7c78924ffb8fac43f791af95",
    "seed2.pt": "f495eed6bba7fd36eeac7c87e550ab996241fa97aa73d9a7c8dac586d66ae96b",
    "calibration.json": "006b48fdb250d50680c3b13de4674e26f0e694acc811f787b708ea8f9e15af0b",
    "config.yaml": "f1dd7db40ba20a8ab1beaca568baa17c007593fe6957a311fbdb5889c5bdbb5f",
}
VARIANTS = ("native", "corners", "aspect_swap")


def git(*args):
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True)


def model_margins(rows, metadata, path):
    """Each run's logit margin (HCC - Hemangioma) on the three inputs. An interrupted run resumes from its own file."""
    if path.exists():
        margins = pd.read_csv(path)
        assert (margins["destination_rel_path"] == rows["destination_rel_path"]).all()
        return margins
    models = [load_model(C2 / f"seed{s}.pt") for s in range(3)]
    assert {mode for _, mode in models} == {"square_224"}
    hem_ratio = train_hemangioma_ratio(metadata)
    cols = {f"margin_{v}_seed{s}": np.empty(len(rows)) for v in VARIANTS for s in range(3)}
    for i, (image, label) in enumerate(zip(rows["path"], rows["label"])):
        for v in VARIANTS:
            tensors = model_inputs(image, label, v, "square_224", hem_ratio)
            for s, (model, _) in enumerate(models):
                cols[f"margin_{v}_seed{s}"][i] = hcc_margin(model, tensors)
    margins = rows[["destination_rel_path", "label", "patient_group_id"]].assign(**cols, hem_ratio=hem_ratio)
    margins.to_csv(path, index=False)
    return margins


def evaluate(margins, T, threshold):
    is_hcc = (margins["label"] == "HCC").to_numpy(dtype=int)
    patients = margins["patient_group_id"].astype(str).to_numpy()
    m = {v: margins[[f"margin_{v}_seed{s}" for s in range(3)]].to_numpy().T for v in VARIANTS}
    p = ensemble_probability(m["native"], T)  # the app's P(HCC)
    p_patient, y_patient = by_patient(p, is_hcc, patients)
    operating = {
        "image @ image threshold (primary)": with_intervals(p, is_hcc, patients, threshold["image"], "image"),
        "patient @ patient threshold": with_intervals(p, is_hcc, patients, threshold["patient"], "patient"),
        "patient @ image threshold": with_intervals(p, is_hcc, patients, threshold["image"], "patient"),
    }
    losses = {"image_log_loss": log_loss(p, is_hcc), "image_ece": expected_calibration_error(p, is_hcc)[0],
              "patient_log_loss": log_loss(p_patient, y_patient),
              "patient_ece": expected_calibration_error(p_patient, y_patient)[0]}

    p_swap = ensemble_probability(m["aspect_swap"], T)
    raw, raw_swap = ensemble_probability(m["native"]), ensemble_probability(m["aspect_swap"])
    pp_swap, _ = by_patient(p_swap, is_hcc, patients)
    raw_patient, _ = by_patient(raw, is_hcc, patients)
    raw_patient_swap, _ = by_patient(raw_swap, is_hcc, patients)
    shortcuts = {
        "aspect_swap_flip_image_at_app_threshold": float(((p >= threshold["image"]) != (p_swap >= threshold["image"])).mean()),
        "aspect_swap_flip_patient_at_patient_threshold": float(((p_patient >= threshold["patient"]) != (pp_swap >= threshold["patient"])).mean()),
        "aspect_swap_flip_image_at_0.5_uncalibrated (gate definition)": float(((raw >= 0.5) != (raw_swap >= 0.5)).mean()),
        "aspect_swap_flip_patient_at_0.5_uncalibrated": float(((raw_patient >= 0.5) != (raw_patient_swap >= 0.5)).mean()),
    }
    # AUC ranks by the mean margin over seeds, as in audit.py (probabilities saturate on corners)
    aucs = {v: {level: with_intervals(m[v].mean(axis=0), is_hcc, patients, 0.0, level) for level in ("image", "patient")}
            for v in ("aspect_swap", "corners")}
    return {"operating": operating, "losses": losses, "shortcuts": shortcuts, "shortcut_aucs": aucs}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--split", choices=("test", "val"), default="test")
    parser.add_argument("--out", type=Path, default=C2, help="where the margins go (and, for val, the results)")
    args = parser.parse_args()
    results_path = (ROOT / "results" / "cv" if args.split == "test" else args.out) / f"{args.split}_results.json"
    if results_path.exists():
        raise SystemExit(f"{results_path} exists: the {args.split} evaluation already ran; it is not repeated")
    for name, expected in FROZEN.items():
        if hashlib.sha256((C2 / name).read_bytes()).hexdigest() != expected:
            raise SystemExit(f"{name} differs from the frozen model")
    if git("merge-base", "--is-ancestor", "cf55862", "HEAD").returncode != 0:
        raise SystemExit("the frozen commit is not in this history")
    cal = json.loads((C2 / "calibration.json").read_text(encoding="utf-8"))
    assert cal["app_threshold"] == "image" and cal["test_loaded"] is False

    root = Path(CV_PROCESSED_DIR) / "patient_split_v1"
    metadata = pd.read_csv(root / "patient_split_metadata.csv")
    rows = metadata[metadata["split"] == args.split].reset_index(drop=True)
    rows["path"] = [root / p.replace("\\", "/") for p in rows["destination_rel_path"]]
    others = set(metadata.loc[metadata["split"] != args.split, "patient_group_id"])
    assert not set(rows["patient_group_id"]) & others, "patient overlap with the other splits"
    args.out.mkdir(parents=True, exist_ok=True)
    margins = model_margins(rows, metadata, args.out / f"{args.split}_margins.csv")
    results = {"split": args.split, "temperature": cal["temperature"], "thresholds": cal["thresholds"],
               **evaluate(margins, cal["temperature"], cal["thresholds"]),
               "commit": git("rev-parse", "HEAD").stdout.strip(), "frozen_hashes": FROZEN}
    results_path.write_text(json.dumps(results, indent=2, default=float), encoding="utf-8")
    print("written", results_path)


if __name__ == "__main__":
    main()
