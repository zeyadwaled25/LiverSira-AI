"""Train the lesion detector's runs from a YAML config, then judge them on Validation.

    python scripts/cv/train_lesion_detector.py configs/cv/lesion_detector/v4.yaml

Needs ``lesion_bbox_dataset_v6`` (``scripts/cv/build_lesion_boxes.py``), a GPU and the ``cv`` extra; about an hour
per run on a T4. Test rows are dropped before any image is read. A run whose ``last_model.pt`` exists is not trained
again, so with the weights in place this only repeats the evaluation. Writes to ``models/cv/<name>``:

- ``seed*/last_model.pt`` and ``seed*/history.csv``
- ``report.json``: the counts, the rule's decision and the hashes; ``val_predictions.csv``: one row per image and test

The rule (``liversira_ai.cv.lesion_detector.decide``) was fixed before v4's runs: at least 70% hits on the clean images
of each class and at most 10% of the boxes that follow a moved trace, for the mean of the runs and for the app's run.
"""

import argparse
import json
from pathlib import Path

import cv2
import pandas as pd
import torch
import torchvision
import yaml

from liversira_ai.common.paths import CV_PROCESSED_DIR, CV_RAW_DIR, ROOT
from liversira_ai.common.provenance import git_commit, sha256_file
from liversira_ai.cv.lesion_detector import (
    build_model, decide, evaluate, hit_table, load_tables, mean_intervals, summarize, train,
)
from liversira_ai.cv.mark_erasing import build_bank, build_cache


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("config", type=Path)
    parser.add_argument("--cpu", action="store_true", help="run without a GPU (very slow)")
    args = parser.parse_args()
    if not torch.cuda.is_available() and not args.cpu:
        raise SystemExit("no GPU found; give --cpu to run without one")
    device = torch.device("cpu" if args.cpu else "cuda")
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    data_dir, raw_root = Path(CV_PROCESSED_DIR) / cfg["data"], Path(CV_RAW_DIR) / "original_data"
    out = ROOT / "models" / "cv" / cfg["name"]

    images = build_cache(data_dir, raw_root, load_tables(data_dir), data_dir / "cache_v3")
    found = images["split"].value_counts().to_dict()
    if found != cfg["expected_images"]:
        raise SystemExit(f"the data set has {found} images, the config expects {cfg['expected_images']}")
    bank = build_bank(images)

    predictions = []
    for seed in cfg["seeds"]:
        path = out / f"seed{seed}" / "last_model.pt"
        if path.is_file():
            print(f"seed {seed}: already trained", flush=True)
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            model, history = train(images, data_dir, bank, seed, cfg, device)
            history.to_csv(path.with_name("history.csv"), index=False)
            torch.save(model.state_dict(), path.with_name("unfinished.pt"))
            path.with_name("unfinished.pt").replace(path)  # a save that is cut off never looks finished
        model = build_model(weights=None).to(device)
        model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
        predictions.append(evaluate(model, images[images["split"] == "val"], data_dir, raw_root).assign(seed=seed))

    predictions = pd.concat(predictions, ignore_index=True)
    count, of, rates = hit_table(predictions)
    decision, interval = decide(rates, cfg["app_seed"]), mean_intervals(predictions)
    predictions.to_csv(out / "val_predictions.csv", index=False)
    report = {
        "decision": decision,
        "results": {f"seed {s}": {name: {"count": int(count.loc[s, name]), "of": int(of.loc[s, name]), "rate": rates.loc[s, name]}
                                  for name in count.columns} for s in count.index},
        "mean": rates.mean().to_dict(), "interval_95_patients": interval,
        "all_validation_images": {str(s): summarize(p[p["shown"] == "as in v3"]) for s, p in predictions.groupby("seed")},
        "config": cfg, "git_commit": git_commit(),
        "last_model_sha256": {str(s): sha256_file(out / f"seed{s}" / "last_model.pt") for s in cfg["seeds"]},
        "versions": {"torch": torch.__version__, "torchvision": torchvision.__version__, "opencv": cv2.__version__},
        "test_opened": False,
    }
    (out / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    table = pd.DataFrame({f"seed {s}": count.loc[s].astype(str) + " of " + of.loc[s].astype(str) for s in count.index})
    print(table.assign(mean=rates.mean().map("{:.1%}".format)).to_string())
    print(json.dumps(decision, indent=2))


if __name__ == "__main__":
    main()
