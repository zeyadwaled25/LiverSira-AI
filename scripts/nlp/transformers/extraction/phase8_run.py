"""Phase 8: the single final evaluation of extraction and presence (docs/nlp/phase8_analysis_plan.md).

    python -m scripts.nlp.transformers.extraction.phase8_run --dry-run --out <folder>
    python -m scripts.nlp.transformers.extraction.phase8_run --run

``--run`` is the Phase 8 run, executed once (plan §1). It checks every freeze, writes
``results/nlp/phase8/run_started.json`` (after that the candidate list is closed), runs
every candidate on Challenge-B (E1, E2), Test (E3, presence) and the silver set's Test half
(E4), scores them, applies the decision rules (§6, §8) and writes
``results/nlp/phase8/phase8_results.{json,md}``. It refuses to start if ``run_started.json``
exists. If it stops on an error before the results are written, ``--run --resume-after-crash``
runs it again and records the crash; it refuses once the results exist.

``--dry-run`` runs the same code on development data only (Test and Challenge-B are never
opened): Validation stands in for Test and for Challenge-B, and the silver set's Validation
half for E4. It also checks that the frozen models reproduce their stored Validation
predictions. It writes only to ``--out``.

Committed outputs hold aggregates only: no study or item id and no text. Per-item predictions
go to ``data/processed/nlp/phase8/`` (gitignored). Nothing prints item text.

Readings of the plan fixed in this script before the run (its hash is in run_started.json):

- Scored fields (§5, Amendment 8): a targeted item on its ``targets``, a clean item on all four
  fields, a negative item on count. E1 = targeted items, E2 = clean + negative items.
- Every extraction candidate reads ``extract_liver_text(text).text`` (§2), Challenge-B items
  included. The presence models read what they were trained on: the full ``narrative_clean`` of
  a Test report, and the item text of a Challenge-B item.
- E3: Test studies whose source count is not 0. Targets by ``targets_from_source`` on the liver
  text; unverifiable fields are not scored (Amendment 3).
- E4: the silver set's Test rows (resolved studies only), every field of every row; the
  lesion-positive rows are also reported. Descriptive only.
- McNemar (§5): exact, on the items of the field, candidate vs C2 (``metrics.paired_comparison``
  with every item's truth "correct").
- Decision (§6): only the eligible candidate with the highest E1 accuracy (mean over seeds) is
  considered for replacing C2; if C2 shares the highest accuracy, C2 stays. If several others
  share it, each is checked against the replacement conditions: if exactly one meets them it is
  selected, if none does the field falls back as the rule says, and if several do the verdict is
  "undecided" (the rule names no single winner).
- Presence (§8): Challenge-B label = not ``negative``; Test label = the source ``has_lesion``;
  P1 on Test is re-scored from its stored Phase 5 predictions, not re-run.
"""

import argparse
import hashlib
import json
import platform
import sys
import time
import traceback
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import numpy as np

from liversira_ai.common.provenance import git_commit, sha256_file
from liversira_ai.nlp.baseline import extract_liver_lesion_features, extract_liver_lesion_features_v1_2
from liversira_ai.nlp.extraction_targets import count_class, targets_from_source, unverifiable_fields
from liversira_ai.nlp.hybrid import hybrid_h
from liversira_ai.nlp.liver_text import LIVER_TEXT_VERSION, extract_liver_text
from liversira_ai.nlp.metrics import paired_comparison, wilson_interval
from scripts.nlp.transformers.extraction.compare import parser_targets
from scripts.nlp.transformers.extraction.train import TARGET_FIELDS, field_correct

FIELDS = TARGET_FIELDS  # count, segments, attenuation, diameter_cm
SEEDS = (13, 42, 87)
OUT = Path("results/nlp/phase8")
MARKER = OUT / "run_started.json"
RESULTS_JSON = OUT / "phase8_results.json"
RESULTS_MD = OUT / "phase8_results.md"
PREDICTIONS = Path("data/processed/nlp/phase8")
SPLITS = Path("data/processed/nlp/splits.json")
MASTER = Path("data/processed/nlp/master_records.jsonl")
SILVER = Path("data/processed/nlp/silver_standard.jsonl")
SILVER_SUMMARY = Path("results/nlp/silver_set/silver_set_summary.json")
VAL_ITEMS = Path("data/processed/nlp/extraction/extraction_val_v1.jsonl")
C3_RUNS = Path("results/nlp/transformers/extraction/runs/clinicalbert")
P1_MODEL = Path("results/nlp/final_test/learned_presence_word_logreg_final.joblib")
P1_CONFIG = Path("results/nlp/final_test/learned_presence_word_logreg_final_config.json")
P1_TEST = Path("results/nlp/predictions/learned_presence_test_predictions.jsonl")
P2_WEIGHTS = Path("models/transformers/presence/clinicalbert")
P2_RUNS = Path("results/nlp/transformers/presence/clinicalbert")
EXTRACTION = ("C1", "C2", "C3", "C5")
MODEL_BASED = {"C3", "C5"}
NAMES = {"C1": "parser v1.1", "C2": "parser v1.2", "C3": "first model (ClinicalBERT)", "C5": "hybrid H"}
# §6 condition 3: every candidate runs locally (parsers, local ClinicalBERT weights, local TF-IDF + LR).
DEPLOYABLE = {"C1": True, "C2": True, "C3": True, "C5": True, "P1": True, "P2": True}
CONTROL_MIN = 0.98
CLEAN_MARGIN = 0.01
ALPHA = 0.05


def sha256_text(path: Path) -> str:
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


# ── scoring ──────────────────────────────────────────────────────────────────
def scored_fields(category: str, targets: list[str]) -> tuple[str, ...]:
    """Fields an item is scored on (§5, Amendment 8)."""
    if category == "clean":
        return FIELDS
    if category == "negative":
        return ("count",)
    return tuple(f for f in FIELDS if f in targets)


def label_targets(labels: dict[str, Any]) -> dict[str, Any]:
    """Challenge-B labels in target form."""
    segments = labels["segments"]
    return {"count": labels["count"], "segments": sorted(segments) if segments else None,
            "attenuation": labels["attenuation"], "diameter_cm": labels["diameter_cm"]}


def silver_targets(labels: dict[str, Any]) -> dict[str, Any]:
    """A silver-standard row in target form ("10+" for 10 or more; None = unstated)."""
    if labels["has_lesion"] is False:
        return {"count": "0", "segments": None, "attenuation": None, "diameter_cm": None}
    segments = labels["location_segments"]
    return {"count": count_class(labels["lesion_count"]), "segments": sorted(segments) if segments else None,
            "attenuation": labels["attenuation"], "diameter_cm": labels["diameter_cm"]}


def outcome(field: str, predicted: Any, target: Any) -> str:
    if field_correct(field, predicted, target):
        return "correct"
    return "abstained" if predicted is None else "wrong"


def accuracy(units: list[tuple[str, dict[str, Any]]], run: dict[str, dict[str, Any]], field: str) -> dict[str, Any]:
    """Wilson accuracy over (id, targets) units for one run, plus abstentions."""
    outcomes = [outcome(field, run[i][field], t[field]) for i, t in units]
    result = wilson_interval(outcomes.count("correct"), len(outcomes))
    result["abstained"] = outcomes.count("abstained")
    return result


def correct_vector(units: list[tuple[str, dict[str, Any]]], run: dict[str, dict[str, Any]], field: str) -> list[bool]:
    return [field_correct(field, run[i][field], t[field]) for i, t in units]


def summary(per_run: list[dict[str, Any]]) -> dict[str, Any]:
    """One candidate's runs: the runs, and mean ± SD over seeds when there are several."""
    values = [r["estimate"] for r in per_run if r["estimate"] is not None]
    out: dict[str, Any] = {"runs": per_run, "n": per_run[0]["n"]}
    out["mean"] = round(float(np.mean(values)), 6) if values else None
    out["sd"] = round(float(np.std(values, ddof=1)), 6) if len(values) > 1 else None
    return out


def mcnemar(units, run, c2_run, field) -> dict[str, Any]:
    truth = [True] * len(units)
    if not units:
        return {"studies": 0, "mcnemar_exact_p": None}
    result = paired_comparison(truth, correct_vector(units, run, field), correct_vector(units, c2_run, field))
    return {k: result[k] for k in ("studies", "first_correct_second_wrong", "second_correct_first_wrong",
                                   "mcnemar_exact_p")}


# ── decision rules ───────────────────────────────────────────────────────────
def decide_field(e1: dict[str, dict], e2: dict[str, dict], e3: dict[str, dict],
                 paired: dict[str, list[dict]]) -> dict[str, Any]:
    """§6 for one field. e1/e2/e3: candidate -> summary(); paired: candidate -> per-run McNemar vs C2 on E1."""
    c1_e3 = e3["C1"]["runs"][0]["estimate"]
    eligibility = {}
    for cid in EXTRACTION:
        control = [r["estimate"] for r in e2[cid]["runs"]]
        clean = [r["estimate"] for r in e3[cid]["runs"]]
        conditions = {
            "control": all(v is not None and v >= CONTROL_MIN for v in control),
            "clean_data": all(v is not None and c1_e3 is not None and v >= c1_e3 - CLEAN_MARGIN - 1e-12
                              for v in clean),
            "deployable": DEPLOYABLE[cid],
        }
        eligibility[cid] = {**conditions, "eligible": all(conditions.values())}
    eligible = [c for c in EXTRACTION if eligibility[c]["eligible"]]
    out: dict[str, Any] = {"eligibility": eligibility, "c1_e3": c1_e3,
                           "e1_mean": {c: e1[c]["mean"] for c in EXTRACTION}}
    c2_ok = eligibility["C2"]["eligible"]
    fallback = ("C2", "C2 is eligible") if c2_ok else ("not ready", "C2 is not eligible")
    if not eligible:
        out.update(verdict="not ready", top=[], reason="no candidate is eligible")
        return out
    best = max(e1[c]["mean"] for c in eligible)
    top = [c for c in eligible if e1[c]["mean"] == best]
    out["top"] = top
    if "C2" in top:
        out.update(verdict="C2", reason="C2 has the highest E1 accuracy among the eligible candidates")
        return out
    c2_e1 = e1["C2"]["runs"][0]["estimate"]
    replacement, qualifying = {}, []
    for cand in top:
        if cand == "C1":
            replacement[cand] = {"can_replace": False, "why": "C1 cannot replace C2 (it is contained in C2)"}
            continue
        higher = all(r["estimate"] > c2_e1 for r in e1[cand]["runs"])
        significant = all(p["mcnemar_exact_p"] is not None and p["mcnemar_exact_p"] < ALPHA for p in paired[cand])
        replacement[cand] = {"can_replace": higher and significant, "higher_than_c2_every_seed": higher,
                             "mcnemar_p_below_0_05_every_seed": significant}
        if higher and significant:
            qualifying.append(cand)
    out["replacement"] = replacement
    tied = f" (tied: {', '.join(top)})" if len(top) > 1 else ""
    if len(qualifying) == 1:
        out.update(verdict=qualifying[0], reason=f"{qualifying[0]} has the highest E1 accuracy{tied} and beats C2 "
                                                 f"in every seed with McNemar p < 0.05")
    elif len(qualifying) > 1:
        out.update(verdict="undecided", reason=f"{', '.join(qualifying)} tie for the highest E1 accuracy and each "
                                               f"beats C2; the rule names no single winner")
    else:
        out.update(verdict=fallback[0], reason=f"{', '.join(top)} {'have' if len(top) > 1 else 'has'} the highest E1 "
                                               f"accuracy{tied} but none can replace C2 (beat C2 in every seed with "
                                               f"p < 0.05, and not C1); {fallback[1]}")
    return out


def decide_presence(cb: dict[str, dict], test: dict[str, dict], paired: list[dict]) -> dict[str, Any]:
    """§8: P2 replaces P1 only if, for every seed, it beats P1 on Challenge-B with p < 0.05,
    its Test accuracy is >= P1's - 0.01, and it is deployable."""
    p1_cb = cb["P1"]["runs"][0]["estimate"]
    p1_test = test["P1"]["runs"][0]["estimate"]
    higher = all(r["estimate"] > p1_cb for r in cb["P2"]["runs"])
    significant = all(p["mcnemar_exact_p"] is not None and p["mcnemar_exact_p"] < ALPHA for p in paired)
    clean = all(r["estimate"] >= p1_test - CLEAN_MARGIN - 1e-12 for r in test["P2"]["runs"])
    conditions = {"challenge_b_higher_every_seed": higher, "mcnemar_p_below_0_05_every_seed": significant,
                  "test_within_0_01_every_seed": clean, "deployable": DEPLOYABLE["P2"]}
    verdict = "P2" if all(conditions.values()) else "P1"
    return {"conditions": conditions, "verdict": verdict,
            "reason": "P2 meets every condition" if verdict == "P2" else "P2 does not meet every condition; P1 stays"}


# ── data ─────────────────────────────────────────────────────────────────────
def master_texts(ids: set[str]) -> dict[str, str]:
    out = {}
    with MASTER.open(encoding="utf-8") as handle:
        for line in handle:
            record = json.loads(line)
            if record["id"] in ids:
                out[record["id"]] = record["reports"].get("narrative_clean") or ""
    return out


def real_units(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """E3 items: lesion-positive studies, targets from source labels on the liver-only text."""
    units = []
    for r in rows:
        if r["count"] == 0:
            continue
        text = extract_liver_text(r["full_text"]).text
        targets = targets_from_source(text, r["count"], r["location"], r["diameter"], r["attenuation"])
        item = {"id": r["id"], "category": "real", "subtype": "real", "targets": targets}
        units.append({"id": r["id"], "text": text, "targets": {f: targets[f] for f in FIELDS},
                      "unverifiable": unverifiable_fields(item)})
    return units


def load_real(split: str) -> dict[str, Any]:
    from liversira_ai.nlp.transformer_data import load_examples
    from scripts.nlp.transformers.extraction.build_training_set import load_rows

    ids = json.loads(SPLITS.read_text(encoding="utf-8"))[split]
    rows = load_rows(set(ids))
    e3 = real_units(rows)
    presence = load_examples(ids)  # full narrative_clean + source has_lesion, studies with a label
    silver_rows = [r for r in read_jsonl(SILVER) if r["split"] == split]
    texts = master_texts({r["id"] for r in silver_rows})
    e4 = [{"id": r["id"], "text": extract_liver_text(texts[r["id"]]).text, "full_text": texts[r["id"]],
           "targets": silver_targets(r["labels"]), "has_lesion": r["labels"]["has_lesion"]} for r in silver_rows]
    return {"e3": e3, "presence": presence, "e4": e4, "split_size": len(ids), "rows": len(rows)}


def load_challenge_b() -> dict[str, Any]:
    from scripts.nlp.transformers.extraction.validate_challenge_b import COVERAGE, ITEMS

    items = read_jsonl(ITEMS)
    coverage = {c["id"]: c["coverage"] for c in read_jsonl(COVERAGE)}
    return {"items": [{"id": i["id"], "text": i["text"], "category": i["category"], "subtype": i["subtype"],
                       "targets": label_targets(i["labels"]),
                       "scored": scored_fields(i["category"], i["targets"]),
                       "coverage": coverage[i["id"]]} for i in items]}


def dry_challenge_b() -> dict[str, Any]:
    """Stand-in for Challenge-B built from Validation items (development data)."""
    items = []
    for n, it in enumerate(read_jsonl(VAL_ITEMS)):
        t = {f: it["targets"][f] for f in FIELDS}
        if t["count"] == "0":
            category, scored = "negative", ("count",)
        elif all(t[f] is not None for f in FIELDS):
            category, scored = "clean", FIELDS
        else:
            category, scored = "targeted", tuple(f for f in FIELDS if t[f] is not None)
            if not scored:
                continue
        items.append({"id": it["id"], "text": it["text"], "category": category, "subtype": f"dry_{category}",
                      "targets": t, "scored": scored, "coverage": "new" if n % 2 else "count/present"})
    return {"items": items}


# ── candidates ───────────────────────────────────────────────────────────────
def c3_predict(seed: int, texts: list[str]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """C3 (one seed) on liver-only texts: target-form and parser-form predictions."""
    import torch
    from safetensors.torch import load_file

    from liversira_ai.nlp.extraction_model import ExtractionModel, encode_item, to_parser_fields
    from liversira_ai.nlp.transformer_models import CHECKPOINTS, load_tokenizer
    from scripts.nlp.transformers.extraction.train import CONFIG_PATH, MODELS_ROOT, as_fields, predict

    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    key = "clinicalbert"
    manifest = json.loads((C3_RUNS / f"seed{seed}" / "run_manifest.json").read_text(encoding="utf-8"))
    weight_file = MODELS_ROOT / key / f"seed{seed}" / "model.safetensors"
    if sha256_file(weight_file) != manifest["weights"]["sha256"]:
        raise SystemExit(f"{weight_file} does not match its run manifest")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if config["precision"] == "bf16" else torch.float16
    checkpoint = CHECKPOINTS[key]
    model = ExtractionModel.from_checkpoint(checkpoint.repo_id, checkpoint.revision)
    model.load_state_dict(load_file(str(weight_file)))
    model.to(device)
    tokenizer = load_tokenizer(key)
    empty = {"count": None, "segments": None, "attenuation": None, "diameter_cm": None, "diameter_spans": []}
    encoded = [encode_item(tokenizer, t, empty, config["max_length"]) for t in texts]
    decoded, _ = predict(model, encoded, texts, config["eval_batch_size"], device, dtype, tokenizer.pad_token_id)
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    target_form = []
    for d in decoded:
        f = as_fields(d)
        target_form.append({**f, "segments": sorted(f["segments"]) if f["segments"] else None})
    return target_form, [to_parser_fields(d) for d in decoded]


def p2_predict(seed: int, texts: list[str]) -> list[float]:
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    from scripts.nlp.transformers.presence.train import CONFIG_PATH, make_loader, predict

    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    folder = P2_WEIGHTS / f"seed{seed}"
    manifest = json.loads((P2_RUNS / f"seed{seed}" / "run_manifest.json").read_text(encoding="utf-8"))
    if sha256_file(folder / "model.safetensors") != manifest["weights"]["sha256"]:
        raise SystemExit(f"{folder} does not match its run manifest")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if config["precision"] == "bf16" else torch.float16
    model = AutoModelForSequenceClassification.from_pretrained(str(folder)).to(device)
    tokenizer = AutoTokenizer.from_pretrained(str(folder))
    loader = make_loader(tokenizer, texts, None, config["eval_batch_size"], config["max_length"], False, seed)
    probabilities, _ = predict(model, loader, device, dtype)
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return probabilities


def p1_predict(texts: list[str]) -> list[bool]:
    import joblib

    threshold = json.loads(P1_CONFIG.read_text(encoding="utf-8"))["threshold"]
    model = joblib.load(P1_MODEL)
    return [bool(p >= threshold) for p in model.predict_proba(texts)[:, 1]]


def parser_presence(text: str) -> bool | None:
    return extract_liver_lesion_features(text)["has_lesion"]


# ── the run ──────────────────────────────────────────────────────────────────
def extraction_runs(texts: dict[str, str], log: Callable[[str], None]) -> dict[str, list[dict[str, dict]]]:
    """Every extraction candidate on every liver-only text: candidate -> runs -> id -> target-form fields."""
    ids = list(texts)
    v11 = {i: parser_targets(extract_liver_lesion_features(texts[i])) for i in ids}
    v12_features = {i: extract_liver_lesion_features_v1_2(texts[i]) for i in ids}
    v12 = {i: parser_targets(v12_features[i]) for i in ids}
    runs: dict[str, list[dict[str, dict]]] = {"C1": [v11], "C2": [v12], "C3": [], "C5": []}
    for seed in SEEDS:
        started = time.time()
        target_form, parser_form = c3_predict(seed, [texts[i] for i in ids])
        runs["C3"].append(dict(zip(ids, target_form)))
        runs["C5"].append({i: parser_targets(hybrid_h(v12_features[i], p)) for i, p in zip(ids, parser_form)})
        log(f"C3 seed {seed}: {len(ids)} texts in {time.time() - started:.0f} s")
    return runs


def score_extraction(cb: list[dict], e3: list[dict], e4: list[dict], runs: dict[str, list[dict]]) -> dict[str, Any]:
    e1_items = [i for i in cb if i["category"] == "targeted"]
    e2_items = [i for i in cb if i["category"] in ("clean", "negative")]

    def units(items: list[dict], field: str) -> list[tuple[str, dict]]:
        return [(i["id"], i["targets"]) for i in items if field in i["scored"]]

    def e3_units(field: str) -> list[tuple[str, dict]]:
        return [(u["id"], u["targets"]) for u in e3 if field not in u["unverifiable"]]

    def table(unit_list: list[tuple[str, dict]], field: str) -> dict[str, Any]:
        return {c: summary([accuracy(unit_list, run, field) for run in runs[c]]) for c in EXTRACTION}

    out: dict[str, Any] = {"fields": {}, "subtypes": [], "coverage": {}, "new_vs_family": {}}
    for field in FIELDS:
        u1, u2, u3 = units(e1_items, field), units(e2_items, field), e3_units(field)
        u4 = [(u["id"], u["targets"]) for u in e4]
        u4_pos = [(u["id"], u["targets"]) for u in e4 if u["targets"]["count"] != "0"]
        e1, e2, e3t = table(u1, field), table(u2, field), table(u3, field)
        paired = {c: [mcnemar(u1, run, runs["C2"][0], field) for run in runs[c]] for c in EXTRACTION if c != "C2"}
        out["fields"][field] = {
            "E1": e1, "E2": e2, "E3": e3t,
            "E2_by_category": {cat: table(units([i for i in e2_items if i["category"] == cat], field), field)
                               for cat in ("clean", "negative") if units([i for i in e2_items if i["category"] == cat], field)},
            "E3_unverifiable": sum(field in u["unverifiable"] for u in e3),
            "E4": table(u4, field), "E4_lesion_positive": table(u4_pos, field),
            "mcnemar_vs_C2_on_E1": paired,
            "decision": decide_field(e1, e2, e3t, paired),
        }
    groups: dict[tuple[str, str], list[dict]] = {}
    for item in cb:
        groups.setdefault((item["category"], item["subtype"]), []).append(item)
    for (category, subtype), members in sorted(groups.items()):
        for field in FIELDS:
            u = units(members, field)
            if u:
                out["subtypes"].append({"category": category, "subtype": subtype, "field": field,
                                        "cells": table(u, field)})
    for field in FIELDS:
        scored = [i for i in cb if field in i["scored"]]
        values = sorted({i["coverage"] for i in scored})
        out["coverage"][field] = {v: table(units([i for i in scored if i["coverage"] == v], field), field)
                                  for v in values}
        out["new_vs_family"][field] = {
            group: table(units([i for i in e1_items if (i["coverage"] == "new") == (group == "new")], field), field)
            for group in ("new", "family")
            if units([i for i in e1_items if (i["coverage"] == "new") == (group == "new")], field)}
    return out


def presence_block(labels: dict[str, bool], runs: dict[str, list[dict[str, bool]]]) -> dict[str, Any]:
    ids = list(labels)
    out = {}
    for cid, cid_runs in runs.items():
        out[cid] = summary([wilson_interval(sum(run[i] == labels[i] for i in ids), len(ids)) for run in cid_runs])
    return out


def parser_presence_block(labels: dict[str, bool], predictions: dict[str, bool | None]) -> dict[str, Any]:
    ids = list(labels)
    answered = [i for i in ids if predictions[i] is not None]
    return {"n": len(ids), "abstained": len(ids) - len(answered),
            "accuracy_abstain_wrong": wilson_interval(sum(predictions[i] == labels[i] for i in ids), len(ids)),
            "accuracy_answered": wilson_interval(sum(predictions[i] == labels[i] for i in answered), len(answered))}


def score_presence(cb: list[dict], real: dict[str, Any], p1_test: dict[str, bool],
                   log: Callable[[str], None]) -> tuple[dict[str, Any], dict[str, Any]]:
    cb_labels = {i["id"]: i["category"] != "negative" for i in cb}
    cb_texts = {i["id"]: i["text"] for i in cb}
    test_labels = {e["id"]: e["label"] for e in real["presence"]}
    test_texts = {e["id"]: e["text"] for e in real["presence"]}
    silver_labels = {u["id"]: u["has_lesion"] for u in real["e4"]}
    silver_texts = {u["id"]: u["full_text"] for u in real["e4"]}
    missing = [i for i in test_labels if i not in p1_test]
    if missing:
        raise SystemExit(f"P1 stored Test predictions lack {len(missing)} studies")

    p1_cb = dict(zip(cb_texts, p1_predict(list(cb_texts.values()))))
    p1_silver = {i: p1_test[i] for i in silver_labels}
    p2: dict[str, list[dict[str, bool]]] = {"cb": [], "test": [], "silver": []}
    probabilities: list[dict[str, float]] = []
    all_texts = {**{("cb", i): t for i, t in cb_texts.items()}, **{("test", i): t for i, t in test_texts.items()}}
    keys = list(all_texts)
    for seed in SEEDS:
        started = time.time()
        probs = dict(zip(keys, p2_predict(seed, [all_texts[k] for k in keys])))
        probabilities.append({f"{k[0]}:{k[1]}": round(p, 8) for k, p in probs.items()})
        p2["cb"].append({i: probs[("cb", i)] >= 0.5 for i in cb_texts})
        p2["test"].append({i: probs[("test", i)] >= 0.5 for i in test_texts})
        p2["silver"].append({i: probs[("test", i)] >= 0.5 for i in silver_labels})
        log(f"P2 seed {seed}: {len(keys)} texts in {time.time() - started:.0f} s")

    cb_block = presence_block(cb_labels, {"P1": [p1_cb], "P2": p2["cb"]})
    test_block = presence_block(test_labels, {"P1": [p1_test], "P2": p2["test"]})
    silver_block = presence_block(silver_labels, {"P1": [p1_silver], "P2": p2["silver"]})
    truth = [True] * len(cb_labels)
    ids = list(cb_labels)
    paired = []
    for run in p2["cb"]:
        result = paired_comparison(truth, [run[i] == cb_labels[i] for i in ids], [p1_cb[i] == cb_labels[i] for i in ids])
        paired.append({k: result[k] for k in ("studies", "first_correct_second_wrong", "second_correct_first_wrong",
                                              "mcnemar_exact_p")})
    by_category = {cat: presence_block({x["id"]: cb_labels[x["id"]] for x in cb if x["category"] == cat},
                                       {"P1": [p1_cb], "P2": p2["cb"]})
                   for cat in ("clean", "negative", "targeted") if any(x["category"] == cat for x in cb)}
    cb_liver = {i: extract_liver_text(t).text for i, t in cb_texts.items()}
    test_liver = {u: extract_liver_text(t).text for u, t in test_texts.items()}
    reference = {
        "challenge_b": parser_presence_block(cb_labels, {i: parser_presence(cb_liver[i]) for i in cb_labels}),
        "test": parser_presence_block(test_labels, {i: parser_presence(test_liver[i]) for i in test_labels}),
        "silver_test_half": parser_presence_block(silver_labels,
                                                  {i: parser_presence(test_liver[i]) for i in silver_labels}),
    }
    result = {"challenge_b": cb_block, "challenge_b_by_category": by_category, "test": test_block,
              "silver_test_half": silver_block, "mcnemar_P2_vs_P1_on_challenge_b": paired,
              "parser_v1_1_reference": reference,
              "decision": decide_presence(cb_block, test_block, paired)}
    saved = {"p1_challenge_b": p1_cb, "p2_probabilities": probabilities}
    return result, saved


def checks(dry: bool) -> dict[str, Any]:
    from scripts.nlp.transformers.extraction.freeze_candidates import FREEZE_PATH, check
    from scripts.nlp.transformers.extraction.validate_challenge_b import FREEZE as CB_FREEZE, check_frozen

    changed = check()
    if changed:
        raise SystemExit(f"candidate freeze: files changed {changed}")
    record: dict[str, Any] = {"candidates_freeze_sha256": sha256_text(FREEZE_PATH),
                              "candidates_freeze_amendment": json.loads(FREEZE_PATH.read_text(encoding="utf-8"))["amendment"]}
    summary_record = json.loads(SILVER_SUMMARY.read_text(encoding="utf-8"))
    silver_hash = hashlib.sha256(SILVER.read_text(encoding="utf-8").encode("utf-8")).hexdigest()
    if silver_hash != summary_record["silver_standard_sha256"]:
        raise SystemExit("silver_standard.jsonl differs from the hash in silver_set_summary.json")
    record["silver_standard_sha256"] = silver_hash
    if not dry:
        problems = check_frozen()
        if problems:
            raise SystemExit(f"Challenge-B: {problems}")
        cb = json.loads(CB_FREEZE.read_text(encoding="utf-8"))
        record["challenge_b_items_sha256"] = cb["items_sha256"]
        record["challenge_b_coverage_sha256"] = cb["coverage"]["sha256"]
    return record


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")


def save_predictions(folder: Path, runs: dict[str, list[dict]], presence_saved: dict[str, Any]) -> None:
    for cid, cid_runs in runs.items():
        labels = [f"seed{s}" for s in SEEDS] if cid in MODEL_BASED else ["single"]
        rows = [{"id": i, "run": label, "predicted": pred} for label, run in zip(labels, cid_runs)
                for i, pred in run.items()]
        write_jsonl(folder / f"extraction_{cid}.jsonl", rows)
    write_jsonl(folder / "presence_P1_challenge_b.jsonl",
                [{"id": i, "prediction": p} for i, p in presence_saved["p1_challenge_b"].items()])
    write_jsonl(folder / "presence_P2_probabilities.jsonl",
                [{"key": k, "seed": s, "probability": p}
                 for s, probs in zip(SEEDS, presence_saved["p2_probabilities"]) for k, p in probs.items()])


def dry_reproduction(runs: dict[str, list[dict]], presence_saved: dict[str, Any], real: dict[str, Any]) -> dict:
    """Dry run only: do the frozen models reproduce their stored Validation predictions?"""
    out: dict[str, Any] = {"C3_val_fields_equal": [], "P2_val_prediction_equal": [], "P2_val_max_abs_diff": []}
    for seed, run in zip(SEEDS, runs["C3"]):
        stored = {r["id"]: r["predicted"] for r in read_jsonl(C3_RUNS / f"seed{seed}" / "val_predictions.jsonl")}
        pairs = [(run[i], stored[i]) for i in stored if i in run]
        same = sum(all(field_correct(f, a[f], b[f]) or (a[f] is None and b[f] is None) for f in FIELDS)
                   for a, b in pairs)
        out["C3_val_fields_equal"].append({"seed": seed, "compared": len(pairs), "all_fields_equal": same})
    for seed, probs in zip(SEEDS, presence_saved["p2_probabilities"]):
        stored = {r["id"]: r for r in read_jsonl(P2_RUNS / f"seed{seed}" / "val_predictions.jsonl")}
        mine = {k.split(":", 1)[1]: p for k, p in probs.items() if k.startswith("test:")}
        common = [i for i in stored if i in mine]
        out["P2_val_prediction_equal"].append(
            {"seed": seed, "compared": len(common),
             "equal": sum((mine[i] >= 0.5) == stored[i]["prediction"] for i in common)})
        out["P2_val_max_abs_diff"].append(max(abs(mine[i] - stored[i]["probability"]) for i in common))
    return out


def run(dry: bool, out_dir: Path, resume: bool) -> None:
    started = time.time()
    script_hash = sha256_text(Path(__file__))
    log_lines: list[str] = []

    def log(message: str) -> None:
        line = f"[{time.time() - started:6.0f} s] {message}"
        log_lines.append(line)
        print(line, flush=True)

    record = checks(dry)
    log("freeze checks passed")
    if not dry:
        if RESULTS_JSON.exists():
            raise SystemExit("the Phase 8 results exist; the run is over")
        if MARKER.exists() and not resume:
            raise SystemExit(f"{MARKER} exists: the Phase 8 run has started. Use --resume-after-crash only if it "
                             f"stopped on an error before writing its results.")
        if resume and not MARKER.exists():
            raise SystemExit("--resume-after-crash needs an existing run_started.json")
        if resume:
            marker = json.loads(MARKER.read_text(encoding="utf-8"))
            marker.setdefault("restarts", []).append({"at": now(), "script_sha256": script_hash,
                                                      "git_commit": git_commit()})
        else:
            marker = {"started_at": now(), "git_commit": git_commit(), "script": Path(__file__).as_posix(),
                      "script_sha256": script_hash, "liver_text_version": LIVER_TEXT_VERSION,
                      "note": "The Phase 8 run started (plan §1, §2). The candidate list is closed. The script may "
                              "be uncommitted at this moment: script_sha256 is its record.", **record}
        MARKER.write_text(json.dumps(marker, indent=2) + "\n", encoding="utf-8")
        log(f"wrote {MARKER}")

    cb = (dry_challenge_b() if dry else load_challenge_b())["items"]
    real = load_real("val" if dry else "test")
    log(f"Challenge-B{' stand-in' if dry else ''}: {len(cb)} items {dict(Counter(i['category'] for i in cb))}; "
        f"E3: {len(real['e3'])} lesion-positive studies; presence: {len(real['presence'])} studies; "
        f"E4: {len(real['e4'])} silver rows")

    texts: dict[str, str] = {}
    liver_changed = liver_empty = 0
    for item in cb:
        liver = extract_liver_text(item["text"]).text
        liver_changed += liver.strip() != item["text"].strip()
        liver_empty += not liver.strip()
        texts[item["id"]] = liver
    for unit in real["e3"] + real["e4"]:
        texts[unit["id"]] = unit["text"]
    runs = extraction_runs(texts, log)
    extraction = score_extraction(cb, real["e3"], real["e4"], runs)
    log("extraction scored")

    if dry:
        p1_test = dict(zip([e["id"] for e in real["presence"]], p1_predict([e["text"] for e in real["presence"]])))
    else:
        stored = read_jsonl(P1_TEST)
        p1_test = {r["id"]: bool(r["prediction"]) for r in stored}
        labels = {e["id"]: e["label"] for e in real["presence"]}
        disagree = sum(r["source_label"] != labels[r["id"]] for r in stored if r["id"] in labels)
        if disagree:
            raise SystemExit(f"P1 stored Test labels differ from the source label on {disagree} studies")
    presence, presence_saved = score_presence(cb, real, p1_test, log)
    log("presence scored")

    result: dict[str, Any] = {
        "schema_version": "1.0",
        "dry_run": dry,
        "finished_at": now(),
        "git_commit": git_commit(),
        "script_sha256": script_hash,
        "liver_text_version": LIVER_TEXT_VERSION,
        "machine": {"python": platform.python_version(), "platform": platform.platform()},
        "inputs": {**record,
                   "challenge_b_items": len(cb),
                   "challenge_b_by_category": dict(Counter(i["category"] for i in cb)),
                   "challenge_b_liver_text_changed": liver_changed,
                   "challenge_b_liver_text_empty": liver_empty,
                   "test_split_studies": real["split_size"],
                   "e3_lesion_positive_studies": len(real["e3"]),
                   "presence_test_studies": len(real["presence"]),
                   "e4_silver_rows": len(real["e4"]),
                   "e4_lesion_positive_rows": sum(u["targets"]["count"] != "0" for u in real["e4"])},
        "names": NAMES,
        "deployable": DEPLOYABLE,
        "extraction": extraction,
        "presence": presence,
        "verdicts": {"extraction": {f: extraction["fields"][f]["decision"]["verdict"] for f in FIELDS},
                     "presence": presence["decision"]["verdict"]},
        "log": log_lines,
    }
    if dry:
        result["reproduction"] = dry_reproduction(runs, presence_saved, real)
    out_dir.mkdir(parents=True, exist_ok=True)
    predictions = out_dir / "predictions" if dry else PREDICTIONS
    save_predictions(predictions, runs, presence_saved)
    json_path, md_path = (out_dir / "phase8_results.json", out_dir / "phase8_results.md") if dry \
        else (RESULTS_JSON, RESULTS_MD)
    json_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    md_path.write_text(render(result), encoding="utf-8")
    log(f"wrote {json_path} and {md_path}")
    print(json.dumps(result["verdicts"], indent=2))


# ── report ───────────────────────────────────────────────────────────────────
def cell(s: dict[str, Any], digits: int = 3) -> str:
    runs = s["runs"]
    if s["n"] == 0:
        return "—"
    if len(runs) == 1:
        r = runs[0]
        return f"{r['estimate']:.{digits}f} [{r['ci_low']:.{digits}f}, {r['ci_high']:.{digits}f}]"
    return f"{s['mean']:.{digits}f} ± {s['sd']:.{digits}f}"


def render(result: dict[str, Any]) -> str:
    ex, pr, inp = result["extraction"], result["presence"], result["inputs"]
    title = "Phase 8 dry run (development data only)" if result["dry_run"] else "Phase 8 results"
    lines = [
        f"# {title}",
        "",
        "The single final evaluation registered in `docs/nlp/phase8_analysis_plan.md` (Amendments 1–9). "
        "Every reference here is built by code or by LLMs (Amendment 5): accuracy against these references is not "
        "clinical accuracy. No person read any report or Challenge-B item.",
        "",
        f"- Run finished {result['finished_at']}, commit `{(result['git_commit'] or '')[:7]}`, script sha256 "
        f"`{result['script_sha256'][:12]}…`. Candidate freeze amendment {inp['candidates_freeze_amendment']}.",
        f"- Challenge-B: {inp['challenge_b_items']} items ({', '.join(f'{k} {v}' for k, v in inp['challenge_b_by_category'].items())}). "
        f"The liver-only filter changed the text of {inp['challenge_b_liver_text_changed']} items and emptied "
        f"{inp['challenge_b_liver_text_empty']}.",
        f"- E3: {inp['e3_lesion_positive_studies']} lesion-positive Test studies. Presence: {inp['presence_test_studies']} "
        f"Test studies. E4: {inp['e4_silver_rows']} silver Test rows ({inp['e4_lesion_positive_rows']} lesion-positive).",
        "",
        "Cells: accuracy [Wilson 95% interval] for single-run candidates (C1, C2, P1); mean ± SD over seeds "
        "13 / 42 / 87 for model-based candidates (C3, C5, P2). Per-seed values and intervals are in the JSON.",
        "",
        "## Verdicts (§6, §8)",
        "",
        "| Field | Verdict | Reason |",
        "|---|---|---|",
    ]
    for field in FIELDS:
        d = ex["fields"][field]["decision"]
        lines.append(f"| {field} | **{d['verdict']}** | {d['reason']} |")
    d = pr["decision"]
    lines += [f"| presence | **{d['verdict']}** | {d['reason']} |", ""]

    for set_name, title_text in (("E1", "E1: Challenge-B targeted items (primary)"),
                                 ("E2", "E2: Challenge-B clean and negative items (control, ≥ 0.98)"),
                                 ("E3", "E3: Test, lesion-positive, verifiable fields"),
                                 ("E4", "E4: silver set, Test half (descriptive)")):
        lines += [f"## {title_text}", "", "| Field | n | " + " | ".join(f"{c} {NAMES[c]}" for c in EXTRACTION) + " |",
                  "|---|---|" + "---|" * len(EXTRACTION)]
        for field in FIELDS:
            row = ex["fields"][field][set_name]
            extra = f" (unverifiable {ex['fields'][field]['E3_unverifiable']})" if set_name == "E3" else ""
            lines.append(f"| {field} | {row['C1']['n']}{extra} | " + " | ".join(cell(row[c]) for c in EXTRACTION) + " |")
        lines.append("")

    lines += ["## Eligibility and paired tests", "",
              "Eligible = control (E2 ≥ 0.98, every seed), clean data (E3 ≥ C1's E3 − 0.01, every seed), deployable. "
              "McNemar: exact, on the E1 items of the field, candidate vs C2, one p per seed.", "",
              "| Field | Candidate | Control | Clean data | Deployable | Eligible | E1 mean | McNemar p vs C2 |",
              "|---|---|---|---|---|---|---|---|"]
    for field in FIELDS:
        d = ex["fields"][field]["decision"]
        for c in EXTRACTION:
            e = d["eligibility"][c]
            ps = ex["fields"][field]["mcnemar_vs_C2_on_E1"].get(c)
            p_text = "—" if ps is None else ", ".join("—" if p["mcnemar_exact_p"] is None else f"{p['mcnemar_exact_p']:.3g}"
                                                      for p in ps)
            mean = d["e1_mean"][c]
            lines.append(f"| {field} | {c} | {'yes' if e['control'] else 'no'} | {'yes' if e['clean_data'] else 'no'} | "
                         f"{'yes' if e['deployable'] else 'no'} | {'**yes**' if e['eligible'] else 'no'} | "
                         f"{'—' if mean is None else f'{mean:.3f}'} | {p_text} |")
    lines.append("")

    lines += ["## Presence (§8)", "", "| Set | n | P1 TF-IDF + LR | P2 ClinicalBERT |", "|---|---|---|---|"]
    for key, name in (("challenge_b", "Challenge-B (all items)"), ("test", "Test (source label)"),
                      ("silver_test_half", "Silver set, Test half (descriptive)")):
        lines.append(f"| {name} | {pr[key]['P1']['n']} | {cell(pr[key]['P1'])} | {cell(pr[key]['P2'])} |")
    for cat, block in pr["challenge_b_by_category"].items():
        lines.append(f"| Challenge-B {cat} | {block['P1']['n']} | {cell(block['P1'])} | {cell(block['P2'])} |")
    ps = ", ".join(f"{p['mcnemar_exact_p']:.3g}" for p in pr["mcnemar_P2_vs_P1_on_challenge_b"])
    lines += ["", f"McNemar P2 vs P1 on Challenge-B, per seed: p = {ps}. Conditions: "
              + ", ".join(f"{k} {'yes' if v else 'no'}" for k, v in pr["decision"]["conditions"].items()) + ".", "",
              "Parser v1.1 presence, for reference (it abstains on reports that never mention a lesion):", "",
              "| Set | n | Abstained | Accuracy (abstention wrong) | Accuracy on answered |", "|---|---|---|---|---|"]
    for key, block in pr["parser_v1_1_reference"].items():
        a, b = block["accuracy_abstain_wrong"], block["accuracy_answered"]
        lines.append(f"| {key} | {block['n']} | {block['abstained']} | {a['estimate']:.3f} | "
                     f"{'—' if b['estimate'] is None else format(b['estimate'], '.3f')} |")
    lines.append("")

    lines += ["## Challenge-B by category × subtype", "",
              "| Category | Subtype | Field | n | " + " | ".join(EXTRACTION) + " |",
              "|---|---|---|---|" + "---|" * len(EXTRACTION)]
    for row in ex["subtypes"]:
        lines.append(f"| {row['category']} | {row['subtype']} | {row['field']} | {row['cells']['C1']['n']} | "
                     + " | ".join(cell(row["cells"][c], 2) for c in EXTRACTION) + " |")
    lines += ["", "## Coverage: `new` vs Train-aug family (E1, descriptive)", "",
              "Coverage mostly reflects the wording of an item's count (Amendment 9, result note), so this comparison "
              "is weak and says nothing about the field a subtype is named after.", "",
              "| Field | Group | n | " + " | ".join(EXTRACTION) + " |", "|---|---|---|" + "---|" * len(EXTRACTION)]
    for field, groups in ex["new_vs_family"].items():
        for group, cells in groups.items():
            lines.append(f"| {field} | {group} | {cells['C1']['n']} | " + " | ".join(cell(cells[c]) for c in EXTRACTION) + " |")
    lines += ["", "Per coverage value (every family id and `new`, all scored Challenge-B items) and abstention counts "
              "per run are in the JSON.", "",
              "## Abstention (E1, items where a value is stated but the candidate gives none)", "",
              "| Field | " + " | ".join(EXTRACTION) + " |", "|---|" + "---|" * len(EXTRACTION)]
    for field in FIELDS:
        row = ex["fields"][field]["E1"]
        lines.append(f"| {field} | " + " | ".join(
            "/".join(str(r["abstained"]) for r in row[c]["runs"]) + f" of {row[c]['n']}" for c in EXTRACTION) + " |")
    lines += ["", "## Limits", "",
              "- No person read any report or Challenge-B item. Challenge-B was written by one model family "
              "(Gemini Flash-Lite) and kept only where a blind reader from another family agreed on the tested fields; "
              "the silver set is LLM-annotated and LLM-adjudicated (Amendment 5).",
              "- E4 and the coverage comparison are descriptive and decide nothing.", ""]
    if result.get("reproduction"):
        lines += ["## Dry run: reproduction of stored Validation predictions", "", "```",
                  json.dumps(result["reproduction"], indent=2), "```", ""]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--run", action="store_true", help="the single Phase 8 run")
    mode.add_argument("--dry-run", action="store_true", help="development data only; writes to --out")
    parser.add_argument("--out", type=Path, help="output folder for --dry-run")
    parser.add_argument("--resume-after-crash", action="store_true")
    args = parser.parse_args()
    if args.dry_run and not args.out:
        parser.error("--dry-run needs --out")
    if args.dry_run and args.out.resolve() == OUT.resolve():
        parser.error("--dry-run must not write to results/nlp/phase8")
    try:
        run(args.dry_run, args.out if args.dry_run else OUT, args.resume_after_crash)
    except SystemExit:
        raise
    except Exception as exc:
        if args.run and MARKER.exists():
            # Exception type and code location only: a message could quote an id or text.
            frames = traceback.extract_tb(exc.__traceback__)
            where = [f"{Path(f.filename).name}:{f.lineno} {f.name}" for f in frames[-3:]]
            marker = json.loads(MARKER.read_text(encoding="utf-8"))
            marker.setdefault("crashes", []).append({"at": now(), "error": type(exc).__name__, "where": where})
            MARKER.write_text(json.dumps(marker, indent=2) + "\n", encoding="utf-8")
        raise


if __name__ == "__main__":
    sys.exit(main())
