"""Development check of the count zero rule (``candidates_v2.hybrid_h3_zero``).

Four candidates, side by side:

- H3: the baseline, unchanged (an empty count goes to C3, except "unquantified").
- H3+Z+C3: not_mentioned and P1 says no lesion -> 0; P1 says lesion -> C3.
- H3+Z: as above, but P1 says lesion -> empty.
- H3+Z safe: as H3+Z, and a report whose liver is not described -> empty, flagged.

Sets: Validation and Challenge-A (stored C3 seed-42 predictions), Train-aug
(no C3 predictions: C3 was trained on Train, so its column is left out), and the
Challenge-A presence items the parser reads as not_mentioned. P1 was fit on
Train + Validation, and every set here is built from those reports, so P1 is
favoured throughout. Every report is read as liver-only text (P1 too). Challenge-B and Test are not read.

Writes results/nlp/candidates_v2/zero_rule_dev.{md,json}.
"""

import json
from collections import Counter, defaultdict
from typing import Any

import joblib

from liversira_ai.nlp.candidates_v2 import hybrid_h3, hybrid_h3_zero, parser_v1_3_features
from scripts.nlp.transformers.extraction.candidates_v2_dev import DATA, EXTRACTION_SETS, OUT, P1_MODEL, c3_fields
from scripts.nlp.transformers.extraction.parser_v1_3_dev import SETS, expected, liver_only, outcome, scored_fields

CANDIDATES = {
    "H3": lambda f, c3, p1: {**hybrid_h3(f, c3), "count_reason": f.get("count_reason")},
    "H3+Z+C3": lambda f, c3, p1: hybrid_h3_zero(f, c3, p1, use_c3=True, need_liver=False),
    "H3+Z": lambda f, c3, p1: hybrid_h3_zero(f, c3, p1, use_c3=False, need_liver=False),
    "H3+Z safe": lambda f, c3, p1: hybrid_h3_zero(f, c3, p1, use_c3=False, need_liver=True),
}


def tally(c: Counter, exp: Any, out: dict[str, Any]) -> None:
    pred = out["lesion_count"]
    c[outcome("lesion_count", exp, pred)] += 1
    if pred is None:
        c[f"empty:{out.get('count_reason')}"] += 1
    if pred == 0 and out.get("count_reason") == "not_mentioned_p1_absent":
        c["zero_rule"] += 1
        c["zero_rule_right" if exp == 0 else "zero_rule_wrong"] += 1


def extraction(p1) -> dict[str, Any]:
    result: dict[str, Any] = {}
    sets = {name: ([path], c3) for name, (path, c3) in EXTRACTION_SETS.items()}
    sets["train_aug"] = (SETS["train_aug"], None)
    for set_name, (paths, c3_path) in sets.items():
        c3 = {}
        if c3_path:
            for line in c3_path.open(encoding="utf-8"):
                p = json.loads(line)
                c3[p.get("challenge_id") or p["id"]] = c3_fields(p)
        records, seen = [], set()
        for path in paths:
            for line in path.open(encoding="utf-8"):
                r = liver_only(json.loads(line))
                key = r.get("challenge_id") or r["id"]
                if key in seen or (c3_path and key not in c3) or "lesion_count" not in scored_fields(r):
                    continue
                seen.add(key)
                records.append((key, r))
        present = p1.predict_proba([r["text"] for _, r in records])[:, 1] >= 0.5
        counts: dict[str, Counter] = defaultdict(Counter)
        for (key, r), p1_present in zip(records, present):
            features = parser_v1_3_features(r["text"])
            exp = expected(r)["lesion_count"]
            for name, run in CANDIDATES.items():
                if c3_path is None and name in ("H3", "H3+Z+C3"):
                    continue
                tally(counts[name], exp, run(features, c3.get(key, {}), bool(p1_present)))
        result[set_name] = {"items": len(records), "counts": counts}
    return result


def presence_items(p1) -> dict[str, Any]:
    """Challenge-A presence items read as not_mentioned. The right count: 0 where the
    report has no liver lesion; unknown (empty is right, 0 is wrong) for liver_removed,
    whose base report had a liver lesion."""
    items = [liver_only(json.loads(line)) for line in (DATA / "challenge/presence_challenge_v1.jsonl").open(encoding="utf-8")]
    items = [i for i in items if i["scored"]]
    present = p1.predict_proba([i["text"] for i in items])[:, 1] >= 0.5
    counts: dict[str, Counter] = defaultdict(Counter)
    for item, p1_present in zip(items, present):
        features = parser_v1_3_features(item["text"])
        if features["presence_reason"] != "not_mentioned":
            continue
        unknown = item["category"] == "liver_removed"
        for name, run in CANDIDATES.items():
            if name in ("H3", "H3+Z+C3"):
                continue  # no C3 predictions on these items
            out = run(features, {}, bool(p1_present))
            c = counts[f"{name}|{item['category']}"]
            c["items"] += 1
            pred = out["lesion_count"]
            if pred is None:
                c["empty_right" if unknown else "empty"] += 1
                c[f"empty:{out['count_reason']}"] += 1
            elif pred == 0:
                c["zero_wrong" if unknown else "zero_right"] += 1
            if not unknown and item["label"]:
                c["not_expected_lesion_item"] += 1  # none are: every not_mentioned item has label False
    return counts


def write(ext: dict[str, Any], pres: dict[str, Any]) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "zero_rule_dev.json").write_text(json.dumps({"extraction": ext, "presence_not_mentioned": pres},
                                                       indent=1, default=dict), encoding="utf-8")
    lines = ["# Count zero rule: development check", "",
             "Written by `scripts/nlp/transformers/extraction/zero_rule_dev.py`. Development data only; "
             "Challenge-B and Test not read. P1 was fit on Train + Validation, so every P1 number here is favoured.", "",
             "Accuracy counts an empty count as not correct (Phase 8 rule). Zero rule: counts the rule set to 0.", ""]
    for set_name, r in ext.items():
        lines += [f"## {set_name} ({r['items']} items)", "",
                  "| Candidate | accuracy | coverage | accuracy on answered | zero rule: right / wrong | empty (reason) |",
                  "|---|---|---|---|---|---|"]
        for name, c in r["counts"].items():
            n = c["correct"] + c["wrong"] + c["abstained"]
            answered = c["correct"] + c["wrong"]
            empties = ", ".join(f"{k[6:]} {v}" for k, v in sorted(c.items()) if k.startswith("empty:")) or "-"
            lines.append(f"| {name} | {c['correct'] / n:.3f} | {answered / n:.3f} | "
                         f"{c['correct'] / answered if answered else 0:.3f} | "
                         f"{c['zero_rule_right']} / {c['zero_rule_wrong']} | {empties} |")
        lines.append("")
    lines += ["## Challenge-A presence items read as not_mentioned", "",
              "liver_removed: the base report had a liver lesion, so the right answer is unknown (empty).", "",
              "| Candidate | Subtype | items | zero, right | zero, wrong | empty | empty, right (unknown) |",
              "|---|---|---|---|---|---|---|"]
    for key in sorted(pres):
        name, subtype = key.split("|")
        c = pres[key]
        lines.append(f"| {name} | {subtype} | {c['items']} | {c['zero_right']} | {c['zero_wrong']} | "
                     f"{c['empty']} | {c['empty_right']} |")
    (OUT / "zero_rule_dev.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    model = joblib.load(P1_MODEL)
    write(extraction(model), presence_items(model))
    print((OUT / "zero_rule_dev.md").read_text(encoding="utf-8"))
