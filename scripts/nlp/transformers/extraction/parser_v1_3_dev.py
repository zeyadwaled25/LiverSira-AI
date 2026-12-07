"""Parser v1.3 vs v1.2 on development data: where the two differ, and which one is right.

Reads Train-aug (extraction_train_v1, extraction_train_lesion_v1), Validation
(extraction_val_v1, as a no-regression guard only) and Challenge-A v1-v3 (a
diagnostic set, already read). Challenge-B and Test are not read.

Every report is read as liver-only text (the frozen liver-text filter, as
C3 was trained on and as the pipeline gives the parser): the system works on
the liver only. The files are not changed.

On real reports, fields the source cannot confirm in the text
(``unverifiable_fields``, Amendment 3) are not scored. A report seen in both
Train-aug files is scored once.

Writes results/nlp/parser_v1_3/dev_comparison.{md,json}.
"""

import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from liversira_ai.nlp import parser_v1_2, parser_v1_3
from liversira_ai.nlp.baseline import extract_liver_lesion_features
from liversira_ai.nlp.extraction_targets import unverifiable_fields
from liversira_ai.nlp.liver_text import extract_liver_text
from scripts.nlp.transformers.extraction import evaluate_parser as ev

EXTRACTION = Path("data/processed/nlp/extraction")
CHALLENGE = Path("data/processed/nlp/challenge")
OUT = Path("results/nlp/parser_v1_3")
SETS = {
    "train_aug": [EXTRACTION / "extraction_train_v1.jsonl", EXTRACTION / "extraction_train_lesion_v1.jsonl"],
    "validation": [EXTRACTION / "extraction_val_v1.jsonl"],
    "challenge_a": [CHALLENGE / f"extraction_challenge_{v}.jsonl" for v in ("v1", "v2_liver", "v3")],
}
FIELDS = ("lesion_count", "location_segments", "derived_max_diameter_cm", "attenuation")
TARGET_TO_FIELD = {"count": "lesion_count", "segments": "location_segments",
                   "diameter_cm": "derived_max_diameter_cm", "attenuation": "attenuation"}


def liver_only(record: dict[str, Any]) -> dict[str, Any]:
    """The record with its text reduced to liver-only text."""
    return {**record, "text": extract_liver_text(record["text"]).text}


def expected(record: dict[str, Any]) -> dict[str, Any]:
    if "expected" in record:  # Challenge-A: parser field names already
        return {f: record["expected"].get(f) for f in FIELDS}
    t = record["targets"]
    count = t["count"]
    return {"lesion_count": None if count is None else (count if count == "10+" else int(count)),
            "location_segments": t["segments"], "derived_max_diameter_cm": t["diameter_cm"],
            "attenuation": t["attenuation"]}


def scored_fields(record: dict[str, Any]) -> list[str]:
    if "targets" not in record or isinstance(record["targets"], list):  # Challenge-A: every field is verified
        return list(FIELDS)
    skip = {TARGET_TO_FIELD[f] for f in unverifiable_fields(record)}  # real reports and their OCR copies
    return [f for f in FIELDS if f not in skip]


def outcome(field: str, exp: Any, pred: Any) -> str:
    if field == "lesion_count" and isinstance(pred, int) and pred >= 10 and exp == "10+":
        pred = "10+"
    return ev.outcome(field, exp, pred)


def compare() -> dict[str, Any]:
    result: dict[str, Any] = {}
    for set_name, paths in SETS.items():
        seen: set[str] = set()
        totals: dict[str, Counter] = defaultdict(Counter)
        changed: dict[str, Counter] = defaultdict(Counter)
        examples: list[dict[str, Any]] = []
        for path in paths:
            for line in path.open(encoding="utf-8"):
                record = liver_only(json.loads(line))
                key = record.get("challenge_id") or record["id"]
                if key in seen:
                    continue
                seen.add(key)
                exp = expected(record)
                old = extract_liver_lesion_features(record["text"], parse=parser_v1_2.parse_liver_report)
                new = extract_liver_lesion_features(record["text"], parse=parser_v1_3.parse_liver_report)
                family = f"{record.get('category')}/{record.get('subtype')}"
                for field in scored_fields(record):
                    before, after = outcome(field, exp[field], old.get(field)), outcome(field, exp[field], new.get(field))
                    totals[field][f"v1_2_{before}"] += 1
                    totals[field][f"v1_3_{after}"] += 1
                    if old.get(field) != new.get(field):
                        kind = ("fixed" if after == "correct" else "both_wrong") if before != "correct" else "broken"
                        changed[field][kind] += 1
                        changed[f"{field}|{family}"][kind] += 1
                        if kind != "fixed" and len(examples) < 20:
                            examples.append({"id": key, "family": family, "field": field, "expected": exp[field],
                                             "v1_2": old.get(field), "v1_3": new.get(field)})  # no report text: it stays local
        result[set_name] = {"items": len(seen), "totals": totals, "changed": changed, "examples": examples}
    return result


def accuracy(c: Counter, version: str) -> str:
    n = c[f"{version}_correct"] + c[f"{version}_wrong"] + c[f"{version}_abstained"]
    return f"{c[f'{version}_correct'] / n:.3f}" if n else "–"


def write(result: dict[str, Any]) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "dev_comparison.json").write_text(json.dumps(result, indent=1, default=dict), encoding="utf-8")
    lines = ["# Parser v1.3 vs v1.2 on development data", "",
             "Written by `scripts/nlp/transformers/extraction/parser_v1_3_dev.py`. Challenge-B and Test not read. "
             "Validation is a no-regression guard; no rule was written from it.", ""]
    for set_name, r in result.items():
        lines += [f"## {set_name} ({r['items']} items)", "",
                  "| Field | v1.2 | v1.3 | fixed | broken | changed, both wrong |", "|---|---|---|---|---|---|"]
        for field in FIELDS:
            c, ch = r["totals"][field], r["changed"][field]
            lines.append(f"| {field} | {accuracy(c, 'v1_2')} | {accuracy(c, 'v1_3')} | {ch['fixed']} | "
                         f"{ch['broken']} | {ch['both_wrong']} |")
        families = sorted(k for k in r["changed"] if "|" in k)
        if families:
            lines += ["", "Changed by family:", ""]
            lines += [f"- `{k}`: " + ", ".join(f"{kind} {n}" for kind, n in sorted(r["changed"][k].items()))
                      for k in families]
        lines.append("")
    (OUT / "dev_comparison.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    write(compare())
    print((OUT / "dev_comparison.md").read_text(encoding="utf-8"))
