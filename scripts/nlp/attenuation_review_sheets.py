"""Review sheets for the attenuation labeling rule (docs/nlp/attenuation_labeling_rule.md).

Writes two CSV files to data/processed/nlp/review/ (git-ignored: report text stays local):

- attenuation_iso_challenge_b.csv: the Challenge-B ``attenuation_iso_phrases``
  items whose attenuation label is empty ("unstated"). The script copies them for
  a person to read; it runs no parser or model on them, and nothing here was
  written from their text. Challenge-B stays out of development.
- attenuation_conflicts_train.csv: Train-aug real reports (and their OCR copies)
  where parser v1.3 reads an attenuation from the text that differs from the label.

Prints counts only.
"""

import csv
import json
from pathlib import Path

from liversira_ai.nlp import parser_v1_3
from liversira_ai.nlp.baseline import extract_liver_lesion_features
from scripts.nlp.transformers.extraction.parser_v1_3_dev import SETS, expected, scored_fields

CHALLENGE_B = Path("data/processed/nlp/challenge/challenge_b/challenge_b_items.jsonl")
OUT = Path("data/processed/nlp/review")
REVIEW_COLUMNS = ["reviewer", "phrase_in_text", "label_by_rule", "decision", "notes"]


def challenge_b_rows() -> list[dict[str, str]]:
    rows = []
    for line in CHALLENGE_B.open(encoding="utf-8"):
        item = json.loads(line)
        if item["subtype"] == "attenuation_iso_phrases" and item["labels"]["attenuation"] is None:
            rows.append({"id": item["id"], "current_label": "unstated", "text": item["text"]})
    return rows


def train_conflict_rows() -> list[dict[str, str]]:
    rows, seen = [], set()
    for path in SETS["train_aug"]:
        for line in path.open(encoding="utf-8"):
            record = json.loads(line)
            if record["id"] in seen or record.get("subtype") != "real":
                continue
            seen.add(record["id"])
            label = expected(record)["attenuation"]
            if "attenuation" not in scored_fields(record) or label is None:
                continue
            read = extract_liver_lesion_features(record["text"], parse=parser_v1_3.parse_liver_report)["attenuation"]
            if read is None or read == label:
                continue
            parsed = parser_v1_3.parse_liver_report(record["text"], include_broad_attenuation_fallback=True)
            span = next((e.text for e in parsed.evidence if e.target_field.endswith(".attenuation")), "")
            rows.append({"id": record["id"], "current_label": label, "parser_v1_3": read,
                         "parser_evidence": span, "text": record["text"]})
    return rows


def write(name: str, rows: list[dict[str, str]]) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    columns = list(rows[0]) + REVIEW_COLUMNS if rows else ["id"]
    with (OUT / name).open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, columns)
        writer.writeheader()
        writer.writerows({**r, **dict.fromkeys(REVIEW_COLUMNS, "")} for r in rows)
    print(f"{OUT / name}: {len(rows)} rows")


if __name__ == "__main__":
    write("attenuation_iso_challenge_b.csv", challenge_b_rows())
    write("attenuation_conflicts_train.csv", train_conflict_rows())
