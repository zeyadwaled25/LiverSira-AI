"""Development check of the post-Phase-8 candidates (``liversira_ai.nlp.candidates_v2``).

Not a registered evaluation: it reads only data already read in development.
Challenge-B and Test are not read.

- Extraction: H (parser v1.2), H (parser v1.3) and H3 (parser v1.3) on Validation
  and Challenge-A, with the stored C3 seed-42 predictions (no model is run).
  Two scores per field: accuracy as in Phase 8, and accuracy on answered items
  with coverage, where a value parser v1.3 borrowed from another lesion counts
  as unanswered.
- Presence: P1 vs parser-first on Challenge-A presence (built from Validation
  reports, which P1 was trained on: P1 is favoured here).
- Descriptive: how often the liver text is longer than C3's 512 tokens, and how
  often the liver-text filter drops a lesion statement that names a segment
  (Train and Validation reports only).

Writes results/nlp/candidates_v2/dev_check.{md,json}.
"""

import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Callable

from liversira_ai.nlp import parser_v1_3
from liversira_ai.nlp.baseline import extract_liver_lesion_features, extract_liver_lesion_features_v1_2
from liversira_ai.nlp.candidates_v2 import hybrid_h3, parser_v1_3_features, presence_parser_first
from liversira_ai.nlp.extraction_model import Decoded, to_parser_fields
from liversira_ai.nlp.hybrid import FIELDS, hybrid_h
from liversira_ai.nlp.liver_text import extract_liver_text
from scripts.nlp.transformers.extraction.parser_v1_3_dev import expected, liver_only, outcome, scored_fields

DATA = Path("data/processed/nlp")
C3_RUN = Path("results/nlp/transformers/extraction/runs/clinicalbert/seed42")
C3_MODEL = Path("models/transformers/extraction/clinicalbert/seed42")
P1_MODEL = Path("results/nlp/final_test/learned_presence_word_logreg_final.joblib")
OUT = Path("results/nlp/candidates_v2")
EXTRACTION_SETS = {
    "validation": (DATA / "extraction/extraction_val_v1.jsonl", C3_RUN / "val_predictions.jsonl"),
    "challenge_a_v1": (DATA / "challenge/extraction_challenge_v1.jsonl", C3_RUN / "challenge_v1_distractor_predictions.jsonl"),
    "challenge_a_v2": (DATA / "challenge/extraction_challenge_v2_liver.jsonl", C3_RUN / "challenge_v2_liver_predictions.jsonl"),
    "challenge_a_v3": (DATA / "challenge/extraction_challenge_v3.jsonl", C3_RUN / "challenge_v3_predictions.jsonl"),
}
WATCH = ("count/unquantified", "order/ascending")  # Challenge-A subtypes the candidates target


def c3_fields(prediction: dict[str, Any]) -> dict[str, Any]:
    p = prediction["predicted"]
    if "lesion_count" in p:  # Challenge-A runs store parser field names
        return p
    return to_parser_fields(Decoded(p["count"], p["segments"], p["attenuation"], p["diameter_cm"], [], {}))


SYSTEMS: dict[str, Callable[[str, dict[str, Any]], dict[str, Any]]] = {
    "H v1.2": lambda text, c3: hybrid_h(extract_liver_lesion_features_v1_2(text), c3),
    "H v1.3": lambda text, c3: {**hybrid_h(f := parser_v1_3_features(text), c3), "borrowed_fields": f["borrowed_fields"]},
    "H3 v1.3": lambda text, c3: hybrid_h3(parser_v1_3_features(text), c3),
}


def extraction() -> dict[str, Any]:
    result: dict[str, Any] = {}
    for set_name, (items_path, c3_path) in EXTRACTION_SETS.items():
        c3 = {}
        for line in c3_path.open(encoding="utf-8"):
            p = json.loads(line)
            c3[p.get("challenge_id") or p["id"]] = c3_fields(p)
        tallies: dict[str, dict[str, Counter]] = {s: defaultdict(Counter) for s in SYSTEMS}
        n = 0
        for line in items_path.open(encoding="utf-8"):
            record = liver_only(json.loads(line))  # the system works on liver-only text
            key = record.get("challenge_id") or record["id"]
            if key not in c3:
                continue
            n += 1
            exp = expected(record)
            family = f"{record.get('category')}/{record.get('subtype')}"
            for system, run in SYSTEMS.items():
                out = run(record["text"], c3[key])
                borrowed = set(out.get("borrowed_fields", []))
                for field in scored_fields(record):
                    o = outcome(field, exp[field], out.get(field))
                    answered = "abstained" if field in borrowed else o
                    for group in (field, f"{field}|{family}"):
                        tallies[system][group][o] += 1
                        tallies[system][group][f"sel_{answered}"] += 1
        result[set_name] = {"items": n, "tallies": tallies}
    return result


def presence() -> dict[str, Any]:
    import joblib

    model = joblib.load(P1_MODEL)
    items = [liver_only(json.loads(line)) for line in (DATA / "challenge/presence_challenge_v1.jsonl").open(encoding="utf-8")]
    items = [i for i in items if i["scored"]]
    probs = model.predict_proba([i["text"] for i in items])[:, 1]
    tally: dict[str, Counter] = defaultdict(Counter)
    for item, prob in zip(items, probs):
        parsed = parser_v1_3.parse_liver_report(item["text"]).presence
        for system, value in (("P1", prob >= 0.5), ("parser v1.3 (answered only)", parsed),
                              ("parser-first", presence_parser_first(parsed, float(prob)))):
            for group in ("all", item["category"]):
                if value is None:
                    tally[f"{system}|{group}"]["unanswered"] += 1
                else:
                    tally[f"{system}|{group}"]["correct" if value == item["label"] else "wrong"] += 1
    return {"items": len(items), "tally": tally}


def descriptive() -> dict[str, Any]:
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(str(C3_MODEL))
    splits = {r["id"]: r["split"] for r in csv.DictReader((DATA / "dataset_splits.csv").open(encoding="utf-8"))}
    segment_lesion = re.compile(r"\bsegments?\s+[1-8IV]", re.I)
    lesion = re.compile(r"\b(?:lesions?|mass(?:es)?|nodules?|tumou?rs?|metastas[ie]s|cysts?)\b", re.I)
    counts: Counter = Counter()
    examples: list[str] = []
    for row in csv.DictReader((DATA / "liver_nlp_clean.csv").open(encoding="utf-8-sig")):
        split = splits.get(row["BDMAP ID"])
        if split not in ("train", "val"):
            continue
        text = row["narrative_clean"] or ""
        liver = extract_liver_text(text)
        counts[f"{split}_reports"] += 1
        if len(tokenizer(liver.text)["input_ids"]) > 512:
            counts[f"{split}_over_512_tokens"] += 1
        dropped, cursor = [], 0
        for start, end in liver.spans:
            dropped.append(text[cursor:start])
            cursor = end
        dropped.append(text[cursor:])
        missed = [d for d in dropped if lesion.search(d) and segment_lesion.search(d)]
        if missed:
            counts[f"{split}_filter_dropped_segment_lesion"] += 1
            if len(examples) < 5:
                examples.append(missed[0].strip()[:300])
    return {"counts": counts, "examples": examples}


def rate(c: Counter, prefix: str = "") -> tuple[str, str]:
    correct, wrong, abstained = c[f"{prefix}correct"], c[f"{prefix}wrong"], c[f"{prefix}abstained"]
    n = correct + wrong + abstained
    if not n:
        return "–", "–"
    answered = correct + wrong
    return (f"{correct / answered:.3f}" if answered else "–"), f"{answered / n:.3f}"


def write(ext: dict[str, Any], pres: dict[str, Any], desc: dict[str, Any]) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "dev_check.json").write_text(json.dumps({"extraction": ext, "presence": pres, "descriptive": desc},
                                                   indent=1, default=dict), encoding="utf-8")
    lines = ["# Post-Phase-8 candidates: development check", "",
             "Written by `scripts/nlp/transformers/extraction/candidates_v2_dev.py`. Development data only; "
             "Challenge-B and Test not read. Not a registered evaluation.", "",
             "Each cell: accuracy (Phase 8 rule) · accuracy on answered / coverage (a borrowed value is unanswered).", ""]
    for set_name, r in ext.items():
        lines += [f"## Extraction, {set_name} ({r['items']} items)", "",
                  "| System | " + " | ".join(FIELDS) + " |", "|---|" + "---|" * len(FIELDS)]
        for system, t in r["tallies"].items():
            cells = []
            for field in FIELDS:
                acc = t[field]["correct"] / max(1, sum(t[field][k] for k in ("correct", "wrong", "abstained")))
                sel, cov = rate(t[field], "sel_")
                cells.append(f"{acc:.3f} · {sel} / {cov}")
            lines.append(f"| {system} | " + " | ".join(cells) + " |")
        watched = sorted({k.split("|")[1] for t in r["tallies"].values() for k in t if "|" in k and k.split("|")[1] in WATCH})
        for family in watched:
            lines += ["", f"`{family}`:", ""]
            for system, t in r["tallies"].items():
                cells = [f"{field} {t[f'{field}|{family}']['correct']}/{sum(t[f'{field}|{family}'][k] for k in ('correct', 'wrong', 'abstained'))}"
                         f" (wrong {t[f'{field}|{family}']['wrong']})" for field in FIELDS if t.get(f"{field}|{family}")]
                lines.append(f"- {system}: " + ", ".join(cells))
        lines.append("")
    lines += [f"## Presence, Challenge-A ({pres['items']} scored items)", "",
              "| System | Group | correct | wrong | unanswered |", "|---|---|---|---|---|"]
    for key in sorted(pres["tally"]):
        system, group = key.split("|")
        c = pres["tally"][key]
        lines.append(f"| {system} | {group} | {c['correct']} | {c['wrong']} | {c['unanswered']} |")
    lines += ["", "## Descriptive (Train and Validation reports)", ""]
    lines += [f"- {k}: {v}" for k, v in sorted(desc["counts"].items())]
    lines += ["", "Filter drops that name a segment and a lesion (first 5):", ""]
    lines += [f"- {e}" for e in desc["examples"]]
    (OUT / "dev_check.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    write(extraction(), presence(), descriptive())
    print((OUT / "dev_check.md").read_text(encoding="utf-8"))
