"""Phase 9: check that the pipeline runs exactly the Phase 8 systems, on Validation only.

    python -m scripts.nlp.pipeline_check [--device cuda|cpu]

Test and Challenge-B are never opened. On every Validation study (full ``narrative_clean``):

1. **Liver-only text.** ``extract_liver_text`` of the full report equals the liver-only text
   the extraction model was trained and validated on. The pipeline takes liver-only text
   (pipeline 1.2), so this text stands in for the upstream step and is what the pipeline gets;
   P1 reads it too.
2. **C3.** The pipeline's C3 (seed 42), run on all Validation liver-only texts in file order,
   reproduces the stored 6.2 Validation predictions (``val_predictions.jsonl``) on every field.
3. **Count (hybrid H).** The pipeline's count equals H computed the Phase 8 way from parser v1.2
   and the stored C3 predictions. The pipeline runs C3 only where the parser gives no count, in
   smaller batches, so this also checks that batching does not change C3's count.
4. **P1.** Its frozen hash is checked by ``check_frozen``. Its stored Validation predictions come
   from the Train-only model, not the frozen Train + Validation model, so there is nothing to compare.

It also reports, descriptively, where the count came from and how often each review flag fires.
Committed outputs hold aggregates only (no study id, no text):
``results/nlp/phase9/pipeline_check_<device>.{json,md}``. The stored predictions were made on
the GPU in bf16; ``--device cpu`` checks that C3 in float32 on the CPU gives the same outputs.
"""

import argparse
import json
import time
from collections import Counter
from pathlib import Path
from typing import Any

from liversira_ai.common.provenance import git_commit
from liversira_ai.nlp.baseline import extract_liver_lesion_features_v1_2
from liversira_ai.nlp.extraction_model import Decoded, to_parser_fields
from liversira_ai.nlp.hybrid import hybrid_h
from liversira_ai.nlp.liver_text import extract_liver_text
from liversira_ai.nlp.pipeline import C3_SEED, Pipeline, count_value

VAL_ITEMS = Path("data/processed/nlp/extraction/extraction_val_v1.jsonl")
MASTER = Path("data/processed/nlp/master_records.jsonl")
STORED_C3 = Path(f"results/nlp/transformers/extraction/runs/clinicalbert/seed{C3_SEED}/val_predictions.jsonl")
OUT = Path("results/nlp/phase9")
FIELDS = ("count", "segments", "attenuation", "diameter_cm")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle]


def same(field: str, a: Any, b: Any) -> bool:
    if field == "segments":
        return (sorted(a) if a else None) == (sorted(b) if b else None)
    if field == "diameter_cm" and a is not None and b is not None:
        return abs(float(a) - float(b)) < 1e-9
    return a == b


def stored_as_parser_fields(predicted: dict[str, Any]) -> dict[str, Any]:
    d = Decoded(count=predicted["count"], segments=predicted["segments"], attenuation=predicted["attenuation"],
                diameter_cm=predicted["diameter_cm"], diameter_spans=[], confidence={})
    return to_parser_fields(d)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--device", choices=("cuda", "cpu"), help="device for C3 (default: cuda when available)")
    args = parser.parse_args()
    items = read_jsonl(VAL_ITEMS)
    ids = [i["id"] for i in items]
    wanted = set(ids)
    full: dict[str, str] = {}
    with MASTER.open(encoding="utf-8") as handle:
        for line in handle:
            r = json.loads(line)
            if r["id"] in wanted:
                full[r["id"]] = r["reports"].get("narrative_clean") or ""
    stored = {r["id"]: r["predicted"] for r in read_jsonl(STORED_C3)}

    pipeline = Pipeline.load(device=args.device)
    device = pipeline.fallback.device
    started = time.time()

    # 1. liver-only text
    liver = {i: extract_liver_text(full[i]).text for i in ids}
    liver_same = sum(liver[i] == it["text"] for i, it in zip(ids, items))

    # 2. C3 on every text, file order, as in training
    c3 = pipeline.fallback.predict([it["text"] for it in items])
    c3_field_equal = {f: 0 for f in FIELDS}
    c3_all_equal = 0
    for i, result in zip(ids, c3):
        equal = {fld: same(fld, result.target_form[fld], stored[i][fld]) for fld in FIELDS}
        for fld, ok in equal.items():
            c3_field_equal[fld] += ok
        c3_all_equal += all(equal.values())

    # 3. the pipeline end to end, against H computed from the stored C3 predictions
    records = pipeline.run([(i, liver[i]) for i in ids])  # liver-only input (pipeline 1.2)
    seconds = time.time() - started
    count_equal = 0
    for i, rec in zip(ids, records):
        expected = count_value(hybrid_h(extract_liver_lesion_features_v1_2(liver[i]), stored_as_parser_fields(stored[i])))
        mine = next(f for f in rec.fields if f.field == "count").value
        count_equal += mine == expected

    sources = Counter(str(next(f for f in r.fields if f.field == "count").source) for r in records)
    flags = Counter(flag.code for r in records for flag in r.review_flags)
    n = len(ids)
    result = {
        "schema_version": "1.0",
        "git_commit": git_commit(),
        "split": "validation",
        "studies": n,
        "versions": records[0].versions.model_dump(),
        "checks": {
            "liver_text_equal": liver_same,
            "c3_all_fields_equal": c3_all_equal,
            "c3_field_equal": c3_field_equal,
            "count_equal_to_h_from_stored_c3": count_equal,
        },
        "passed": liver_same == n and c3_all_equal == n and count_equal == n,
        "descriptive": {
            "count_source": dict(sorted(sources.items())),
            "review_flags": dict(sorted(flags.items())),
            "needs_review": sum(r.needs_review for r in records),
            "presence_positive": sum(bool(r.liver_lesions.has_lesion) for r in records),
        },
        "seconds_for_checks_2_and_3": round(seconds, 1),
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"pipeline_check_{device}.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8",
                                                        newline="\n")
    (OUT / f"pipeline_check_{device}.md").write_text(render(result), encoding="utf-8", newline="\n")
    print(render(result))
    if not result["passed"]:
        raise SystemExit("the pipeline does not reproduce the Phase 8 systems on Validation")


def render(r: dict[str, Any]) -> str:
    n = r["studies"]
    c, d = r["checks"], r["descriptive"]
    lines = [
        f"# Phase 9 pipeline check (Validation, {r['versions']['device']})",
        "",
        f"Written by `scripts/nlp/pipeline_check.py` at commit `{(r['git_commit'] or 'unknown')[:7]}`. "
        f"{n} Validation studies; Test and Challenge-B were not opened. Aggregates only.",
        "",
        "| Check | Equal | n |",
        "|---|---|---|",
        f"| Liver-only text of the full report = stored liver-only text | {c['liver_text_equal']} | {n} |",
        f"| C3 seed {C3_SEED}, all four fields = stored 6.2 Validation predictions | {c['c3_all_fields_equal']} | {n} |",
        *(f"| C3 {fld} | {v} | {n} |" for fld, v in c["c3_field_equal"].items()),
        f"| Pipeline count = H from parser v1.2 + stored C3 | {c['count_equal_to_h_from_stored_c3']} | {n} |",
        "",
        f"**{'Passed' if r['passed'] else 'FAILED'}.**",
        "",
        "## Descriptive (decides nothing)",
        "",
        f"- Count source: {', '.join(f'{k} {v}' for k, v in d['count_source'].items())}",
        f"- Review flags: {', '.join(f'{k} {v}' for k, v in d['review_flags'].items()) or 'none'}",
        f"- Reports flagged for review: {d['needs_review']} of {n}",
        f"- P1 positive: {d['presence_positive']} of {n}",
        f"- Device `{r['versions']['device']}`; checks 2 and 3 took {r['seconds_for_checks_2_and_3']} s",
        "",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    main()
