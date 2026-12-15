"""Phase 10: summarize the pipeline's output on any set of reports, and list the reports to review.

    python -m scripts.nlp.monitor --records records.jsonl [--queue review.csv] [--out summary.md]
    python -m scripts.nlp.monitor --validation     # the Validation baseline (needs data/ and models/)

``--records`` is the JSON Lines file ``run_pipeline`` writes (one ``PipelineRecord`` per line).
The summary counts flags, empty counts, empty inputs, where the count came from, and the
versions that produced the records, and sets each rate beside the Validation baseline
(``results/nlp/phase10/monitor_validation.json``) so a change from what is normal shows.
Aggregates only: no id, no text.

``--queue`` writes the reports a person should check, most urgent first, as CSV: ids and values,
never text. Order (Amendment 10, section 6): critical flags, then review flags, then counts
above 0 that came from C3 without a flag, which no flag would bring to a reviewer.

``--validation`` runs the pipeline on the 1,389 Validation liver-only texts (the text
``pipeline_check`` showed equal to the frozen filter's output) and writes the baseline.
P1 was trained on Validation, so the baseline's presence numbers are optimistic.
"""

import argparse
import csv
import json
import os
import sys
from collections import Counter
from pathlib import Path
from typing import Any

from liversira_ai.nlp.schemas.pipeline_schema import PipelineRecord

BASELINE = Path("results/nlp/phase10/monitor_validation.json")
SEVERITY_RANK = {"critical": 1, "review": 2}


def count_field(record: PipelineRecord):
    return next(f for f in record.fields if f.field == "count")


def summarize(records: list[PipelineRecord]) -> dict[str, Any]:
    counts = [count_field(r) for r in records]
    versions = Counter(
        f"pipeline {r.versions.pipeline}, schema {r.versions.record_schema}, P1 {r.versions.presence_model_sha256[:12]}, "
        f"{r.versions.count_fallback_model}" for r in records)
    return {
        "reports": len(records),
        "rates": {
            "needs_review": sum(r.needs_review for r in records),
            "empty_input": sum(r.liver_described is False for r in records),
            "p1_lesion": sum(bool(r.liver_lesions.has_lesion) for r in records),
            "count_empty": sum(c.value is None for c in counts),
            "count_from_c3_above_0": sum(c.source == "C3" and c.value not in (None, "0") for c in counts),
            "not_ready_field_with_value": sum(f.status == "not_ready" and f.value is not None
                                              for r in records for f in r.fields),  # must stay 0
            **{f"flag {k}": v for k, v in sorted(Counter(f.code for r in records for f in r.review_flags).items())},
            **{f"count reason {k}": v for k, v in sorted(Counter(str(c.reason) for c in counts).items())},
            **{f"count source {k}": v for k, v in sorted(Counter(str(c.source) for c in counts).items())},
            **{f"count value {k}": v for k, v in sorted(Counter(str(c.value) for c in counts).items())},
        },
        "versions": dict(versions),
    }


def render(summary: dict[str, Any], baseline: dict[str, Any] | None, title: str) -> str:
    n = summary["reports"]
    base_n = baseline["reports"] if baseline else 0
    keys = list(summary["rates"]) + [k for k in (baseline or {}).get("rates", {}) if k not in summary["rates"]]
    lines = [f"# {title}", "", f"{n} reports. Aggregates only.", ""]
    if len(summary["versions"]) > 1:
        lines += ["**Warning: the records come from more than one version.**", ""]
    lines += ["| Measure | Reports | Rate | Validation baseline |", "|---|---|---|---|"]
    for k in keys:
        v = summary["rates"].get(k, 0)
        b = baseline["rates"].get(k, 0) if baseline else None
        rate = f"{v / n:.1%}" if n else "-"
        lines.append(f"| {k} | {v} | {rate} | {'-' if b is None else f'{b / base_n:.1%} ({b})'} |")
    lines += ["", "Versions:", *(f"- {k}: {v} reports" for k, v in summary["versions"].items()), ""]
    return "\n".join(lines)


def review_queue(records: list[PipelineRecord]) -> list[dict[str, Any]]:
    rows = []
    for r in records:
        count = count_field(r)
        presence = next(f for f in r.fields if f.field == "presence")
        severities = [f.severity for f in r.review_flags if f.severity in SEVERITY_RANK]
        if severities:
            priority = min(SEVERITY_RANK[s] for s in severities)
        elif count.source == "C3" and count.value not in (None, "0"):
            priority = 3
        else:
            continue
        rows.append({"priority": priority, "id": r.id,
                     "flags": " ".join(f"{f.code}({f.severity})" for f in r.review_flags),
                     "presence": presence.value, "presence_score": round(presence.score, 3),
                     "count": count.value, "count_source": count.source, "count_reason": count.reason})
    return sorted(rows, key=lambda row: row["priority"])  # stable: input order within a priority


def validation_records() -> list[PipelineRecord]:
    os.environ.setdefault("HF_HUB_OFFLINE", "1")  # the base checkpoint from the local cache, as run_pipeline
    from liversira_ai.nlp.pipeline import Pipeline
    from scripts.nlp.pipeline_check import VAL_ITEMS, read_jsonl

    items = read_jsonl(VAL_ITEMS)
    return Pipeline.load().run([(it["id"], it["text"]) for it in items])


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize pipeline records and list the reports to review.")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--records", help="JSON Lines of PipelineRecord (run_pipeline --output)")
    source.add_argument("--validation", action="store_true", help=f"run on Validation and write {BASELINE}")
    parser.add_argument("--queue", help="write the review queue to this CSV file")
    parser.add_argument("--out", help="write the summary (Markdown) to this file")
    args = parser.parse_args()

    if args.validation:
        records = validation_records()
        summary = summarize(records)
        BASELINE.parent.mkdir(parents=True, exist_ok=True)
        BASELINE.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8", newline="\n")
        text = render(summary, None, "Monitoring baseline: Validation (1,389 reports, P1 trained on them)")
        BASELINE.with_suffix(".md").write_text(text, encoding="utf-8", newline="\n")
    else:
        lines = Path(args.records).read_text(encoding="utf-8").splitlines()
        records = [PipelineRecord.model_validate_json(line) for line in lines if line.strip()]
        summary = summarize(records)
        baseline = json.loads(BASELINE.read_text(encoding="utf-8")) if BASELINE.exists() else None
        text = render(summary, baseline, f"Pipeline output: {args.records}")
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8", newline="\n")
    print(text)
    if args.queue:
        rows = review_queue(records)
        with open(args.queue, "w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=["priority", "id", "flags", "presence", "presence_score",
                                                        "count", "count_source", "count_reason"])
            writer.writeheader()
            writer.writerows(rows)
        print(f"{len(rows)} reports in the review queue: {args.queue}", file=sys.stderr)


if __name__ == "__main__":
    main()
