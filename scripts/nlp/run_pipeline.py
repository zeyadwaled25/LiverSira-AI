"""Phase 9: run the NLP pipeline on report text and write one ``PipelineRecord`` per report.

    python -m scripts.nlp.run_pipeline --text "The liver shows two lesions ..."
    python -m scripts.nlp.run_pipeline --input reports.jsonl --output records.jsonl
    python -m scripts.nlp.run_pipeline --input report.txt

Input:

- ``--text``: one report given on the command line (id ``report``).
- ``--input`` ``.jsonl``: one JSON object per line with ``id`` and ``text``.
- ``--input`` any other file: the whole file is one report (id = file name without suffix).

The text is expected in the form of ``narrative_clean`` (plain report text). PDF ingestion
and OCR are not part of Phase 9 yet (``docs/nlp/phase9_pipeline.md``).

Output: JSON Lines to ``--output``, or to standard output. Logs go to standard error.

The pipeline refuses to run if any routed file differs from the Phase 8 freeze. The base
ClinicalBERT checkpoint is loaded from the local Hugging Face cache only (no network) unless
``--allow-download`` is given; the report text never leaves the machine either way.
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path


def read_reports(args: argparse.Namespace) -> list[tuple[str, str]]:
    if args.text is not None:
        return [("report", args.text)]
    path = Path(args.input)
    if path.suffix.lower() == ".jsonl":
        reports = []
        with path.open(encoding="utf-8") as handle:
            for n, line in enumerate(handle, 1):
                if not line.strip():
                    continue
                row = json.loads(line)
                if "text" not in row:
                    raise SystemExit(f"{path}:{n}: no 'text'")
                reports.append((str(row.get("id", n)), row["text"] or ""))
        ids = [i for i, _ in reports]
        if len(set(ids)) != len(ids):
            raise SystemExit(f"{path}: ids are not unique")
        return reports
    return [(path.stem, path.read_text(encoding="utf-8"))]


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 9 NLP pipeline: report text in, PipelineRecord JSONL out.")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--text", help="one report's text")
    source.add_argument("--input", help=".jsonl with id and text per line, or a text file holding one report")
    parser.add_argument("--output", help="JSONL output file (default: standard output)")
    parser.add_argument("--device", choices=("cuda", "cpu"), help="device for C3 (default: cuda when available)")
    parser.add_argument("--allow-download", action="store_true",
                        help="let transformers fetch the pinned base checkpoint if it is not cached")
    args = parser.parse_args()

    if not args.allow_download:
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
    try:
        from transformers.utils import logging as hf_logging

        hf_logging.set_verbosity_error()
        hf_logging.disable_progress_bar()
    except ImportError:
        pass
    from liversira_ai.nlp.pipeline import Pipeline

    reports = read_reports(args)
    started = time.time()
    pipeline = Pipeline.load(device=args.device)
    records = pipeline.run(reports)
    lines = [r.model_dump_json() for r in records]
    if args.output:
        Path(args.output).write_text("".join(line + "\n" for line in lines), encoding="utf-8", newline="\n")
    else:
        for line in lines:
            print(line)
    flagged = sum(r.needs_review for r in records)
    print(f"{len(records)} reports, {flagged} flagged for review, {time.time() - started:.1f} s "
          f"({records[0].versions.device if records else '-'})", file=sys.stderr)


if __name__ == "__main__":
    main()
