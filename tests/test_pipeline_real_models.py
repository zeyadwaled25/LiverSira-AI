"""Phase 10: the whole pipeline with the real frozen models on 20 fixed reports.

``test_pipeline.py`` uses stub models. This test loads P1 and C3 from the frozen files and checks
that the 20 reports in ``fixtures/pipeline_reports.jsonl`` still give the records in
``fixtures/pipeline_expected.jsonl``. The reports are synthetic, written by hand to reach every
path (parser count, C3 fallback, abstention, each flag that can fire, ultrasound and OCR wording).
The expected records are what the frozen system produced, not a claim that it is right.

Everything must match exactly except ``versions.device`` and the model scores, which may differ
in the last digits between GPU (bf16) and CPU (float32): they must agree within 0.01.

Skipped where the gitignored model files or the cached base checkpoint are missing (CI).
Regenerate the expected file only for a new release (docs/nlp/release_procedure.md):

    python -m scripts.nlp.run_pipeline --input tests/fixtures/pipeline_reports.jsonl --output tests/fixtures/pipeline_expected.jsonl
"""

import json
import os
from pathlib import Path

import pytest

from liversira_ai.nlp.pipeline import Pipeline, check_frozen

FIXTURES = Path(__file__).parent / "fixtures"
SCORE_TOLERANCE = 0.01


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def without_scores(record: dict) -> tuple[dict, list]:
    record = json.loads(json.dumps(record))
    record["versions"].pop("device")
    scores = [f.pop("score") for f in record["fields"]]
    return record, scores


@pytest.fixture(scope="module")
def pipeline() -> Pipeline:
    problems = check_frozen()
    if any(p.endswith(": missing") for p in problems):
        pytest.skip("frozen model files are not present (gitignored)")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    from huggingface_hub import snapshot_download

    from liversira_ai.nlp.transformer_models import CHECKPOINTS

    base = CHECKPOINTS["clinicalbert"]
    try:
        snapshot_download(base.repo_id, revision=base.revision, local_files_only=True)
    except Exception:
        pytest.skip("base ClinicalBERT checkpoint is not in the local Hugging Face cache")
    return Pipeline.load()  # raises if any frozen file changed


def test_twenty_fixed_reports_give_the_stored_records(pipeline):
    reports = read_jsonl(FIXTURES / "pipeline_reports.jsonl")
    expected = read_jsonl(FIXTURES / "pipeline_expected.jsonl")
    assert len(reports) == len(expected) == 20

    got = [r.model_dump(mode="json") for r in pipeline.run([(r["id"], r["text"]) for r in reports])]
    for record, want in zip(got, expected):
        record, scores = without_scores(record)
        want, want_scores = without_scores(want)
        assert record == want, record["id"]
        for s, w in zip(scores, want_scores):
            assert (s is None) == (w is None) and (s is None or abs(s - w) <= SCORE_TOLERANCE), record["id"]


def test_each_report_alone_gives_the_same_record_as_in_the_batch(pipeline):
    # C3 runs on a smaller batch here; its count must not depend on the batch.
    reports = read_jsonl(FIXTURES / "pipeline_reports.jsonl")
    expected = {r["id"]: without_scores(r)[0] for r in read_jsonl(FIXTURES / "pipeline_expected.jsonl")}
    for report in reports:
        record, _ = without_scores(pipeline.run_one(report["text"], report["id"]).model_dump(mode="json"))
        assert record == expected[report["id"]], report["id"]
