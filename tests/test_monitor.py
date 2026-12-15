"""Phase 10 monitoring: summary and review queue on the 20 stored records (no models needed)."""

from pathlib import Path

from liversira_ai.nlp.schemas.pipeline_schema import PipelineRecord
from scripts.nlp.monitor import render, review_queue, summarize

EXPECTED = Path(__file__).parent / "fixtures" / "pipeline_expected.jsonl"


def records() -> list[PipelineRecord]:
    return [PipelineRecord.model_validate_json(line) for line in EXPECTED.read_text(encoding="utf-8").splitlines()]


def test_summary_counts():
    s = summarize(records())
    assert s["reports"] == 20
    rates = s["rates"]
    assert (rates["needs_review"], rates["empty_input"], rates["count_empty"]) == (10, 2, 1)
    assert rates["flag presence_count_conflict"] == 5
    assert rates["not_ready_field_with_value"] == 0
    assert len(s["versions"]) == 1
    assert "Warning" not in render(s, s, "x")


def test_queue_puts_critical_first_and_adds_unflagged_c3_counts_above_0():
    queue = review_queue(records())
    assert [row["priority"] for row in queue] == sorted(row["priority"] for row in queue)
    assert {row["id"] for row in queue if row["priority"] == 1} == {
        "r05_stated_absence", "r10_empty", "r11_whitespace", "r14_us_two_mm", "r15_short_three",
        "r16_short_negative", "r17_ocr"}
    assert [row["id"] for row in queue if row["priority"] == 3] == ["r18_no_liver_word"]  # C3 count 1, no flag
    assert "r07_no_lesion_mention" not in {row["id"] for row in queue}  # C3 count 0, no flag: not queued
    assert all("text" not in row for row in queue)
