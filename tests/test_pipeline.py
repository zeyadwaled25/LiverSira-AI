"""Phase 9 pipeline: routing, composition, flags and evidence offsets (stub models, no weights)."""

from pathlib import Path

import pytest

from liversira_ai.common.paths import ROOT
from liversira_ai.nlp.liver_text import extract_liver_text
from liversira_ai.nlp.pipeline import (
    C3_WEIGHTS,
    CountFallbackResult,
    Pipeline,
    check_frozen,
    count_value,
    map_span,
)
from liversira_ai.nlp.schemas.pipeline_schema import OcrRepair, PipelineRecord

# Liver-only input (pipeline 1.2): the text arrives with the other organs already removed.
QUANTIFIED = ("FINDINGS: The liver shows two hypoattenuating lesions in segment 6, the largest 3.1 x 1.6 cm. "
              "IMPRESSION: Liver lesions.")
UNQUANTIFIED = "The liver contains multiple hypodense lesions, the largest in segment 7 measuring 2 cm."
NEGATIVE = ("The liver demonstrates a mean HU value of 64.5 +/- 41.3. "
            "IMPRESSION: No evidence of tumor is observed in the liver.")
NO_LIVER = ""  # nothing about the liver arrived


class StubPresence:
    threshold = 0.5
    sha256 = "stub"

    def __init__(self, probability: float = 0.9):
        self.probability = probability

    def probabilities(self, texts):
        return [self.probability for _ in texts]


class StubFallback:
    description = "stub C3"
    device = "cpu"

    def __init__(self, count: int | None = 3, truncated: bool = False):
        self.count = count
        self.truncated = truncated
        self.seen: list[str] = []

    def predict(self, texts):
        self.seen.extend(texts)
        if self.count == 0:
            fields = {"has_lesion": False, "lesion_count": 0, "location_segments": None,
                      "derived_max_diameter_cm": None, "attenuation": None}
        else:
            fields = {"has_lesion": True if self.count else None, "lesion_count": self.count,
                      "location_segments": [7], "derived_max_diameter_cm": 2.0, "attenuation": "hypoattenuating"}
        target = {"count": None if self.count is None else str(self.count), "segments": [7],
                  "attenuation": "hypoattenuating", "diameter_cm": 2.0}
        return [CountFallbackResult(fields, target, 0.8, self.truncated) for _ in texts]


def make(probability: float = 0.9, **fallback) -> tuple[Pipeline, StubFallback]:
    stub = StubFallback(**fallback)
    return Pipeline(StubPresence(probability), stub, "routing-hash"), stub


def field(record: PipelineRecord, name: str):
    return next(f for f in record.fields if f.field == name)


def test_parser_count_is_used_and_c3_is_not_run():
    pipeline, stub = make()
    record = pipeline.run_one(QUANTIFIED)
    count = field(record, "count")
    assert (count.status, count.system, count.source, count.value, count.score) == ("extracted", "C5", "parser_v1_2", "2", None)
    assert record.liver_lesions.lesion_count == 2
    assert stub.seen == []
    assert not record.needs_review


def test_c3_fills_the_count_only_where_the_parser_has_none():
    pipeline, stub = make(count=3)
    record = pipeline.run_one(UNQUANTIFIED)
    count = field(record, "count")
    assert (count.source, count.value, count.score) == ("C3", "3", 0.8)
    assert stub.seen == [UNQUANTIFIED]  # the input as it is, not filtered
    assert record.evidence_spans == []  # C3 gives no span
    # the report states no number: the count is C3's, kept, and flagged (plan §9)
    assert [f.code for f in record.review_flags] == ["unquantified_count_from_c3"]
    assert record.missing_or_unclear == []


def test_c3_count_on_a_report_without_a_lesion_mention_is_not_flagged_as_unquantified():
    pipeline, stub = make(probability=0.1, count=0)
    record = pipeline.run_one("The liver is normal in size, with a mean HU value of 60.")
    assert field(record, "count").source == "C3"
    assert "unquantified_count_from_c3" not in {f.code for f in record.review_flags}


def test_count_abstains_when_both_are_empty():
    pipeline, _ = make(count=None)
    record = pipeline.run_one(UNQUANTIFIED)
    assert field(record, "count").status == "abstained"
    assert record.liver_lesions.lesion_count is None
    assert [m.reason for m in record.missing_or_unclear] == ["unquantified"]
    assert [f.code for f in record.review_flags] == ["count_abstained"]


def test_presence_comes_from_p1_and_a_disagreeing_count_is_kept_and_flagged():
    pipeline, _ = make(probability=0.1)
    record = pipeline.run_one(QUANTIFIED)
    presence = field(record, "presence")
    assert (presence.system, presence.value, presence.score) == ("P1", False, 0.1)
    assert record.liver_lesions.has_lesion is False
    assert field(record, "count").value == "2"  # not overridden
    assert [f.code for f in record.review_flags] == ["presence_count_conflict"]
    assert record.needs_review


def test_negative_report_counts_zero_with_verbatim_evidence():
    pipeline, stub = make(probability=0.1)
    record = pipeline.run_one(NEGATIVE)
    assert field(record, "count").value == "0"
    assert record.liver_lesions.lesion_count == 0
    assert stub.seen == []
    assert record.evidence_spans
    for span in record.evidence_spans:
        assert NEGATIVE[span.start:span.end] == span.text
        assert span.target_field == "liver_lesions.lesion_count"
    assert not record.needs_review


def test_not_ready_fields_carry_no_value():
    pipeline, _ = make()
    record = pipeline.run_one(QUANTIFIED)
    for name in ("segments", "attenuation", "diameter_cm"):
        f = field(record, name)
        assert (f.status, f.system, f.source, f.value) == ("not_ready", None, None, None)
    assert record.liver_lesions.largest_lesion is None


def test_empty_liver_text_and_truncation_are_flagged():
    pipeline, _ = make(probability=0.1, count=0, truncated=True)
    record = pipeline.run_one(NO_LIVER)
    assert field(record, "count").value == "0"
    assert {f.code for f in record.review_flags} == {"empty_liver_text", "truncated_input"}


def test_ten_or_more_keeps_the_class():
    pipeline, _ = make(count=12)
    record = pipeline.run_one(UNQUANTIFIED)
    assert field(record, "count").value == "10+"
    assert record.liver_lesions.lesion_count == 10


def test_batch_keeps_order_and_ids_and_round_trips():
    pipeline, stub = make()
    records = pipeline.run([("a", QUANTIFIED), ("b", UNQUANTIFIED), ("c", NEGATIVE)])
    assert [r.id for r in records] == ["a", "b", "c"]
    assert len(stub.seen) == 1
    for r in records:
        assert PipelineRecord.model_validate_json(r.model_dump_json()) == r


def test_count_value():
    assert count_value({"has_lesion": False, "lesion_count": 0}) == "0"
    assert count_value({"has_lesion": True, "lesion_count": None}) is None
    assert count_value({"has_lesion": True, "lesion_count": 4}) == "4"
    assert count_value({"has_lesion": True, "lesion_count": 11}) == "10+"


def test_map_span_after_a_dropped_sentence():
    text = QUANTIFIED.replace("IMPRESSION:", "The spleen is normal. IMPRESSION:")
    liver = extract_liver_text(text)  # the spleen sentence is dropped
    start = liver.text.index("Liver lesions.")
    assert liver.text != text and text.index("Liver lesions.") != start
    mapped = map_span(liver, text, start, start + len("Liver lesions."))
    assert mapped is not None and text[mapped[0]:mapped[1]] == "Liver lesions."


def test_liver_only_text_without_the_word_liver_is_read():
    # The frozen filter would empty this text; the pipeline reads it as given.
    text = "Two hypoattenuating lesions are seen in segment 6, the largest 3.1 x 1.6 cm."
    assert extract_liver_text(text).text == ""
    pipeline, stub = make(count=2)
    record = pipeline.run_one(text)
    assert record.liver_described is True and stub.seen == [text]
    # Frozen parser v1.2 needs the word "liver", so the count is C3's (parser v1.3 reads it: M7).
    assert (field(record, "count").source, field(record, "count").value) == ("C3", "2")


def test_map_span_refuses_an_added_period():
    text = "The liver has a lesion in segment 4, and the spleen is normal."
    liver = extract_liver_text(text)
    assert liver.text == "The liver has a lesion in segment 4."  # the period is added
    assert map_span(liver, text, 26, 35) == (26, 35)
    assert map_span(liver, text, 26, 36) is None
    assert map_span(extract_liver_text(""), "", 0, 1) is None


@pytest.mark.skipif(not (ROOT / C3_WEIGHTS / "model.safetensors").exists(), reason="frozen weights not present")
def test_routed_files_match_the_phase8_freeze():
    assert check_frozen() == []


def test_check_frozen_reports_a_changed_file(tmp_path: Path):
    if not (ROOT / C3_WEIGHTS / "model.safetensors").exists():
        pytest.skip("frozen weights not present")
    import shutil

    from liversira_ai.nlp.pipeline import FREEZE_PATH, FROZEN_FILES, PHASE8_RESULTS

    for name in (*FROZEN_FILES, FREEZE_PATH.as_posix(), PHASE8_RESULTS.as_posix()):
        target = tmp_path / name
        target.parent.mkdir(parents=True, exist_ok=True)
        if name.endswith(".safetensors"):
            target.write_bytes((ROOT / name).read_bytes())
        else:
            shutil.copyfile(ROOT / name, target)
    assert check_frozen(tmp_path) == []
    (tmp_path / "src/liversira_ai/nlp/hybrid.py").write_text("# changed\n", encoding="utf-8")
    assert check_frozen(tmp_path) == ["src/liversira_ai/nlp/hybrid.py: changed since the Phase 8 freeze"]


# ── Record schema 1.1 (Amendment 10, step A: same systems, more provenance) ──
def test_count_reason_with_hybrid_h():
    pipeline, _ = make(count=3)
    assert field(pipeline.run_one(QUANTIFIED), "count").reason == "explicit"
    assert field(pipeline.run_one(NEGATIVE), "count").reason == "explicit"  # a stated absence
    record = pipeline.run_one(UNQUANTIFIED)
    assert field(record, "count").reason == "c3_fallback"
    assert "unquantified_count_from_c3" in [f.code for f in record.review_flags]
    record = make(count=None)[0].run_one(UNQUANTIFIED)
    assert (field(record, "count").value, field(record, "count").reason) == (None, "unresolved")
    assert field(record, "presence").reason is None


def test_every_flag_h_raises_sets_needs_review_as_before():
    from typing import get_args

    from liversira_ai.nlp.schemas.pipeline_schema import FLAG_SEVERITY, FlagCode
    assert set(FLAG_SEVERITY) == set(get_args(FlagCode))
    for code in ("presence_count_conflict", "count_abstained", "unquantified_count_from_c3",
                 "empty_liver_text", "truncated_input"):
        assert FLAG_SEVERITY[code] != "info"
    for text in (QUANTIFIED, UNQUANTIFIED, NEGATIVE, NO_LIVER):
        for kwargs in ({"count": 3}, {"count": None}, {"count": 3, "truncated": True}):
            record = make(0.2, **kwargs)[0].run_one(text)
            assert record.needs_review == bool(record.review_flags)  # the schema 1.0 rule
            assert all(f.severity == FLAG_SEVERITY[f.code] for f in record.review_flags)


def test_liver_described_and_not_computed_fields():
    pipeline, _ = make()
    record = pipeline.run_one(NO_LIVER)
    assert record.liver_described is False
    assert [(f.code, f.severity) for f in record.review_flags if f.code == "empty_liver_text"] == [
        ("empty_liver_text", "critical")]
    record = pipeline.run_one(QUANTIFIED)
    assert record.liver_described is True
    assert record.borrowed_fields is None and record.repairs is None  # parser v1.2 computes neither
    assert record.versions.record_schema == "1.1"


def test_a_schema_1_0_record_still_loads():
    record = make(count=3)[0].run_one(UNQUANTIFIED).model_dump()
    for key in ("liver_described", "borrowed_fields", "repairs"):
        del record[key]
    del record["versions"]["record_schema"]
    for f in record["fields"]:
        del f["reason"]
    for f in record["review_flags"]:
        del f["severity"]
    old = PipelineRecord.model_validate(record)
    assert old.versions.record_schema == "1.0" and old.liver_described is None
    assert field(old, "count").reason is None  # not "unresolved": a 1.0 record never said
    assert all(f.severity == "review" for f in old.review_flags)


def test_record_with_every_new_field_round_trips():
    record = make()[0].run_one(QUANTIFIED).model_copy(update={
        "borrowed_fields": ["segments"],
        "repairs": [OcrRepair(original="segmcnt", replacement="segment", start=3, end=10)],
    })
    again = PipelineRecord.model_validate_json(PipelineRecord.model_validate(record.model_dump()).model_dump_json())
    assert again.repairs[0].replacement == "segment" and again.borrowed_fields == ["segments"]
