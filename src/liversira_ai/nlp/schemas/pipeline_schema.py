"""Phase 9 pipeline output: one record per report, text in, schema out.

The extracted values reuse the inference tier (``LiverLesionsInference``,
``EvidenceSpan``, ``MissingOrUnclearField``). What Phase 9 adds is the routing
record: for each field, which Phase 8 system produced the value, or that the
field is not ready and no value is given; the review flags; and the versions
of every component that ran.
"""

from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field

from .inference_schema import EvidenceSpan, LiverLesionsInference, MissingOrUnclearField

FieldName = Literal["presence", "count", "segments", "attenuation", "diameter_cm"]

# Amendment 10 (record schema 1.1): why the count is what it is. One meaning each.
CountReason = Literal[
    "explicit",                  # the parser read it: a number, listed lesions, or a stated absence (0)
    "zero_rule",                 # no lesion statement, liver described, P1 says none: 0 (candidate H3+Z safe)
    "unquantified",              # lesions stated without a number: empty (H3+Z safe)
    "liver_not_described",       # no lesion statement and no liver description: empty (H3+Z safe)
    "not_mentioned_p1_present",  # no lesion statement, liver described, P1 says lesion: empty (H3+Z safe)
    "c3_fallback",               # the parser gave no count; C3's is used
    "unresolved",                # no system gave a count
]
FlagCode = Literal[
    "presence_count_conflict", "count_abstained", "unquantified_count_from_c3", "empty_liver_text",
    "truncated_input",
    # Amendment 10; raised only once the systems that produce them are routed.
    "liver_not_described", "liver_signal_disagreement", "value_from_repaired_word", "borrowed_value",
    "ocr_repaired",
]
Severity = Literal["critical", "review", "info"]
FLAG_SEVERITY: dict[str, Severity] = {
    "presence_count_conflict": "critical",
    "empty_liver_text": "critical",
    "liver_not_described": "critical",
    "count_abstained": "review",
    "unquantified_count_from_c3": "review",
    "truncated_input": "review",
    "liver_signal_disagreement": "review",
    "value_from_repaired_word": "review",
    "borrowed_value": "review",
    "ocr_repaired": "info",
}
RECORD_SCHEMA_VERSION = "1.1"


class FieldResult(BaseModel):
    """How one field was produced for this report."""

    model_config = ConfigDict(extra="forbid")

    field: FieldName
    status: Literal["extracted", "abstained", "not_ready"] = Field(
        ...,
        description="extracted: the routed system gave a value; abstained: it gave none; "
        "not_ready: Phase 8 routed no system to this field, so no value is given",
    )
    system: Optional[str] = Field(
        default=None, description="Phase 8 candidate id routed to the field (P1, C5), None when not ready"
    )
    source: Optional[str] = Field(
        default=None,
        description="Component that supplied the value: 'P1', 'parser_v1_2' or 'C3' (hybrid H's fallback)",
    )
    value: Optional[str | int | float | bool | list[int]] = Field(
        default=None, description="The value in Phase 8 target form (count is a class: '0'..'9', '10+')"
    )
    score: Optional[float] = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Model score for the value (P1 probability of a lesion; C3 count softmax). "
        "Not calibrated; None for the parser",
    )
    reason: Optional[CountReason] = Field(
        default=None,
        description="Count only (Amendment 10): why the count is what it is. None for other fields "
        "and in a schema 1.0 record",
    )


class ReviewFlag(BaseModel):
    """A reason this report's output should be checked by a person (queue: ``scripts/nlp/monitor.py --queue``)."""

    model_config = ConfigDict(extra="forbid")

    code: FlagCode
    detail: str
    severity: Severity = Field(
        default="review",
        description="critical / review set needs_review; info does not (Amendment 10). "
        "A schema 1.0 record has no severity and reads as review",
    )


class OcrRepair(BaseModel):
    """An OCR-damaged word the parser read as a key word (parser v1.3, rule M9)."""

    model_config = ConfigDict(extra="forbid")

    original: str = Field(..., description="The word as written; input[start:end] == original")
    replacement: str
    start: int = Field(..., ge=0)
    end: int = Field(..., ge=0)


class ComponentVersions(BaseModel):
    model_config = ConfigDict(extra="forbid")

    pipeline: str
    liver_text: str
    parser: str
    presence_model_sha256: str
    count_fallback_model: str = Field(..., description="C3 checkpoint, seed and weights hash")
    routing_source_sha256: str = Field(..., description="sha256 of results/nlp/phase8/phase8_results.json")
    device: str
    record_schema: str = Field(default="1.0", description="Record schema version; 1.1 adds Amendment 10's fields")


class PipelineRecord(BaseModel):
    """The Phase 9 output for one report."""

    model_config = ConfigDict(extra="forbid")

    id: str
    liver_lesions: LiverLesionsInference = Field(
        ..., description="has_lesion from P1, lesion_count from hybrid H; largest_lesion is None (fields not ready)"
    )
    fields: list[FieldResult]
    evidence_spans: list[EvidenceSpan] = Field(
        default_factory=list, description="Verbatim spans of the input text (offsets into the input text)"
    )
    missing_or_unclear: list[MissingOrUnclearField] = Field(default_factory=list)
    review_flags: list[ReviewFlag] = Field(default_factory=list)
    needs_review: bool = Field(..., description="True when a review flag has severity critical or review")
    versions: ComponentVersions
    # Amendment 10. None means "not computed" (schema 1.0, or a system that does not produce it).
    liver_described: Optional[bool] = Field(
        default=None,
        description="Whether the report describes the liver. Pipeline 1.2 with hybrid H: the liver-only "
        "input text is not empty (the text P1, parser v1.2 and C3 read)",
    )
    borrowed_fields: Optional[list[str]] = Field(
        default=None,
        description="Fields whose value came from another lesion (parser v1.3, M4); [] none, "
        "None not computed (parser v1.2)",
    )
    repairs: Optional[list[OcrRepair]] = Field(
        default=None, description="OCR repairs the parser made (parser v1.3, M9); [] none, None not computed"
    )
