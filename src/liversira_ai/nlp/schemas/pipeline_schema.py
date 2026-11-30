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


class ReviewFlag(BaseModel):
    """A reason this report's output should be checked by a person (review workflow: deferred)."""

    model_config = ConfigDict(extra="forbid")

    code: Literal["presence_count_conflict", "count_abstained", "unquantified_count_from_c3",
                  "empty_liver_text", "truncated_input"]
    detail: str


class ComponentVersions(BaseModel):
    model_config = ConfigDict(extra="forbid")

    pipeline: str
    liver_text: str
    parser: str
    presence_model_sha256: str
    count_fallback_model: str = Field(..., description="C3 checkpoint, seed and weights hash")
    routing_source_sha256: str = Field(..., description="sha256 of results/nlp/phase8/phase8_results.json")
    device: str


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
    needs_review: bool
    versions: ComponentVersions
