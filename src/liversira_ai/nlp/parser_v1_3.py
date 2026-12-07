"""Rule-based parser for liver findings, v1.3 (development, not frozen).

v1.2 (``parser_v1_2``, frozen for Phase 8) plus thirteen rules, tagged ``M<n>``
(M1-M8 for reports with more than one lesion, M9 OCR, M10-M13 attenuation,
scope and clauses):

- M1: a clause after a lesion statement that names no organ and no lesion word,
  but gives a segment or opens with "one / the other / another / the second ...",
  continues that statement ("... measuring 1.5 cm for segment 2; 3.7 cm for
  segment 4"). v1.2 dropped such clauses, so only the first lesion was read.
- M2: in one clause with as many sizes as segment groups, the k-th size goes
  with the k-th segment group ("a 1.0 cm lesion in segment 2 and a 5.0 cm
  lesion in segment 6"). v1.2 paired each size with the segment before it.
- M3: "largest" inside a statement about smaller or other lesions ("five
  smaller lesions ..., with the largest measuring 1.7 cm") does not mark the
  largest lesion of the report.
- M4: when the largest lesion has no segment or attenuation of its own and the
  fallback borrows one from another single lesion, the field is listed in
  ``borrowed_fields``. The value is unchanged. On Train-aug such borrowed
  values were right 34 of 45 times (attenuation) and 31 of 40 (segments):
  about 77%, so they are kept for a reviewer but scored as unanswered.
- M5: lesions described one by one with a singular article, each clause with
  its own size, are counted by those clauses ("a 2.1 cm lesion ...
  Separately, a 0.4 cm lesion"); a clause with the same sizes restates an
  earlier one unless both name different segments. v1.2 counted them as one
  unless a later one said "another" or "additional" (the weakness recorded in
  Phase 8 Amendment 4).
- M6: "The lesion count is N" states the count.
- M7: more organs (colon, bowel, stomach, gallbladder, adrenal, lung, ...) end
  the liver's scope, as the pancreas, kidney and spleen already did. v1.2 read
  "In the colon, a large mass ..." after a liver sentence as a liver lesion.
- M8: "The smallest one, within segment 8, is 1.9 x 1.5 cm" at the start of
  the lesion list is a lesion statement ("<ordinal, superlative or dominant> one" with a
  size). v1.2 needed a lesion word, and M1 needed an earlier lesion statement.
- M9: OCR damage to the words the rules key on ("segmcnt", "5egment",
  "IMPRESSINO", "lesin", "hyp0attenuating") is repaired before parsing: a
  token within one edit (two for words of 10+ letters) of a key word, and
  closer to it than to any other, or with 0/1/5 read as o/l/s, becomes that
  word ("liver", "density", "focus", "foci" included: "lievr", "1iver",
  "dnesity", "fcoi"; "rn" may be read as "m": "segrnent"). Evidence
  offsets and text still point into the input as given; the repaired tokens
  are in ``repaired_words`` and, with what each was read as and its offsets, in ``repairs``.
- M10: attenuation in words, more forms: "a low-attenuation lesion", "of lower
  attenuation than the liver", "high-density", "attenuation similar to"
  (see docs/nlp/attenuation_labeling_rule.md).
- M11: after an organ list ("The spleen, liver and pancreas are normal."), a
  lesion clause that names no organ but a numbered segment or a liver lobe
  ("within the right lobe") is the liver's.
- M12: a liver "normal / unremarkable" statement without a lesion word does
  not conflict with a later lesion statement, and "the liver is unremarkable
  ... and contains a lesion" (liver alone in the clause) is not a negation;
  "no focal liver lesion" still conflicts.
- M13: ", and a <...> lesion" starts a new clause, so "an 8.2 cm cyst in the
  pancreatic tail, and a liver lesion measuring 5.0 cm" does not give the
  cyst's size to the lesion.

Written from Train-aug, real Train reports, Challenge-A (a diagnostic set,
already read) and hand-written examples. Challenge-B, Validation and Test were
not used to write the rules. Presence changes only through M11 and M12."""

from dataclasses import dataclass, field
import re

PARSER_VERSION = "1.3.0"

NUMBER_WORDS: dict[str, int] = {
    word: index
    for index, word in enumerate(
        "zero one two three four five six seven eight nine ten eleven twelve "
        "thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty".split()
    )
}
NUMBER_WORDS.update({"a": 1, "an": 1, "single": 1})
ROMAN = {"I": 1, "II": 2, "III": 3, "IV": 4, "V": 5, "VI": 6, "VII": 7, "VIII": 8}

# ── Shared vocabulary ────────────────────────────────────────────────────────
_LESION = r"(?:lesions?|mass(?:es)?(?!\s+effect)|nodules?|tumou?rs?|metastas[ie]s|neoplasms?|cysts?|focus|foci)"  # R13
_LESION_RE = re.compile(rf"\b{_LESION}\b", re.I)
_PLURAL_LESION_RE = re.compile(
    r"\b(?:lesions|masses|nodules|tumou?rs|metastases|foci)\b|\b(?:multiple|several|numerous|many)\b",  # R13
    re.I,
)
_ORGANS = {
    "liver": re.compile(r"\bliver\b|\bhepatic\b(?!\s+(?:arter|vein|duct|flexure))", re.I),
    "pancreas": re.compile(r"\bpancrea\w*", re.I),
    "kidney": re.compile(r"\bkidneys?\b|\brenal\b", re.I),
    "spleen": re.compile(r"\bspleen\b|\bsplenic\b(?!\s+(?:arter|vein))", re.I),
    # M7: other organs, so their lesions are not read as the liver's ("In the colon, a mass ...").
    "other": re.compile(
        r"\b(?:colon|colonic|bowel|intestin\w*|stomach|gastric|gallbladder|adrenals?|urinary\s+bladder"
        r"|lungs?|pulmonary|uter(?:us|ine)|ovar(?:y|ies|ian)|prostat\w*|osseous|vertebra\w*)\b",
        re.I,
    ),
}
# Comparisons name a reference organ, not the subject ("relative to the liver").
_COMPARISON_RE = re.compile(
    r"\b(?:relative|compared|in comparison)\s+(?:to|with)\s+(?:the\s+)?(?:surrounding\s+|adjacent\s+|normal\s+)?"
    r"(?:liver|hepatic|renal|kidney|pancrea\w*|splenic|spleen)(?:\s+parenchyma)?",
    re.I,
)
_LIVER_ATTACHED_RE = re.compile(
    rf"\b(?:liver|hepatic)\s+(?:[a-z\-]+\s+){{0,2}}?{_LESION}\b"
    rf"|\b{_LESION}\s+(?:[\w\-,()]+\s+){{0,5}}?(?:in|of|within|involving)\s+(?:the\s+)?(?:liver|hepatic)\b"
    r"|\bhepatic\s+segments?\s+[1-8IV]",
    re.I,
)
_NEGATION_RE = re.compile(
    rf"\b(?:no|without|negative\s+for|free\s+of|absence\s+of|none\s+of|zero|total\s+of\s+0"
    rf"|(?:does|do|did)\s+not\s+(?:\w+\s+)?(?:demonstrate|show|reveal|contain|have|appear)"
    rf"|not\s+(?:seen|identified|present|detected|visualized|noted))\b[^;]*?\b{_LESION}\b",
    re.I,
)
_PARTIAL_NEGATION_RE = re.compile(r"\bno\s+(?:other|additional|new|further)\b", re.I)
_UNCERTAINTY_RE = re.compile(
    r"cannot\s+be\s+(?:excluded|ruled\s+out)|cannot\s+(?:exclude|rule\s+out)|can't\s+be\s+excluded"
    r"|\bpossibl[ey]\b|\bprobabl[ey]\b|\bquestionable\b|\bindeterminate\b|\bequivocal\b"
    r"|\bsuspicious\s+for\b|\bsuspected\b|\bsuggestive\s+of\b|\blikely\b"
    r"|\b(?:may|might|could)\s+represent\b",
    re.I,
)
_NORMAL_RE = re.compile(
    r"\bunremarkable\b(?!\s+in\s+(?:terms\s+of\s+)?(?:size|volume)\b(?!\s+and\s+appearance))"
    r"|\bwithin\s+normal\s+limits\b(?!\s+in\s+(?:terms\s+of\s+)?(?:size|volume)\b(?!\s+and\s+(?:appearance|enhancement|attenuation)))"
    r"|\bnormal\s+(?:in\s+)?(?:size\s+and\s+)?appearance\b"
    r"|\bnormal\s+liver\s+size\s+and\s+appearance\b"
    r"|\bnormal\s+liver\b(?!\s+(?:size|volume))"
    r"|\bappears?\s+normal\b(?!\s+in\s+size)",
    re.I,
)
_ANAPHOR_RE = re.compile(
    rf"^(?:this|that|the|these|those|each|all|both)\s+(?:\w+\s+)?{_LESION}\b|^(?:it|they)\b",
    re.I,
)
_LARGEST_RE = re.compile(r"\b(?:largest|larger|dominant|biggest|index)\b", re.I)
# M8: "The smallest one, within segment 8, is 1.9 x 1.5 cm" opens a report's lesion
# list: "<ordinal or superlative> one" with a size in the same clause is a lesion.
_ONE_AS_LESION_RE = re.compile(
    r"^(?:the\s+)?(?:smallest|largest|biggest|dominant|first|second|third|fourth|fifth)\s+one\b(?=.*\d\s*(?:cm|mm)\b)",
    re.I,
)
_UNIT = r"(?:cm|centimet(?:er|re)s?|mm|millimet(?:er|re)s?)\b"
_NUMBER = r"\d+(?:\.\d+)?"
_DIMENSION_RE = re.compile(
    rf"(?<![\w.])({_NUMBER})\s*(?:x|×|by)\s*({_NUMBER})(?:\s*(?:x|×|by)\s*({_NUMBER}))?\s*({_UNIT})"
    rf"|(?<![\w.])({_NUMBER})\s*({_UNIT})",
    re.I,
)
_RANGE_RE = re.compile(r"\branging\b|\brange\b|\bfrom\b", re.I)
# R7: subsegment suffix on digits and roman numerals ("4A", "IVa").
# R5: "6.1" after a segment list is a size, not segment 6.
_SEGMENT_TOKEN = r"(?:[1-8][abAB]?|(?:VIII|VII|VI|IV|V|III|II|I)[ab]?)(?![A-Za-z0-9]|\.\d)"
_SEGMENT_RE = re.compile(
    rf"(?i:(?:hepatic\s+|couinaud\s+|liver\s+)?segments?)\s+({_SEGMENT_TOKEN}"
    rf"(?:\s*(?:,|/|&|-|(?i:and)|(?i:,\s*and))\s*{_SEGMENT_TOKEN})*)"
)
_SEGMENT_GROUP_SPLIT_RE = re.compile(r"\s*(?:,\s*(?:and\s+)?|\s+and\s+|&)\s*", re.I)
_ATTENUATION_RE = re.compile(
    r"\b(hypo|iso|hyper)-?(?:attenuating|attenuation|dense|density)\b", re.I
)
_NUM = (
    r"(?:\d+|zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve"
    r"|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|twenty)"
)
_TOTAL_RE = re.compile(
    rf"\b(?:total\s+of|totall?ing)\s+({_NUM})\b(?!\s*(?:cc|cm|mm|ml))"
    rf"|(?<![\d.])\b({_NUM})\s+in\s+total\b",  # R3
    re.I,
)
_ADDITIONAL_RE = re.compile(
    rf"(?<![\d.])\b({_NUM})\s+(?:additional|other|more|further|smaller|remaining)\s+"
    rf"(?:[a-z\-]+\s+){{0,2}}?(?:liver\s+|hepatic\s+)?(?:lesions?|masses|nodules|tumou?rs)\b"
    rf"|\b(?:remaining|other)\s+({_NUM})\s+(?:[a-z\-]+\s+){{0,2}}?(?:liver\s+|hepatic\s+)?"
    rf"(?:lesions|masses|nodules|tumou?rs)\b",
    re.I,
)
_ADDITIONAL_WORD_RE = re.compile(
    r"\b(?:additional(?:ly)?|another|second|smaller|remaining|other|further)\b", re.I  # R6
)
_IMPRESSION_RE = re.compile(r"\bIMPRESSION\b")
_PLAIN_COUNT_RE = re.compile(
    rf"(?<![\d.])\b({_NUM})\s+"
    rf"(?:(?!additional\b|other\b|more\b|further\b|smaller\b|new\b|x\b|cm\b|mm\b|cc\b)[a-z\-]+\s+){{0,3}}?"
    rf"(?:liver\s+|hepatic\s+)?(?:lesions|masses|nodules|tumou?rs|metastases|foci)\b",  # R13
    re.I,
)
_SINGULAR_RE = re.compile(  # R6: "Another lesion"; R13: "focus"
    rf"\b(?:a|an|one|single|another)\s+(?:[\w.\-]+\s+){{0,8}}?(?:liver\s+|hepatic\s+)?"
    rf"(?:lesion|mass|nodule|tumou?r|focus)\b(?!s)",
    re.I,
)
_SENTENCE_END_RE = re.compile(r"\.(?:\s+(?=[A-Z])|\s*$)")
_CLAUSE_BOUNDARY_RE = re.compile(
    r";\s+|,\s+(?=(?:but|however|while|whereas)\b)|\s+(?=(?:but|whereas)\s)|\s+\*\s+|:\s*\*\s+"
    r"|\s+(?=\d{1,2}\.\s+[A-Z])"
    r"|,\s+and\s+(?=an?\s[^,.;]*?\b(?:lesion|mass|nodule|tumou?r)s?\b)"  # M13: "An 8.2 cm cyst in the pancreatic tail, and a liver lesion ..."
)

# ── v1.2 vocabulary (tags = rule ids in parser_v1_2_rules) ──────────────────
# R1: an elliptical clause continuing the previous lesion statement
# ("The largest, in segment 6, measures ...", "; size 8.2 x 6.8 cm"). Only
# openings that occur in Train-aug. (R2, more "largest" words, was dropped:
# no Train-aug item needed it.)
_CONTINUATION_RE = re.compile(
    r"^(?:the\s+)?(?:largest|larger|most\s+prominent|greatest|principal)\b|^size\b",
    re.I,
)
# R4: labelled list "Lesion 1: ... Lesion 2: ...".
_LABELLED_RE = re.compile(rf"\b{_LESION}\s+(\d{{1,2}})\s*:", re.I)
# R8: ordinal or word segment names ("the fifth segment", "segment eight").
_ORDINAL_WORDS = {
    "first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5, "sixth": 6, "seventh": 7, "eighth": 8,
    "1st": 1, "2nd": 2, "3rd": 3, "4th": 4, "5th": 5, "6th": 6, "7th": 7, "8th": 8,
}
_ORDINAL_SEGMENT_RE = re.compile(
    r"\b(first|second|third|fourth|fifth|sixth|seventh|eighth|1st|2nd|3rd|[4-8]th)\s+"
    r"(?:hepatic\s+|liver\s+)?segment\b"
    r"|\bsegment\s+(one|two|three|four|five|six|seven|eight)\b",
    re.I,
)
# R9: "segments 4 to 5".
_SEGMENT_SPAN_RE = re.compile(r"\bsegments\s+([1-8])\s+(?:to|through)\s+([1-8])\b", re.I)
# R10, R11: attenuation in words.
_ATTENUATION_WORDS = (
    # R10; M10 adds "a low-attenuation lesion", "of lower attenuation than", "attenuation similar to".
    ("hypo", re.compile(r"\blow(?:er)?[\s-]+(?:density|attenuation)\b", re.I)),
    ("hyper", re.compile(r"\bhigh(?:er)?[\s-]+(?:density|attenuation)\b", re.I)),
    ("iso", re.compile(r"\b(?:equal|similar|same)\s+(?:density|attenuation)\b"
                       r"|\b(?:density|attenuation)\s+(?:similar|equal|identical)\s+to\b", re.I)),
    ("hypo", re.compile(r"\b(?:darker|less\s+dense)\s+than\b", re.I)),  # R11
    ("hyper", re.compile(r"\b(?:brighter|denser|more\s+dense)\s+than\b", re.I)),  # R11
    ("iso", re.compile(r"\bas\s+dense\s+as\b|\bindistinguishable\s+in\s+density\b", re.I)),  # R11
)
# R12: a sentence about the previous lesion's attenuation.
_ATTENUATION_SENTENCE_RE = re.compile(
    r"^(?:it|this\s+lesion)\s+appears\s+(hypo|iso|hyper)-?(?:attenuating|dense)\b"
    r"|^its\s+attenuation\s+(?:is\s+)?(low|high|matches)\b",
    re.I,
)
_LEVEL = {"low": "hypo", "high": "hyper", "matches": "iso"}
# R14: a bare plural with no unquantified word, counted from its listed sizes.
_UNQUANTIFIED_RE = re.compile(
    r"\b(?:multiple|several|numerous|many|innumerable|countless|various|scattered|few|some|myriad)\b",
    re.I,
)
# R15: "the larger of the two".
_OF_THE_TWO_RE = re.compile(r"\b(?:larger|smaller|bigger)\s+of\s+the\s+two\b", re.I)

# ── v1.3 vocabulary (multi-lesion rules, M<n>) ──────────────────────────────
# M1: a clause that goes on listing lesions without a lesion word.
_LISTING_OPENER_RE = re.compile(
    r"^(?:and\s+)?(?:the\s+)?(?:one|other|another|second|third|fourth|fifth|next|last|remaining)\b", re.I
)
_SEGMENT_CUE_ANY_RE = re.compile(
    r"\bsegments?\s+(?:[1-8]|(?:VIII|VII|VI|IV|V|III|II|I)\b|one|two|three|four|five|six|seven|eight)", re.I
)
# M11. Lung lobes ("right lower lobe") do not match; other organs' lobes are excluded.
_LIVER_LOBE_RE = re.compile(
    r"\b(?:right|left|caudate)\s+(?:hepatic\s+)?lobe\b"
    r"(?!\s+of\s+(?:the\s+)?(?:thyroid|lungs?|prostate|brain|thymus|pituitary))",
    re.I,
)
# M6: "The lesion count is 3".
_COUNT_IS_RE = re.compile(
    rf"\b(?:lesion|nodule|mass|tumou?r)\s+count\s+(?:is|was|of|:)\s*({_NUM})\b", re.I
)
# M3: a statement about the smaller / other lesions.
_SMALLER_GROUP_RE = re.compile(
    r"\b(?:smaller|other|additional|remaining|further)\s+(?:[a-z\-]+\s+){0,2}?(?:liver\s+|hepatic\s+)?"
    r"(?:lesions|masses|nodules|tumou?rs|metastases|foci)\b",
    re.I,
)


# ── Data structures ─────────────────────────────────────────────────────────
@dataclass(frozen=True)
class ParsedRepair:
    """M9: one OCR-damaged word, as written (offsets into the input), and what it was read as."""

    original: str
    replacement: str
    start: int
    end: int


@dataclass(frozen=True)
class ParsedEvidence:
    """A verbatim text span supporting one parsed target."""

    target_field: str
    text: str
    start: int
    end: int


@dataclass(frozen=True)
class ParsedLiverReport:
    """Text-derived liver values. Field names are shared with v1.0."""

    liver_sentences: list[str]
    liver_text: str
    has_mention: bool
    presence: bool | None
    presence_reason: str | None
    lesion_count: int | None
    location_segments: list[int] | None
    reported_dimensions_cm: list[float] | None
    derived_max_diameter_cm: float | None
    attenuation: str | None
    evidence: list[ParsedEvidence]
    count_reason: str | None = None
    parser_version: str = PARSER_VERSION
    # Amendment 1 (Phase 8 plan): why each empty field is empty. Keys are the
    # extraction fields; values are "stated", "not_mentioned" (the report gives
    # no value: no cue for the field, or a count stated as unquantified) or
    # "unparsed" (the report has a cue for the field but no value was read).
    # Verified for count only; weak for segments and attenuation (cues are
    # searched in affirmative lesion clauses only). Hybrid H does not use it.
    field_status: dict[str, str] | None = None
    # M4: fields whose value was borrowed from another single lesion, not read
    # for the largest one. The value is kept; scoring counts it as unanswered.
    borrowed_fields: list[str] = field(default_factory=list)
    # M9: key words repaired from OCR damage, as written in the input.
    repaired_words: list[str] = field(default_factory=list)
    # M9: the same repairs with what each word was read as and where it is in the input.
    repairs: list[ParsedRepair] = field(default_factory=list)


@dataclass
class _Clause:
    text: str
    start: int
    end: int
    organs: frozenset[str]
    subject: str | None
    bullet: bool = False


@dataclass
class _Span:
    value: object
    start: int
    end: int
    # Start of the full phrase ("hepatic segment 6") when ``start`` points at a part.
    phrase_start: int | None = None


@dataclass
class _Mention:
    clause: _Clause
    dimensions: _Span | None = None  # value: list[float] in cm
    segments: _Span | None = None  # value: list[int]
    attenuation: _Span | None = None  # value: str
    largest: bool = False
    group_level: bool = False


@dataclass
class _Decision:
    presence: bool | None
    reason: str | None
    evidence: list[_Clause] = field(default_factory=list)


# ── Segmentation ────────────────────────────────────────────────────────────
def split_sentences(text: str) -> list[str]:
    """Split text into sentences (without the final period), preserving decimals."""
    return [sentence.rstrip(".") for sentence, _, _ in _sentence_spans(text or "")]


def _sentence_spans(text: str) -> list[tuple[str, int, int]]:
    spans: list[tuple[str, int, int]] = []
    start = 0
    for match in _SENTENCE_END_RE.finditer(text):
        _append_span(text, start, match.start() + 1, spans)  # keep the period
        start = match.end()
    _append_span(text, start, len(text), spans)
    return spans


def _append_span(text: str, start: int, end: int, spans: list[tuple[str, int, int]]) -> None:
    chunk = text[start:end]
    stripped = chunk.strip()
    if stripped:
        left = start + len(chunk) - len(chunk.lstrip())
        spans.append((stripped, left, left + len(stripped)))


def get_liver_sentences(text: str) -> list[str]:
    """Return sentences that mention the liver."""
    return [s for s in split_sentences(text) if _ORGANS["liver"].search(_without_comparisons(s))]


def _without_comparisons(text: str) -> str:
    return _COMPARISON_RE.sub(lambda m: " " * len(m.group(0)), text)


def _organs(text: str) -> frozenset[str]:
    cleaned = _without_comparisons(text)
    return frozenset(name for name, pattern in _ORGANS.items() if pattern.search(cleaned))


def _clauses(text: str) -> list[_Clause]:
    clauses: list[_Clause] = []
    subject: str | None = None
    for _, sentence_start, sentence_end in _sentence_spans(text):
        cursor = sentence_start
        pieces: list[tuple[int, int, bool]] = []
        sentence = text[sentence_start:sentence_end]
        bullet_next = False
        for match in _CLAUSE_BOUNDARY_RE.finditer(sentence):
            pieces.append((cursor, sentence_start + match.start(), bullet_next))
            cursor = sentence_start + match.end()
            bullet_next = "*" in match.group(0)
        pieces.append((cursor, sentence_end, bullet_next))
        for start, end, bullet in pieces:
            chunk = text[start:end]
            stripped = chunk.strip()
            if not stripped:
                continue
            left = start + len(chunk) - len(chunk.lstrip())
            organs = _organs(stripped)
            if len(organs) == 1:
                subject = next(iter(organs))
            elif len(organs) > 1:
                subject = "multiple"
            clauses.append(
                _Clause(stripped, left, left + len(stripped), organs, subject, bullet)
            )
    return clauses


# ── Presence ────────────────────────────────────────────────────────────────
def _in_liver_scope(clause: _Clause) -> bool:
    """Is a lesion in this clause about the liver?"""
    if clause.subject == "liver":
        return True
    if clause.subject == "multiple" and "liver" in clause.organs:
        return bool(_LIVER_ATTACHED_RE.search(clause.text))
    # M11: after an organ list ("The spleen, liver and kidneys are normal."), a lesion
    # clause that names no organ but a numbered segment or a liver lobe is the liver's.
    if clause.subject == "multiple" and not clause.organs:
        return bool(_SEGMENT_CUE_ANY_RE.search(clause.text) or _LIVER_LOBE_RE.search(clause.text))
    return False


def _negates_liver(clause: _Clause) -> bool:
    if _PARTIAL_NEGATION_RE.search(clause.text):
        return False
    liver_in_scope = clause.subject == "liver" or "liver" in clause.organs
    if not liver_in_scope:
        return False
    if _NEGATION_RE.search(clause.text):
        return True
    if not _NORMAL_RE.search(clause.text):
        return False
    if clause.organs <= {"liver"} and _LESION_RE.search(clause.text):
        return False  # M12: "The liver is unremarkable ... and contains a lesion" (liver alone)
    if clause.subject == "liver" or re.search(r"\bnormal\s+liver\b", clause.text, re.I):
        return True
    # Organ lists ("The spleen, liver and kidneys are unremarkable") need a plural verb.
    return bool(re.search(r"\b(?:are|were|appear)\b", clause.text, re.I))


def _classify(clauses: list[_Clause]) -> tuple[list[_Clause], list[_Clause], list[_Clause]]:
    affirmative, uncertain, negative = [], [], []
    previous_affirmative = False
    for clause in clauses:
        has_lesion = bool(_LESION_RE.search(clause.text) or _ONE_AS_LESION_RE.match(clause.text))  # M8
        was_affirmative, previous_affirmative = previous_affirmative, False
        if _negates_liver(clause):
            negative.append(clause)
            continue
        if (
            not has_lesion
            and was_affirmative
            and clause.organs <= {"liver"}
            and (
                _CONTINUATION_RE.match(clause.text)  # R1
                or _ATTENUATION_SENTENCE_RE.match(clause.text)  # R12
                or (not clause.organs and (_SEGMENT_CUE_ANY_RE.search(clause.text) or _LISTING_OPENER_RE.match(clause.text)))  # M1
            )
            and not _NEGATION_RE.search(clause.text)
        ):
            affirmative.append(clause)
            previous_affirmative = True
            continue
        if not has_lesion or not _in_liver_scope(clause):
            continue
        if _NEGATION_RE.search(clause.text) or _PARTIAL_NEGATION_RE.search(clause.text):
            continue
        if _UNCERTAINTY_RE.search(clause.text):
            uncertain.append(clause)
        else:
            affirmative.append(clause)
            previous_affirmative = True
    return affirmative, uncertain, negative


def _decide(
    affirmative: list[_Clause], uncertain: list[_Clause], negative: list[_Clause]
) -> _Decision:
    if affirmative and negative and not any(_LESION_RE.search(c.text) for c in negative):
        # M12: "The liver is unremarkable ... However, a lesion ..." is not a conflict;
        # "No focal liver lesion ... a lesion ..." still is.
        return _Decision(True, None, affirmative)
    if affirmative and negative:
        return _Decision(None, "conflicting_terms", sorted(negative + affirmative, key=lambda c: c.start))
    if affirmative:
        return _Decision(True, None, affirmative)
    if uncertain:
        reason = "conflicting_terms" if negative else "ambiguous"
        return _Decision(None, reason, sorted(uncertain + negative, key=lambda c: c.start))
    if negative:
        return _Decision(False, None, negative)
    return _Decision(None, "not_mentioned", [])


# ── Lesion mentions ─────────────────────────────────────────────────────────
def _to_cm(value: str, unit: str) -> float:
    number = float(value)
    return round(number / 10.0, 4) if unit.lower().startswith("m") else number


def _dimensions(clause: _Clause) -> list[_Span]:
    spans = []
    for match in _DIMENSION_RE.finditer(clause.text):
        if match.group(4):
            values = [match.group(1), match.group(2), match.group(3)]
            unit = match.group(4)
        else:
            values, unit = [match.group(5)], match.group(6)
        dims = [_to_cm(value, unit) for value in values if value]
        spans.append(_Span(dims, clause.start + match.start(), clause.start + match.end()))
    return spans


def _segment_number(token: str) -> int | None:
    token = token.strip()
    if len(token) > 1 and token[-1] in "ab" and token[:-1] in ROMAN:  # R7: "IVa" -> 4
        token = token[:-1]
    if token.upper() in ROMAN and token.isupper():
        return ROMAN[token.upper()]
    digits = re.match(r"[1-8]", token)
    return int(digits.group(0)) if digits else None


def _segment_groups(clause: _Clause) -> list[_Span]:
    """Segment groups in order: "segments 5/6, 2 and 1" -> [5,6], [2], [1]."""
    groups: list[_Span] = []
    spans = list(_SEGMENT_SPAN_RE.finditer(clause.text))  # R9: "segments 4 to 5" -> [4, 5]
    for match in spans:
        low, high = sorted((int(match.group(1)), int(match.group(2))))
        groups.append(_Span(list(range(low, high + 1)), clause.start + match.start(), clause.start + match.end()))
    for match in _ORDINAL_SEGMENT_RE.finditer(clause.text):  # R8
        word = (match.group(1) or match.group(2)).lower()
        number = _ORDINAL_WORDS.get(word) or NUMBER_WORDS.get(word)
        groups.append(_Span([number], clause.start + match.start(), clause.start + match.end()))
    for match in _SEGMENT_RE.finditer(clause.text):
        if any(s.start() <= match.start() < s.end() for s in spans):
            continue
        phrase_start = clause.start + match.start()
        offset = clause.start + match.start(1)
        listing = match.group(1)
        parts = [p for p in _SEGMENT_GROUP_SPLIT_RE.split(listing) if p]
        cursor = 0
        for part in parts:
            numbers = sorted(
                {n for n in (_segment_number(t) for t in re.split(r"[/\-]", part)) if n}
            )
            local = listing.find(part, cursor)
            cursor = local + len(part)
            if not numbers:
                continue
            if len(parts) == 1:
                # A single group: the evidence is the whole phrase.
                groups.append(_Span(numbers, phrase_start, clause.start + match.end()))
            else:
                groups.append(
                    _Span(numbers, offset + local, offset + local + len(part), phrase_start)
                )
    return sorted(groups, key=lambda g: g.start)


def _merged_segments(groups: list[_Span]) -> _Span | None:
    if not groups:
        return None
    values = sorted({n for group in groups for n in group.value})
    start = min(g.phrase_start if g.phrase_start is not None else g.start for g in groups)
    return _Span(values, start, groups[-1].end)


def _attenuation_in_words(clause: _Clause) -> _Span | None:
    """R10, R11, R12: attenuation said without a hypo/iso/hyper word, or in a sentence of its own."""
    sentence = _ATTENUATION_SENTENCE_RE.match(clause.text)
    if sentence:
        level = sentence.group(1).lower() if sentence.group(1) else _LEVEL[sentence.group(2).lower()]
        return _Span(f"{level}attenuating", clause.start + sentence.start(), clause.start + sentence.end())
    found = [(level, m) for level, pattern in _ATTENUATION_WORDS for m in pattern.finditer(clause.text)]
    if not found or len({level for level, _ in found}) > 1:
        return None
    level, match = found[0]
    return _Span(f"{level}attenuating", clause.start + match.start(), clause.start + match.end())


def _attenuation(clause: _Clause) -> _Span | None:
    matches = list(_ATTENUATION_RE.finditer(clause.text))
    if not matches:
        return _attenuation_in_words(clause)
    if len({m.group(1).lower() for m in matches}) > 1:
        # Mixed descriptors in one clause ("some hypo-, some hyperattenuating")
        # cannot be assigned to a single lesion.
        return None
    match = matches[0]
    return _Span(
        f"{match.group(1).lower()}attenuating",
        clause.start + match.start(),
        clause.start + match.end(),
    )


def _mentions(affirmative: list[_Clause], all_clauses: list[_Clause]) -> list[_Mention]:
    mentions: list[_Mention] = []
    affirmative_ids = {id(c) for c in affirmative}
    previous: list[_Mention] = []
    for clause in all_clauses:
        if id(clause) not in affirmative_ids:
            # An anaphoric clause in another organ's context ends the chain.
            if clause.organs:
                previous = []
            continue
        dims = _dimensions(clause)
        groups = _segment_groups(clause)
        attenuation = _attenuation(clause)
        largest = bool(_LARGEST_RE.search(clause.text)) and not _SMALLER_GROUP_RE.search(clause.text)  # M3
        anaphoric = (not clause.organs and bool(_ANAPHOR_RE.search(clause.text))) or bool(
            _ATTENUATION_SENTENCE_RE.match(clause.text)  # R12
        )

        if anaphoric and previous and not dims:
            # "This lesion is hyperattenuating" describes the previous mention.
            for mention in previous:
                if attenuation and mention.attenuation is None:
                    mention.attenuation = attenuation
                if groups and mention.segments is None:
                    mention.segments = _merged_segments(groups)
            continue

        respectively = "respectively" in clause.text.lower()
        ranged = len(dims) == 2 and bool(_RANGE_RE.search(clause.text))
        group_level = bool(_PLURAL_LESION_RE.search(clause.text)) and (not dims or ranged)
        current: list[_Mention] = []
        if dims:
            for index, span in enumerate(dims):
                if len(groups) == len(dims) and (respectively or (len(dims) > 1 and not ranged)):  # M2
                    segments = groups[index]
                elif len(groups) > 1 and len(dims) > 1 and not ranged:
                    # "one in segment 7, measuring A, and another in segment 5,
                    # measuring B": pair each size with the nearest segment before it.
                    before = [g for g in groups if g.start < span.start]
                    segments = before[-1] if before else groups[0]
                else:
                    segments = _merged_segments(groups)
                current.append(
                    _Mention(clause, span, segments, attenuation, largest, group_level)
                )
        else:
            current.append(
                _Mention(clause, None, _merged_segments(groups), attenuation, largest, group_level)
            )
        mentions.extend(current)
        previous = current
    return mentions


def _select_largest(mentions: list[_Mention]) -> _Mention | None:
    sized = [m for m in mentions if m.dimensions is not None]
    flagged = [m for m in sized if m.largest and not m.group_level]
    if flagged:
        return flagged[0]
    flagged_unsized = [m for m in mentions if m.largest and m.dimensions is None]
    if flagged_unsized and not sized:
        return flagged_unsized[0]
    if sized:
        return max(sized, key=lambda m: (max(m.dimensions.value), -m.dimensions.start))
    return mentions[0] if mentions else None


# ── Count ───────────────────────────────────────────────────────────────────
def _number(token: str) -> int:
    token = token.lower()
    return int(token) if token.isdigit() else NUMBER_WORDS[token]


def _count(
    affirmative: list[_Clause], text: str
) -> tuple[int | None, list[_Span], str | None]:
    """Stated lesion count with its evidence spans, in priority order.

    Returns ``(count, spans, reason)``; ``count`` is ``None`` when not stated.
    Priority: explicit total, plain count plus "N additional/smaller" lesions,
    bullet list, "N additional" alone (+1), "respectively" size list, singular
    mentions before the impression. "Multiple lesions" stays unquantified.
    """

    def first(pattern: re.Pattern[str]) -> tuple[int, _Span] | None:
        for clause in affirmative:
            match = pattern.search(clause.text)
            if match:
                token = next(group for group in match.groups() if group)
                span = _Span(_number(token), clause.start + match.start(), clause.start + match.end())
                return span.value, span
        return None

    total = first(_TOTAL_RE) or first(_COUNT_IS_RE)  # M6
    if total is not None:
        return total[0], [total[1]], None

    for clause in affirmative:  # R15
        match = _OF_THE_TWO_RE.search(clause.text)
        if match:
            return 2, [_Span(2, clause.start + match.start(), clause.start + match.end())], None

    labels = [  # R4
        (int(m.group(1)), _Span(None, c.start + m.start(), c.start + m.end()))
        for c in affirmative
        for m in _LABELLED_RE.finditer(c.text)
    ]
    if len({n for n, _ in labels}) >= 2:
        return max(n for n, _ in labels), [s for _, s in labels], None

    plain, additional = first(_PLAIN_COUNT_RE), first(_ADDITIONAL_RE)
    if plain is not None:
        if additional is not None and additional[0] >= plain[0]:
            return plain[0] + additional[0], [plain[1], additional[1]], None
        return plain[0], [plain[1]], None

    bullets = [c for c in affirmative if c.bullet]
    if len(bullets) >= 2:
        return len(bullets), [_Span(None, c.start, c.end) for c in bullets], None

    if additional is not None:
        return additional[0] + 1, [additional[1]], None

    for clause in affirmative:
        if "respectively" in clause.text.lower():
            dims = _dimensions(clause)
            if len(dims) >= 2:
                extra = 1 if _ADDITIONAL_WORD_RE.search(clause.text) else 0
                return len(dims) + extra, [_Span(None, dims[0].start, dims[-1].end)], None

    # Count singular mentions in the findings; the impression restates them.
    # A report that is only an impression is counted from the impression.
    impression = _IMPRESSION_RE.search(text)
    cutoff = impression.start() if impression else len(text)
    findings = [c for c in affirmative if c.start < cutoff] or affirmative

    if any(_PLURAL_LESION_RE.search(c.text) for c in affirmative):
        # R14: a bare plural ("lesions are seen in segment 1 (1.3 x 1.1 cm) and ...")
        # with no unquantified word is counted from the sizes it lists.
        if not any(_UNQUANTIFIED_RE.search(c.text) or _RANGE_RE.search(c.text) for c in affirmative):
            sizes = [span for c in findings for span in _dimensions(c)]
            if len(sizes) >= 2:
                return len(sizes), [_Span(None, sizes[0].start, sizes[-1].end)], None
        return None, [], "unquantified"
    singular = [
        _Span(None, clause.start + match.start(), clause.start + match.end())
        for clause in findings
        for match in [_SINGULAR_RE.search(clause.text)]
        if match
    ]
    # M5: one lesion per clause with a size ("2.9 cm by 2.0 cm" is one lesion).
    # A clause with the same sizes restates an earlier one, unless both name
    # different segments (two 0.8 x 0.7 cm lesions in segments 6 and 3).
    lesions: list[tuple[tuple, tuple, _Clause]] = []
    for c in findings:
        dims = _dimensions(c)
        if not dims:
            continue
        sizes = tuple(tuple(s.value) for s in dims)
        segs = tuple(tuple(g.value) for g in _segment_groups(c))
        if not any(sizes == s and (segs == g or not segs or not g) for s, g, _ in lesions):
            lesions.append((sizes, segs, c))
    if singular and len(lesions) >= 2:
        return len(lesions), [_Span(None, c.start, c.end) for _, _, c in lesions], None
    if singular:
        # Later singular mentions only add a lesion when they say so
        # ("additionally, a smaller lesion"); otherwise they restate it.
        extra = [s for s in singular[1:] if _ADDITIONAL_WORD_RE.search(_clause_text_at(affirmative, s))]
        return 1 + len(extra), [singular[0], *extra], None
    return None, [], "not_mentioned"


def _clause_text_at(clauses: list[_Clause], span: _Span) -> str:
    return next(c.text for c in clauses if c.start <= span.start < c.end)


# ── Field status (Amendment 1) ─────────────────────────────────────────────
# Cues that a field is written somewhere in the lesion statements. A cue with no
# value read means "unparsed"; no cue means "not_mentioned". No thresholds.
STATUS_STATED, STATUS_NOT_MENTIONED, STATUS_UNPARSED = "stated", "not_mentioned", "unparsed"
_SEGMENT_CUE_RE = re.compile(r"\b(?:sub)?segments?\b|\bcouinaud\b", re.I)
_ATTENUATION_CUE_RE = re.compile(r"attenuat|\bdens(?:e|ity)\b|(?:hypo|hyper|iso)dense\b|\b(?:darker|brighter)\s+than\b", re.I)


def _field_status(
    presence: bool | None, values: dict[str, object], count_reason: str | None, affirmative: list[_Clause]
) -> dict[str, str]:
    if presence is None:
        return {name: STATUS_UNPARSED for name in values}
    if presence is False:
        return {name: STATUS_STATED if value is not None else STATUS_NOT_MENTIONED for name, value in values.items()}
    lesion_text = " ".join(c.text for c in affirmative)
    cues = {
        "lesion_count": count_reason != "unquantified",
        "location_segments": bool(_SEGMENT_CUE_RE.search(lesion_text)),
        "attenuation": bool(_ATTENUATION_CUE_RE.search(lesion_text)),
        "derived_max_diameter_cm": bool(_DIMENSION_RE.search(lesion_text)),
    }
    return {
        name: STATUS_STATED if value is not None else (STATUS_UNPARSED if cues[name] else STATUS_NOT_MENTIONED)
        for name, value in values.items()
    }


# ── Public API ──────────────────────────────────────────────────────────────
def _evidence(target: str, span: _Span | _Clause, text: str) -> ParsedEvidence:
    return ParsedEvidence(target, text[span.start:span.end], span.start, span.end)


def parse_liver_report(
    text: str | None,
    *,
    include_broad_attenuation_fallback: bool = False,
) -> ParsedLiverReport:
    """Parse liver findings with organ-scoped, provenance-tracked rules.

    ``include_broad_attenuation_fallback`` allows the largest lesion to take an
    attenuation stated for a group of liver lesions ("multiple hypoattenuating
    liver lesions") when no lesion-specific attenuation is stated.
    """
    original = text or ""
    normalized, to_original, repaired = _repair_ocr(original)  # M9
    clauses = _clauses(normalized)
    affirmative, uncertain, negative = _classify(clauses)
    decision = _decide(affirmative, uncertain, negative)
    liver_sentences = get_liver_sentences(normalized)

    evidence = [_evidence("liver_lesions.has_lesion", c, normalized) for c in decision.evidence]
    count = segments = dimensions = attenuation = None
    count_reason = None
    borrowed: list[str] = []
    if decision.presence is True:
        mentions = _mentions(affirmative, clauses)
        largest = _select_largest(mentions)
        # Count from liver-only clauses first: a multi-organ impression ("a liver
        # mass ... two masses in the right kidney") would otherwise count kidney lesions.
        liver_only = [c for c in affirmative if c.subject == "liver"]
        count, count_spans, count_reason = _count(liver_only or affirmative, normalized)
        for span in count_spans:
            evidence.append(_evidence("liver_lesions.lesion_count", span, normalized))
        if largest is not None:
            # Fallbacks may only borrow from statements that can describe the
            # largest lesion, never from "smaller / additional / other" lesions.
            shared = [
                m for m in mentions
                if m is largest or not _ADDITIONAL_WORD_RE.search(m.clause.text)
            ]
            segment_span = largest.segments
            if segment_span is None:
                distinct = {tuple(m.segments.value) for m in shared if m.segments}
                if len(distinct) == 1:
                    source = next(m for m in shared if m.segments)
                    segment_span = source.segments
                    if _another_lesion(source, largest):
                        borrowed.append("location_segments")
            if segment_span is not None:
                segments = list(segment_span.value)
                evidence.append(
                    _evidence("liver_lesions.largest_lesion.location_segments", segment_span, normalized)
                )
            if largest.dimensions is not None:
                dimensions = list(largest.dimensions.value)
                for target in ("reported_dimensions_cm", "derived_max_diameter_cm"):
                    evidence.append(
                        _evidence(f"liver_lesions.largest_lesion.{target}", largest.dimensions, normalized)
                    )
            attenuation_span = largest.attenuation
            if attenuation_span is None and include_broad_attenuation_fallback:
                group = [m.attenuation for m in shared if m.group_level and m.attenuation]
                values = {m.attenuation.value for m in shared if m.attenuation}
                if group:
                    attenuation_span = group[0]
                elif len(values) == 1:
                    source = next(m for m in shared if m.attenuation)
                    attenuation_span = source.attenuation
                    if _another_lesion(source, largest):
                        borrowed.append("attenuation")
            if attenuation_span is not None:
                attenuation = str(attenuation_span.value)
                evidence.append(
                    _evidence("liver_lesions.largest_lesion.attenuation", attenuation_span, normalized)
                )
    elif decision.presence is False:
        count = 0

    status = _field_status(
        decision.presence,
        {"lesion_count": count, "location_segments": segments, "attenuation": attenuation,
         "derived_max_diameter_cm": max(dimensions) if dimensions else None},
        count_reason,
        affirmative,
    )
    return ParsedLiverReport(
        liver_sentences=liver_sentences,
        liver_text=" ".join(liver_sentences),
        has_mention=decision.presence is True,
        presence=decision.presence,
        presence_reason=decision.reason,
        lesion_count=count,
        location_segments=segments,
        reported_dimensions_cm=dimensions,
        derived_max_diameter_cm=max(dimensions) if dimensions else None,
        attenuation=attenuation,
        # Evidence points into the text as given, not the repaired one.
        evidence=[
            ParsedEvidence(e.target_field, original[to_original(e.start):to_original(e.end)],
                           to_original(e.start), to_original(e.end))
            for e in evidence
        ],
        count_reason=count_reason,
        field_status=status,
        borrowed_fields=borrowed,
        repaired_words=[r.original for r in repaired],
        repairs=repaired,
    )


# ── OCR repair (M9) ─────────────────────────────────────────────────────────
# The words the rules key on. A token one edit away (two for long words) from
# exactly one of them, and not itself a word below, is read as that word.
_KEY_WORDS = (
    "segment segments subsegment lesion lesions nodule nodules tumor tumors masses impression hepatic "
    "hypoattenuating hyperattenuating isoattenuating attenuating attenuation hypodense hyperdense isodense "
    "another further additional largest smallest multiple several located measuring liver density focus foci"
).split()
_KEEP = frozenset(_KEY_WORDS) | {"measured", "measure", "measures", "segmental", "lesional", "nodular", "massive",
                                  "tumour", "tumours", "farther", "largely", "located", "relocated", "allocated",
                                  "additionally", "segmented", "multiplied", "furthest", "live", "lived", "lives",
                                  "liter", "litre", "lever", "river", "diver", "liner", "livid", "humor", "tutor", "rumor",
                                  "locus", "loci", "focal", "pattern", "patterns"}
_DIGIT_AS_LETTER = str.maketrans({"0": "o", "1": "l", "5": "s"})


def _edit_distance(a: str, b: str, limit: int) -> int:
    """Damerau-Levenshtein (adjacent swaps count 1), stopping early above ``limit``."""
    if abs(len(a) - len(b)) > limit:
        return limit + 1
    previous, current = None, list(range(len(b) + 1))
    for i in range(1, len(a) + 1):
        before, previous, current = previous, current, [i] + [0] * len(b)
        for j in range(1, len(b) + 1):
            current[j] = min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (a[i - 1] != b[j - 1]))
            if i > 1 and j > 1 and a[i - 1] == b[j - 2] and a[i - 2] == b[j - 1]:
                current[j] = min(current[j], before[j - 2] + 1)
        if min(current) > limit:
            return limit + 1
    return current[-1]


def _repair_word(token: str) -> str | None:
    word = token.lower()
    if len(word) < 4 or word in _KEEP or not re.search(r"[a-z]", word):
        return None
    if re.search(r"\d", word):
        if not re.fullmatch(r"[a-z015]+", word) or re.fullmatch(r"\d+[a-z]{1,2}", word):
            return None  # "4a", "3rd": not OCR damage
        word = word.translate(_DIGIT_AS_LETTER)
        if word in _KEEP:
            return word
    limit = 2 if len(word) >= 10 else 1
    forms = {word, word.replace("rn", "m")}  # "segrnent": OCR reads m as rn
    distances = {k: min(_edit_distance(f, k, limit) for f in forms) for k in _KEY_WORDS}
    best = min(distances.values())
    matches = [k for k, d in distances.items() if d == best]
    if len(matches) == 2 and matches[1] == matches[0] + "s":
        # "tumos": as close to tumor as to tumors; the final s decides.
        matches = [matches[1] if word.endswith("s") else matches[0]]
    # The one closest key word ("hyeprattenuating": 1 from hyper-, 2 from hypo-).
    return matches[0] if best <= limit and len(matches) == 1 else None


def _repair_ocr(text: str):
    """Return the text with damaged key words repaired, a map from its offsets to
    ``text``'s, and the repairs (offsets into ``text``)."""
    pieces: list[str] = []
    edits: list[tuple[int, int, int, int]] = []  # new start, new end, old start, old end
    repaired: list[ParsedRepair] = []
    cursor = shift = 0
    for match in re.finditer(r"[A-Za-z0-9]+", text):
        fixed = _repair_word(match.group(0))
        if fixed is None:
            continue
        token = match.group(0)
        fixed = fixed.upper() if token.isupper() else fixed.capitalize() if token[0].isupper() else fixed
        pieces += [text[cursor:match.start()], fixed]
        new_start = match.start() + shift
        edits.append((new_start, new_start + len(fixed), match.start(), match.end()))
        shift += len(fixed) - len(token)
        cursor = match.end()
        repaired.append(ParsedRepair(token, fixed, match.start(), match.end()))
    pieces.append(text[cursor:])

    def to_original(position: int) -> int:
        old = position
        for new_start, new_end, old_start, old_end in edits:
            if position < new_start:
                break
            old = old_start + min(position - new_start, old_end - old_start) if position < new_end else position - new_end + old_end
        return old

    return "".join(pieces), to_original, repaired


def _another_lesion(source: _Mention, largest: _Mention) -> bool:
    """M4: is ``source`` a different single lesion (own size, singular statement)?"""
    return source is not largest and source.dimensions is not None and not _PLURAL_LESION_RE.search(source.clause.text)
