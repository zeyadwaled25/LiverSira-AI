"""Silver set: the gold-set sample annotated by LLMs instead of people (Phase 8 Amendment 5).

Two annotator models fill the same blinded sheets as the human workflow
(``liversira_ai.nlp.data.gold_set``), under the same guidelines, each with a verbatim quote
per stated value. Code checks every quote: it must be in the report, and the value must be
visible in it. A row whose quotes fail is sent to adjudication even if the two models agree.
A third model adjudicates disagreements; what it cannot settle stays unresolved and is left out.

The result is a silver standard, not a clinical gold standard: no person reads the reports.
"""

from __future__ import annotations

import re
from typing import Any

from liversira_ai.nlp import llm_extraction as le
from liversira_ai.nlp.data.adjudication import NOT_APPLICABLE, UNDOCUMENTED, parse_review_values

VALUE_KEYS = ("review_presence", "reviewed_count", "reviewed_location", "reviewed_diameter_cm", "reviewed_attenuation")
QUOTE_KEYS = ("presence", "count", "location", "diameter", "attenuation")
PRESENCE = ("YES", "NO", "UNCLEAR")

_QUOTE = {"type": ["string", "null"]}
SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        **{key: {"type": "string"} for key in VALUE_KEYS},
        "quotes": {"type": "object", "properties": {k: _QUOTE for k in QUOTE_KEYS}, "required": list(QUOTE_KEYS)},
        "review_notes": {"type": "string"},
    },
    "required": [*VALUE_KEYS, "quotes", "review_notes"],
}

OUTPUT_RULES = """\
You fill one row of the annotation sheet described above, for the report you are given.

Return one JSON object, nothing else:
{
  "review_presence": "YES" | "NO" | "UNCLEAR",
  "reviewed_count": "<integer>" | "UNDOCUMENTED" | "0",
  "reviewed_location": "<segments, comma-separated, e.g. 5,8>" | "UNDOCUMENTED" | "NOT_APPLICABLE",
  "reviewed_diameter_cm": "<number in cm>" | "UNDOCUMENTED" | "NOT_APPLICABLE",
  "reviewed_attenuation": "hypoattenuating" | "isoattenuating" | "hyperattenuating" | "UNDOCUMENTED" | "NOT_APPLICABLE",
  "quotes": {"presence": "...", "count": "...", "location": "...", "diameter": "...", "attenuation": "..."},
  "review_notes": "..."
}

Rules for this JSON:
- All values are strings. When review_presence is NO: reviewed_count is "0" and the other three are "NOT_APPLICABLE".
- When review_presence is UNCLEAR, write "UNDOCUMENTED" in the other four value fields.
- Each quote is the shortest phrase copied character for character from the report that shows that value
  (the number, the segment, the size, the attenuation word). Do not paraphrase, shorten words or fix typos.
- A quote is null when its value is UNDOCUMENTED or NOT_APPLICABLE. The presence quote is required for YES and NO.
- review_notes follows the guidelines ("ok" if nothing applies).
"""

ADJUDICATION_RULES = """\
Two independent annotators disagreed on this report, or one of their quotes could not be found in the report
or does not show its value. Their rows are shown below. They may both be wrong. Read the report yourself,
decide every field under the same guidelines, and return your own row in the same JSON format. Use UNCLEAR only
if the report is genuinely ambiguous about whether a liver lesion is present.
"""


def system_prompt(guidelines: str) -> str:
    return f"{guidelines.strip()}\n\n---\n\n{OUTPUT_RULES}"


def annotator_user(report_text: str) -> str:
    return f"Report:\n{report_text}"


def adjudicator_user(report_text: str, rows: dict[str, dict[str, Any]], failures: dict[str, list[str]]) -> str:
    parts = [ADJUDICATION_RULES, f"Report:\n{report_text}"]
    for label, row in rows.items():
        failed = ", ".join(failures.get(label, [])) or "none"
        shown = {k: row.get(k) for k in (*VALUE_KEYS, "quotes", "review_notes")}
        parts.append(f"Annotator {label} (quote check failed for: {failed}):\n{_json(shown)}")
    return "\n\n".join(parts)


def _json(obj: Any) -> str:
    import json

    return json.dumps(obj, ensure_ascii=False, indent=1)


_SLASHED_SEGMENTS = re.compile(r"[1-8](?:\s*[,/]\s*[1-8])+")


def normalize_location(value: Any) -> Any:
    """Amendment 6: "4/8" (segments 4 and 8, as reports write "IV/VIII") becomes "4,8". Only a location made of
    segment numbers 1-8 joined by "/" or "," changes; anything else ("4a/4b", "4/8 or 5", words) is left as it is,
    so the value check still rejects it. Quotes are never touched."""
    if isinstance(value, str) and "/" in value and _SLASHED_SEGMENTS.fullmatch(value.strip()):
        return ",".join(re.findall(r"[1-8]", value))
    return value


def normalize(obj: dict[str, Any]) -> dict[str, Any]:
    """A copy with the location notation normalized; every other field, and every quote, unchanged."""
    if not isinstance(obj, dict) or "reviewed_location" not in obj:
        return obj
    return {**obj, "reviewed_location": normalize_location(obj["reviewed_location"])}


def validate(obj: dict[str, Any]) -> str | None:
    """Shape and value checks, after ``normalize``. The message names fields only, never content."""
    obj = normalize(obj)
    missing = [k for k in (*VALUE_KEYS, "quotes", "review_notes") if k not in obj]
    if missing:
        return f"missing keys: {missing}"
    if not all(isinstance(obj[k], str) for k in VALUE_KEYS) or not isinstance(obj["review_notes"], str):
        return "every value field and review_notes must be a string"
    quotes = obj["quotes"]
    if not isinstance(quotes, dict) or not all(isinstance(quotes.get(k), (str, type(None))) for k in QUOTE_KEYS):
        return f"quotes must be an object with keys {list(QUOTE_KEYS)}, each a string or null"
    presence = obj["review_presence"].strip()
    if presence not in PRESENCE:
        return "review_presence must be YES, NO or UNCLEAR"
    if presence == "UNCLEAR":
        return None
    try:
        parse_review_values(*(obj[k] for k in VALUE_KEYS))
    except ValueError as exc:
        return f"invalid values: {exc}"
    if not quotes.get("presence"):
        return "the presence quote is required for YES and NO"
    return None


def evidence_failures(obj: dict[str, Any], text: str) -> list[str]:
    """Fields whose quote is not in the report or does not show the value (empty list = all verified)."""
    obj = normalize(obj)
    presence = obj["review_presence"].strip()
    if presence == "UNCLEAR":
        return []
    values = parse_review_values(*(obj[k] for k in VALUE_KEYS))
    quotes = obj["quotes"]
    failed = []

    def check(name: str, quote_key: str, value: Any) -> None:
        quote = quotes.get(quote_key)
        found = le.locate(quote, text)
        if found is None or not le.value_in_quote(name, value, text[found.start:found.end]):
            failed.append(quote_key)

    check("has_lesion", "presence", values.has_lesion)
    if not values.has_lesion:
        return failed
    if values.lesion_count is not None:
        check("lesion_count", "count", values.lesion_count)
    if values.location_segments is not None:
        check("location_segments", "location", values.location_segments)
    if values.diameter_cm is not None:
        check("reported_dimensions_cm", "diameter", [values.diameter_cm])
    if values.attenuation is not None:
        check("attenuation", "attenuation", values.attenuation)
    return failed


def normalized_values(obj: dict[str, Any]) -> dict[str, str]:
    """Sheet values; UNCLEAR rows carry UNDOCUMENTED elsewhere (the sheet parser ignores them)."""
    if obj["review_presence"].strip() == "UNCLEAR":
        return {"review_presence": "UNCLEAR", **{k: UNDOCUMENTED for k in VALUE_KEYS[1:]}}
    obj = normalize(obj)
    return {k: obj[k].strip() for k in VALUE_KEYS}


def sheet_row(obj: dict[str, Any], failures: list[str], reviewer_id: str, reviewed_at: str) -> dict[str, str]:
    notes = obj["review_notes"].strip() or "ok"
    if failures:
        notes += f" [quote check failed: {', '.join(failures)}]"
    return {
        **normalized_values(obj),
        "evidence_quote": (obj["quotes"].get("presence") or "").strip(),
        "review_notes": notes,
        "reviewer_id": reviewer_id,
        "reviewed_at": reviewed_at,
    }


# ── batches: several reports in one request, each answered and checked on its own ──
BATCH_RULES = """\
This request holds several reports, each with a report_id. Annotate each report on its own, exactly as if it were
the only one: never carry a value, a quote or a note from one report to another. Each quote must come from the
report it belongs to.

Return one JSON object: {"rows": [{"report_id": "<as given>", <every field of the row above>}, ...]}
with one row per report.
"""

BATCH_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {"rows": {"type": "array", "items": {
        "type": "object",
        "properties": {"report_id": {"type": "string"}, **SCHEMA["properties"]},
        "required": ["report_id", *SCHEMA["required"]]}}},
    "required": ["rows"],
}


def batch_system(guidelines: str) -> str:
    return f"{system_prompt(guidelines)}\n\n---\n\n{BATCH_RULES}"


def batch_user(reports: list[tuple[str, str]]) -> str:
    return "\n\n".join(f"=== report_id: {rid} ===\n{text}" for rid, text in reports)


def adjudicator_batch_user(cases: list[tuple[str, str, dict[str, dict[str, Any]], dict[str, list[str]]]]) -> str:
    parts = [ADJUDICATION_RULES.replace("this report", "each report below"),
             "Decide each report on its own; return one row per report_id."]
    for rid, text, rows, failures in cases:
        block = [f"=== report_id: {rid} ===", f"Report:\n{text}"]
        for label, row in rows.items():
            failed = ", ".join(failures.get(label, [])) or "none"
            shown = {k: row.get(k) for k in (*VALUE_KEYS, "quotes", "review_notes")}
            block.append(f"Annotator {label} (quote check failed for: {failed}):\n{_json(shown)}")
        parts.append("\n".join(block))
    return "\n\n".join(parts)


def validate_batch(ids: list[str]):
    """Shape only: one object per report_id. Each row is validated on its own afterwards, so one bad
    row does not void the others."""
    def check(obj: dict[str, Any]) -> str | None:
        rows = obj.get("rows")
        if not isinstance(rows, list) or not all(isinstance(r, dict) for r in rows):
            return "rows must be a list of objects"
        got = [r.get("report_id") for r in rows]
        if sorted(map(str, got)) != sorted(ids):
            return f"rows must have exactly one row for each report_id: {ids}"
        return None
    return check


def split_batch(obj: dict[str, Any], ids: list[str]) -> dict[str, dict[str, Any] | None]:
    """report_id -> its row if the row is valid on its own, else None (asked again alone)."""
    rows = {str(r.get("report_id")): normalize({k: v for k, v in r.items() if k != "report_id"}) for r in obj["rows"]}
    return {rid: (rows[rid] if rid in rows and validate(rows[rid]) is None else None) for rid in ids}


__all__ = [
    "BATCH_SCHEMA", "NOT_APPLICABLE", "SCHEMA", "UNDOCUMENTED", "adjudicator_batch_user", "adjudicator_user",
    "annotator_user", "batch_system", "batch_user", "evidence_failures", "normalize", "normalize_location",
    "normalized_values", "sheet_row",
    "split_batch", "system_prompt", "validate", "validate_batch",
]
