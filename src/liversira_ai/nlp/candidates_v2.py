"""Candidates after Phase 8, for the next registered evaluation. Not frozen, not routed.

Phase 8's frozen code (``hybrid``, ``baseline``, ``parser_v1_2``) is not changed:
these build on it.

- ``parser_v1_3_features``: parser v1.3 in the parser feature form, plus the
  fields it borrowed from another lesion (M4), its count reason and presence reason.
- ``hybrid_h3``: hybrid H, except that a lesion statement with no number
  ("multiple", "several") leaves the count empty instead of taking C3's guess.
  On Challenge-A ``count/unquantified`` H scored 20/50 and H3 50/50
  (results/nlp/candidates_v2/dev_check.md).
- ``hybrid_h3_zero``: H3 plus "no lesion statement and P1 says none means
  count 0", in three variants measured by
  scripts/nlp/transformers/extraction/zero_rule_dev.py. A first version
  without P1 was dropped on parser v1.3's early rules (it lowered Challenge-A
  count); M11, M12 and the OCR repair since removed those misses.
- ``presence_parser_first``: the parser's presence where it gives one, P1's
  otherwise. Parser v1.1 was right on all 400 Challenge-B items and on every
  Test report it answered.
"""

from typing import Any

from liversira_ai.nlp import parser_v1_3
from liversira_ai.nlp.baseline import extract_liver_lesion_features
from liversira_ai.nlp.hybrid import FIELDS, NO_LESION


def parser_v1_3_features(text: str | None) -> dict[str, Any]:
    parsed: list[parser_v1_3.ParsedLiverReport] = []

    def parse(t: str | None, **kwargs: Any) -> parser_v1_3.ParsedLiverReport:
        parsed.append(parser_v1_3.parse_liver_report(t, **kwargs))
        return parsed[-1]

    features = extract_liver_lesion_features(text, parse=parse)
    features["borrowed_fields"] = list(parsed[0].borrowed_fields)
    features["count_reason"] = parsed[0].count_reason
    features["presence_reason"] = parsed[0].presence_reason
    # Liver-only input (parser M7): the liver is described when there is any text at all.
    features["liver_described"] = bool((text or "").strip())
    return features


def hybrid_h3(parser: dict[str, Any], model: dict[str, Any]) -> dict[str, Any]:
    """H on ``parser_v1_3_features``; ``borrowed_fields`` passes through for scoring."""
    if parser["has_lesion"] is False:
        return {**NO_LESION, "borrowed_fields": []}
    out: dict[str, Any] = {"has_lesion": True, "borrowed_fields": list(parser.get("borrowed_fields", []))}
    for f in FIELDS:
        if parser[f] is not None:
            out[f] = parser[f]
        elif f == "lesion_count" and parser.get("count_reason") == "unquantified":
            out[f] = None
        else:
            out[f] = model.get(f)
    return out


def hybrid_h3_zero(
    parser: dict[str, Any], model: dict[str, Any], p1_present: bool, *, use_c3: bool, need_liver: bool
) -> dict[str, Any]:
    """H3 plus a zero rule for reports with no liver lesion statement (``not_mentioned``).

    - ``need_liver`` and the liver is not described: count empty, reason
      ``liver_not_described`` ("not mentioned" is not "not there").
    - P1 says no lesion: count 0.
    - P1 says lesion: C3's count if ``use_c3``, else empty with reason
      ``not_mentioned_p1_present``.
    An ``unquantified`` count never reaches this rule: it needs a lesion statement.
    """
    out = {**hybrid_h3(parser, model), "count_reason": parser.get("count_reason")}
    if parser.get("presence_reason") != "not_mentioned":
        return out
    if need_liver and not parser.get("liver_described"):
        out["lesion_count"], out["count_reason"] = None, "liver_not_described"
    elif not p1_present:
        out["lesion_count"], out["count_reason"] = 0, "not_mentioned_p1_absent"
    elif not use_c3:
        out["lesion_count"], out["count_reason"] = None, "not_mentioned_p1_present"
    return out


def presence_parser_first(parser_has_lesion: bool | None, p1_probability: float, threshold: float = 0.5) -> bool:
    return parser_has_lesion if parser_has_lesion is not None else p1_probability >= threshold
