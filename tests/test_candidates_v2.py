"""Post-Phase-8 candidates: H3 and parser-first presence (stub model output, no weights)."""

from liversira_ai.nlp.candidates_v2 import hybrid_h3, hybrid_h3_zero, parser_v1_3_features, presence_parser_first
from liversira_ai.nlp.hybrid import hybrid_h

C3 = {"has_lesion": True, "lesion_count": 3, "location_segments": [2], "derived_max_diameter_cm": 4.0,
      "attenuation": "hypoattenuating"}


def test_h3_leaves_an_unquantified_count_empty():
    parser = parser_v1_3_features("The liver shows multiple hypoattenuating lesions, the largest 3.1 cm in segment 2.")
    assert parser["count_reason"] == "unquantified"
    assert hybrid_h(parser, C3)["lesion_count"] == 3  # H takes C3's guess
    assert hybrid_h3(parser, C3)["lesion_count"] is None


def test_h3_still_fills_other_empty_fields_from_c3():
    parser = parser_v1_3_features("The liver shows a 2.0 cm lesion in segment 5.")
    out = hybrid_h3(parser, C3)
    assert out["lesion_count"] == 1 and out["location_segments"] == [5] and out["attenuation"] == "hypoattenuating"


def test_h3_no_lesion():
    out = hybrid_h3(parser_v1_3_features("No focal liver lesion."), C3)
    assert out["has_lesion"] is False and out["lesion_count"] == 0


def test_presence_parser_first():
    assert presence_parser_first(False, 0.9) is False
    assert presence_parser_first(True, 0.1) is True
    assert presence_parser_first(None, 0.6) is True and presence_parser_first(None, 0.4) is False


NO_STATEMENT = "The spleen, liver and pancreas are normal in size. The kidneys show a 2.0 cm cyst."
LIVER_REMOVED = "The spleen is normal in size. The kidneys show a 2.0 cm hypoattenuating lesion."


def zero(text, p1_present, **kw):
    return hybrid_h3_zero(parser_v1_3_features(text), C3, p1_present, **kw)


def test_zero_rule_needs_p1_absent():
    assert zero(NO_STATEMENT, False, use_c3=False, need_liver=True)["lesion_count"] == 0
    out = zero(NO_STATEMENT, True, use_c3=False, need_liver=True)
    assert out["lesion_count"] is None and out["count_reason"] == "not_mentioned_p1_present"
    assert zero(NO_STATEMENT, True, use_c3=True, need_liver=False)["lesion_count"] == 3  # C3's


def test_zero_rule_not_mentioned_is_not_absent():
    # The liver is not described: "safe" leaves the count empty and says why.
    out = zero(LIVER_REMOVED, False, use_c3=False, need_liver=True)
    assert out["lesion_count"] is None and out["count_reason"] == "liver_not_described"
    assert zero(LIVER_REMOVED, False, use_c3=False, need_liver=False)["lesion_count"] == 0


def test_zero_rule_leaves_unquantified_alone():
    text = "The liver shows multiple hypoattenuating lesions, the largest 3.1 cm in segment 2."
    out = zero(text, False, use_c3=True, need_liver=True)
    assert out["lesion_count"] is None and out["count_reason"] == "unquantified"
