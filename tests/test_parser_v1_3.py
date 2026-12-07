"""Parser v1.3: rules M1-M13, on hand-written reports (no dataset item)."""

import pytest

from liversira_ai.nlp import parser_v1_2, parser_v1_3


def largest(parse, text):
    r = parse(text, include_broad_attenuation_fallback=True)
    return r.location_segments, r.derived_max_diameter_cm


CASES = [
    # M1: listing clauses after ";" carry no lesion word.
    ("The liver is normal in size. Four hypoattenuating lesions are noted, measuring 1.5 cm for segment 2; 3.7 cm for segment 4; "
     "4.7 cm for segment 4; and 5.4 cm for segment 3.", ([3], 5.4), ([2], 1.5)),
    # M1: "One ... The other ..." sentences.
    ("Two liver lesions are seen. One in segment 3 measures 12 mm. The other in segment 8 measures 3.4 cm.",
     ([8], 3.4), (None, None)),
    # M2: size before segment, two lesions in one clause.
    ("Two hypodense liver lesions. A 1.0 cm lesion in segment 2 and a 5.0 cm lesion in segment 6.",
     ([6], 5.0), ([2], 5.0)),
    # M3: "the largest" of the smaller lesions is not the largest lesion.
    ("There is a large hypoattenuating liver mass in hepatic segment 4/5/8, measuring 6.6 x 3.5 cm. "
     "Additionally, there are five smaller hypoattenuating liver lesions present, with the largest "
     "measuring 1.7 x 1.3 cm.", ([4, 5, 8], 6.6), ([4, 5, 8], 1.7)),
]


@pytest.mark.parametrize("text, v13, v12", CASES)
def test_multi_lesion_rules(text, v13, v12):
    assert largest(parser_v1_3.parse_liver_report, text) == v13
    assert largest(parser_v1_2.parse_liver_report, text) == v12  # the frozen v1.2 behaviour, for contrast


def test_listing_clause_needs_a_segment_or_an_opener():
    # A size after a lesion statement, with no segment and no "one/other" opener, is not a lesion (M1).
    text = "A 2.0 cm hypoattenuating lesion is seen in segment 5 of the liver. A 3 cm gallstone is noted."
    assert largest(parser_v1_3.parse_liver_report, text) == ([5], 2.0)


def test_borrowed_value_is_flagged_not_changed():
    # M4: the largest lesion has no segment; segment 4 belongs to another lesion.
    text = ("The liver is normal. One hyperattenuating lesion is present (7.4 x 5.0 cm). "
            "A 3.4 x 2.7 cm lesion is present in segment 4.")
    r = parser_v1_3.parse_liver_report(text, include_broad_attenuation_fallback=True)
    assert r.location_segments == [4] and r.borrowed_fields == ["location_segments"]
    # A group statement describes every lesion: nothing is borrowed.
    text = "The liver is normal. Four hypoattenuating lesions are noted, measuring 1.5 cm for segment 2; 5.4 cm for segment 3."
    r = parser_v1_3.parse_liver_report(text, include_broad_attenuation_fallback=True)
    assert r.attenuation == "hypoattenuating" and r.borrowed_fields == []


@pytest.mark.parametrize("text, count", [
    # M5: lesions one by one, no "another".
    ("The liver is normal. A hypoattenuating lesion measuring 2.1 x 1.2 cm occupies segment 2. "
     "Separately, a 0.4 x 0.3 cm lesion occupies segment 4.", 2),
    # M5: same sizes in different segments are two lesions; units on both numbers are one lesion.
    ("The liver is normal. A 0.8 x 0.7 cm lesion is in segment 6. A 0.8 x 0.7 cm lesion is in segment 3.", 2),
    ("The liver is normal. An isoattenuating lesion of 2.9 cm by 2.0 cm is present in segment 7.", 1),
    # M5: a restatement with a garbled impression header is not a second lesion.
    ("The patient has a liver mass in hepatic 5egment 7/8, measuring 5.7 x 5.0 cm. "
     "IMPRESSINO: A large liver mass in hepatic segment 7/8, measuring 5.7 x 5.0 cm.", 1),
    # M6.
    ("The liver is normal. The lesion count is 3, all hypoattenuating lesions with the largest of 8.7 x 5.9 cm.", 3),
    # M7: a colon mass after a liver lesion is not a liver lesion.
    ("However, a hyperattenuating liver lesion is identified in hepatic segment 5, measuring 1.8 x 1.6 cm. "
     "In the colon, a large hyperattenuating mass was identified, measuring 7.3 x 4.9 cm.", 1),
])
def test_count_rules(text, count):
    assert parser_v1_3.parse_liver_report(text).lesion_count == count


def test_colon_mass_is_not_the_largest_liver_lesion():
    text = ("However, a hyperattenuating liver lesion is identified in hepatic segment 5, measuring 1.8 x 1.6 cm. "
            "In the colon, a large hyperattenuating mass was identified, measuring 7.3 x 4.9 cm.")
    assert largest(parser_v1_3.parse_liver_report, text) == ([5], 1.8)


def test_versions():
    assert parser_v1_2.PARSER_VERSION == "1.2.0" and parser_v1_3.PARSER_VERSION == "1.3.0"


def test_smallest_one_opens_the_lesion_list():
    # M8: no lesion word in the first clause of the list.
    text = ("The liver is normal in size. Three hypoattenuating liver lesions are seen. The smallest one, within segment 8, is 1.9 x 1.5 cm. "
            "The second one, within segment 3, is 3.0 x 2.0 cm. The largest one, within segment 6, is 5.1 x 4.0 cm.")
    r = parser_v1_3.parse_liver_report(text, include_broad_attenuation_fallback=True)
    assert (r.lesion_count, r.location_segments, r.derived_max_diameter_cm) == (3, [6], 5.1)


def test_dominant_one():
    text = ("The liver is normal in size. Two hypoattenuating hepatic masses are seen. The dominant one lies in "
            "hepatic segment 4 and measures 1.6 x 1.0 cm. The other lesion is located in hepatic segment 7, measuring 1.2 x 0.9 cm.")
    assert largest(parser_v1_3.parse_liver_report, text) == ([4], 1.6)


def test_ocr_repair_keeps_evidence_verbatim():
    # M9: damaged key words are read; evidence still quotes the input as written.
    text = "The lievr is normal in size. A hyeprattenuating leslon measuring 2.0 cm is present in segmcnt 6."
    r = parser_v1_3.parse_liver_report(text, include_broad_attenuation_fallback=True)
    assert (r.attenuation, r.location_segments) == ("hyperattenuating", [6])
    assert {"lievr", "hyeprattenuating", "leslon", "segmcnt"} <= set(r.repaired_words)
    for e in r.evidence:
        assert text[e.start:e.end] == e.text


@pytest.mark.parametrize("word", ["Additionally", "4a", "3rd", "live", "liter", "measured"])
def test_ocr_repair_leaves_real_words_alone(word):
    assert parser_v1_3._repair_word(word) is None


@pytest.mark.parametrize("phrase, level", [
    # M10.
    ("a low-attenuation liver lesion", "hypoattenuating"),
    ("a liver lesion of lower attenuation than the surrounding liver parenchyma", "hypoattenuating"),
    ("a high-density liver lesion", "hyperattenuating"),
    ("a liver lesion of attenuation similar to the surrounding liver parenchyma", "isoattenuating"),
])
def test_attenuation_in_words(phrase, level):
    text = f"The liver is normal in size. However, {phrase} is identified in hepatic segment 3, measuring 2.0 x 1.5 cm."
    assert parser_v1_3.parse_liver_report(text).attenuation == level


def test_lesion_after_an_organ_list_is_the_livers():
    # M11.
    text = "The spleen, liver, and pancreas are normal in size. A hypoattenuating lesion of 4.3 x 2.2 cm is present in segment 7."
    r = parser_v1_3.parse_liver_report(text)
    assert r.presence is True and r.attenuation == "hypoattenuating"
    # No segment: still not read as the liver's.
    text = "The spleen, liver, and pancreas are normal in size. A 2.0 cm lesion is present."
    assert parser_v1_3.parse_liver_report(text).presence is None


def test_unremarkable_liver_then_a_lesion():
    # M12.
    text = ("The liver is also unremarkable, with a mean HU value of 102.2. However, a small hypoattenuating liver lesion "
            "is identified in hepatic segment 6, measuring 1.0 x 0.9 cm.")
    r = parser_v1_3.parse_liver_report(text)
    assert r.presence is True and r.lesion_count == 1
    text = "No focal liver lesion is seen. A 1.0 cm hypoattenuating liver lesion is identified in hepatic segment 6."
    assert parser_v1_3.parse_liver_report(text).presence is None


def test_cyst_size_in_the_same_sentence():
    # M13.
    text = ("The liver is also normal in size. An 8.2 cm cyst is seen in the pancreatic tail, and a hyperattenuating "
            "liver lesion measuring 5.0 x 3.1 cm is identified in hepatic segment 8.")
    assert largest(parser_v1_3.parse_liver_report, text) == ([8], 5.0)


def test_lesion_in_a_liver_lobe_after_an_organ_list():
    # M11.
    text = "The spleen, liver, and pancreas are all normal in size. A hyperattenuating lesion of 7.0 x 4.0 cm is present within the right lobe."
    r = parser_v1_3.parse_liver_report(text)
    assert r.presence is True and r.lesion_count == 1


@pytest.mark.parametrize("word, fixed", [("segrnent", "segment"), ("tumos", "tumors"), ("focsu", "focus"), ("fcoi", "foci")])
def test_ocr_repair_more_forms(word, fixed):
    assert parser_v1_3._repair_word(word) == fixed


def test_unremarkable_liver_containing_a_lesion():
    # M12, one clause.
    text = "The liver is unremarkable, with a mean HU value of 59.2, and contains a hyperattenuating lesion in hepatic segment 5, measuring 4.3 cm."
    assert parser_v1_3.parse_liver_report(text).presence is True
    # Another organ's lesion: still a normal liver.
    text = "The liver and kidneys are otherwise unremarkable, except for the presence of three hypoattenuating kidney lesions."
    assert parser_v1_3.parse_liver_report(text).presence is False


@pytest.mark.parametrize("place", ["the right lower lobe", "the right upper lobe", "the right middle lobe",
                                   "the right lobe of the lung", "the left lobe of the thyroid"])
def test_other_organs_lobes_are_not_the_liver(place):
    text = f"The spleen, liver, and pancreas are normal in size. A 2.0 cm nodule is present in {place}."
    assert parser_v1_3.parse_liver_report(text).presence is None


def test_repairs_point_into_the_input():
    text = "The liver is normal. A hyeprattenuating lesion of 2.0 cm is in segmcnt 6."
    r = parser_v1_3.parse_liver_report(text)
    assert [(x.original, x.replacement) for x in r.repairs] == [("hyeprattenuating", "hyperattenuating"), ("segmcnt", "segment")]
    assert all(text[x.start:x.end] == x.original for x in r.repairs)


def test_v1_3_is_frozen():
    # No new rules before the held-out result: a change here needs a new freeze, on purpose.
    from scripts.nlp.transformers.extraction.freeze_v1_3 import check
    assert check() == []
