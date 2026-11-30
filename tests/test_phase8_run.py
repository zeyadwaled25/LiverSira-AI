"""Phase 8 run script: scored fields, reference conversion and the registered decision rules (plan §6, §8)."""

from liversira_ai.nlp.metrics import wilson_interval
from scripts.nlp.transformers.extraction.phase8_run import (
    accuracy,
    decide_field,
    decide_presence,
    scored_fields,
    silver_targets,
    summary,
)

N = 100


def acc(*values: float, n: int = N) -> dict:
    """A summary() with one run per value (accuracy rounded to k/n)."""
    return summary([wilson_interval(round(v * n), n) for v in values])


def p(*values: float) -> list[dict]:
    return [{"mcnemar_exact_p": v} for v in values]


def tables(e1=None, e2=None, e3=None, paired=None):
    base_e1 = {"C1": acc(0.80), "C2": acc(0.80), "C3": acc(0.80, 0.80, 0.80), "C5": acc(0.80, 0.80, 0.80)}
    base_e2 = {"C1": acc(1.0), "C2": acc(1.0), "C3": acc(1.0, 1.0, 1.0), "C5": acc(1.0, 1.0, 1.0)}
    base_e3 = {"C1": acc(0.95), "C2": acc(0.95), "C3": acc(0.95, 0.95, 0.95), "C5": acc(0.95, 0.95, 0.95)}
    base_p = {"C1": p(1.0), "C3": p(1.0, 1.0, 1.0), "C5": p(1.0, 1.0, 1.0)}
    return ({**base_e1, **(e1 or {})}, {**base_e2, **(e2 or {})}, {**base_e3, **(e3 or {})},
            {**base_p, **(paired or {})})


def test_scored_fields():
    assert scored_fields("clean", ["count"]) == ("count", "segments", "attenuation", "diameter_cm")
    assert scored_fields("negative", ["count", "segments"]) == ("count",)
    assert scored_fields("targeted", ["diameter_cm", "count"]) == ("count", "diameter_cm")


def test_silver_targets():
    assert silver_targets({"has_lesion": False, "lesion_count": 0, "location_segments": None,
                           "diameter_cm": None, "attenuation": None})["count"] == "0"
    t = silver_targets({"has_lesion": True, "lesion_count": 12, "location_segments": [8, 4],
                        "diameter_cm": 2.5, "attenuation": "hypoattenuating"})
    assert t == {"count": "10+", "segments": [4, 8], "attenuation": "hypoattenuating", "diameter_cm": 2.5}
    assert silver_targets({"has_lesion": True, "lesion_count": None, "location_segments": None,
                           "diameter_cm": 1.0, "attenuation": None})["count"] is None


def test_accuracy_counts_abstentions():
    units = [("a", {"count": "2"}), ("b", {"count": None}), ("c", {"count": "3"})]
    run = {"a": {"count": "2"}, "b": {"count": None}, "c": {"count": None}}
    result = accuracy(units, run, "count")
    assert (result["correct"], result["n"], result["abstained"]) == (2, 3, 1)


def test_c2_stays_when_highest():
    d = decide_field(*tables(e1={"C2": acc(0.90)}))
    assert d["verdict"] == "C2"


def test_candidate_replaces_c2_only_with_every_seed_higher_and_significant():
    e1 = {"C5": acc(0.95, 0.96, 0.95)}
    assert decide_field(*tables(e1=e1, paired={"C5": p(0.01, 0.001, 0.02)}))["verdict"] == "C5"
    assert decide_field(*tables(e1=e1, paired={"C5": p(0.01, 0.20, 0.02)}))["verdict"] == "C2"


def test_one_seed_not_higher_blocks_replacement():
    e1 = {"C3": acc(0.99, 0.99, 0.80)}  # mean 0.927 is the highest, but seed 87 equals C2
    d = decide_field(*tables(e1=e1, paired={"C3": p(0.001, 0.001, 0.001)}))
    assert d["verdict"] == "C2"
    assert d["replacement"]["C3"]["higher_than_c2_every_seed"] is False


def test_control_and_clean_data_guards():
    # C5 fails control in one seed, so it is not eligible even with the best E1.
    d = decide_field(*tables(e1={"C5": acc(0.99, 0.99, 0.99)}, e2={"C5": acc(1.0, 0.97, 1.0)},
                             paired={"C5": p(0.001, 0.001, 0.001)}))
    assert d["eligibility"]["C5"]["control"] is False and d["verdict"] == "C2"
    # E3 exactly C1 - 0.01 passes; below fails.
    d = decide_field(*tables(e3={"C1": acc(0.95), "C3": acc(0.94, 0.94, 0.94), "C5": acc(0.93, 0.95, 0.95)}))
    assert d["eligibility"]["C3"]["clean_data"] is True
    assert d["eligibility"]["C5"]["clean_data"] is False


def test_not_ready_when_c2_not_eligible_and_nothing_replaces_it():
    d = decide_field(*tables(e2={"C2": acc(0.90), "C1": acc(0.90)}))
    assert d["verdict"] == "not ready"
    d = decide_field(*tables(e1={"C3": acc(0.95, 0.95, 0.95)}, e2={"C2": acc(0.90)},
                             paired={"C3": p(0.001, 0.001, 0.001)}))
    assert d["verdict"] == "C3"


def test_c1_cannot_replace_c2():
    d = decide_field(*tables(e1={"C1": acc(0.95)}, paired={"C1": p(0.001)}))
    assert d["verdict"] == "C2"


def test_ties():
    e1 = {"C3": acc(0.95, 0.95, 0.95), "C5": acc(0.95, 0.95, 0.95)}
    both = decide_field(*tables(e1=e1, paired={"C3": p(0.001, 0.001, 0.001), "C5": p(0.001, 0.001, 0.001)}))
    assert both["verdict"] == "undecided"
    one = decide_field(*tables(e1=e1, paired={"C3": p(0.001, 0.001, 0.001), "C5": p(0.3, 0.3, 0.3)}))
    assert one["verdict"] == "C3"
    none = decide_field(*tables(e1=e1))
    assert none["verdict"] == "C2"


def test_presence_rule():
    cb = {"P1": acc(0.90), "P2": acc(0.95, 0.96, 0.95)}
    test = {"P1": acc(0.95), "P2": acc(0.94, 0.95, 0.96)}
    assert decide_presence(cb, test, p(0.01, 0.01, 0.01))["verdict"] == "P2"
    assert decide_presence(cb, test, p(0.01, 0.06, 0.01))["verdict"] == "P1"
    low = {"P1": acc(0.95), "P2": acc(0.93, 0.95, 0.96)}
    assert decide_presence(cb, low, p(0.01, 0.01, 0.01))["verdict"] == "P1"
