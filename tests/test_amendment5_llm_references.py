"""Phase 8 Amendment 5: the LLM silver set and the LLM-written Challenge-B. No network: fake clients."""

import json
import random
import re
from pathlib import Path

import pandas as pd
import pytest

from liversira_ai.nlp import challenge_b_generation as gen
from liversira_ai.nlp import silver_set as ss
from liversira_ai.nlp.llm_extraction import CallResult
from liversira_ai.nlp.llm_json import JsonCache, call_json
from scripts.nlp.transformers.extraction import validate_challenge_b as vcb

ROOT = Path(__file__).resolve().parents[1]


class FakeClient:
    def __init__(self, model, answer):
        self.model, self.answer, self.calls = model, answer, 0

    def complete(self, system, messages, schema):
        self.calls += 1
        text = self.answer(system, messages)
        return CallResult(text=text if isinstance(text, str) else json.dumps(text), model_served=self.model,
                          stop_reason="stop")


# ── llm_json ────────────────────────────────────────────────────────────────
def test_call_json_retries_once_and_caches_valid_answers(tmp_path):
    answers = iter(["not json", '{"answer": 5}'])
    client = FakeClient("m", lambda s, m: next(answers))
    check = lambda o: None if o.get("answer") == 5 else "answer must be 5"  # noqa: E731
    cache = JsonCache(tmp_path)
    first = call_json(client, "sys", "user", {}, check, cache)
    assert first.obj == {"answer": 5} and len(first.calls) == 2 and client.calls == 2
    again = call_json(client, "sys", "user", {}, check, cache)
    assert again.from_cache and client.calls == 2


def test_call_json_error_never_quotes_the_output():
    secret = "PATIENT TEXT 12345"
    client = FakeClient("m", lambda s, m: json.dumps({"x": secret}))
    result = call_json(client, "sys", "user", {}, lambda o: "missing answer", None)
    assert result.obj is None and secret not in (result.error or "")


# ── silver set ──────────────────────────────────────────────────────────────
REPORT = ("FINDINGS: Liver: There is a 3.1 x 1.6 cm hypoattenuating lesion in segment VI. "
          "A second 8 mm lesion in segment 2. Spleen normal.")
GOOD = {
    "review_presence": "YES", "reviewed_count": "2", "reviewed_location": "6", "reviewed_diameter_cm": "3.1",
    "reviewed_attenuation": "hypoattenuating",
    "quotes": {"presence": "3.1 x 1.6 cm hypoattenuating lesion", "count": "A second 8 mm lesion",
               "location": "segment VI", "diameter": "3.1 x 1.6 cm", "attenuation": "hypoattenuating"},
    "review_notes": "ok",
}


def test_silver_validate_and_quote_check():
    assert ss.validate(GOOD) is None
    assert ss.evidence_failures(GOOD, REPORT) == []
    bad = json.loads(json.dumps(GOOD))
    bad["quotes"]["location"] = "segment VII"  # not in the report
    bad["quotes"]["diameter"] = "8 mm"  # in the report, but does not show 3.1
    assert ss.evidence_failures(bad, REPORT) == ["location", "diameter"]
    assert ss.validate({**GOOD, "review_presence": "MAYBE"})
    negative = {"review_presence": "NO", "reviewed_count": "0", **{k: "NOT_APPLICABLE" for k in ss.VALUE_KEYS[2:]},
                "quotes": {"presence": "Spleen normal"}, "review_notes": "ok"}
    assert ss.validate(negative) is None and ss.evidence_failures(negative, REPORT) == []


def _gt(study, has_lesion, count=None, segments=None, diameter=None, attenuation=None):
    largest = {"location_segments": segments, "source_diameter_cm": diameter, "attenuation": attenuation} \
        if has_lesion else None
    return json.dumps({"id": study, "ground_truth": {"has_lesion": has_lesion, "lesion_count": count if has_lesion else 0,
                                                     "largest_lesion": largest},
                       "validation": {"status": "pending", "verified_fields": [], "unverified_fields": [],
                                      "review_notes": []}})


def test_silver_pipeline_end_to_end(tmp_path, monkeypatch):
    from scripts.nlp import silver_set as script
    from scripts.nlp.llm import roles as roles_module

    data = tmp_path / "data"
    (data / "gold_set").mkdir(parents=True)
    reports = {"S1": REPORT, "S2": "Liver: No focal liver lesion. Kidneys unremarkable.",
               "S3": "Liver: A 2.0 cm hyperdense lesion in segment 4. Gallbladder normal."}
    blank = pd.DataFrame({"BDMAP ID": list(reports), "report_text": list(reports.values()),
                          **{c: "" for c in ("review_presence", "reviewed_count", "reviewed_location",
                                             "reviewed_diameter_cm", "reviewed_attenuation", "evidence_quote",
                                             "review_notes", "reviewer_id", "reviewed_at")}})
    for label in "AB":
        blank.to_csv(data / "gold_set" / f"annotation_sheet_{label}.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame({"BDMAP ID": list(reports), "split": ["test", "val", "test"],
                  "stratum": ["positive_multiple", "negative_stated", "label_conflict"]}).to_csv(
        data / "gold_set" / "gold_set_key.csv", index=False)
    (data / "ground_truth.jsonl").write_text("\n".join([
        _gt("S1", True, 2, [6], 3.1, "hypoattenuating"), _gt("S2", False),
        _gt("S3", True, 1, [5], 2.0, "hyperattenuating")]) + "\n", encoding="utf-8")

    negative = {"review_presence": "NO", "reviewed_count": "0", **{k: "NOT_APPLICABLE" for k in ss.VALUE_KEYS[2:]},
                "quotes": {"presence": "No focal liver lesion"}, "review_notes": "ok"}
    s3 = {"review_presence": "YES", "reviewed_count": "1", "reviewed_location": "4", "reviewed_diameter_cm": "2.0",
          "reviewed_attenuation": "hyperattenuating",
          "quotes": {"presence": "A 2.0 cm hyperdense lesion", "count": "A 2.0 cm hyperdense lesion",
                     "location": "segment 4", "diameter": "2.0 cm", "attenuation": "hyperdense"}, "review_notes": "ok"}
    s3_b = {**s3, "reviewed_location": "5", "quotes": {**s3["quotes"], "location": "segment 5"}}  # quote not in text

    def annotator(answers):
        def answer(system, messages):
            text = messages[-1]["content"]
            if "=== report_id: " in text:  # a batch: one row per report, keyed by its id
                blocks = re.findall(r"=== report_id: (\S+) ===\n", text)
                return {"rows": [{"report_id": rid, **answers[rid]} for rid in blocks]}
            return next(a for key, a in answers.items() if reports[key] in text)
        return answer

    clients = {
        "silver_a": FakeClient("model-a", annotator({"S1": GOOD, "S2": negative, "S3": s3})),
        "silver_b": FakeClient("model-b", annotator({"S1": GOOD, "S2": negative, "S3": s3_b})),
        "silver_adjudicator": FakeClient("model-c", annotator({"S1": GOOD, "S2": negative, "S3": s3})),
    }
    roles = {k: {"provider": "x", "model": c.model, "family": f} for (k, c), f in
             zip(clients.items(), ("f1", "f2", "f3"))}
    monkeypatch.setattr(script, "load_roles", lambda: roles)
    monkeypatch.setattr(script, "build", lambda role: next(c for c in clients.values() if c.model == role["model"]))
    monkeypatch.setattr(roles_module, "USAGE", tmp_path / "usage.jsonl")
    work, results = data / "silver_set", tmp_path / "results"
    for name, value in {
        "DATA": data, "SOURCE": {l: data / "gold_set" / f"annotation_sheet_{l}.csv" for l in "AB"},
        "KEY": data / "gold_set" / "gold_set_key.csv", "WORK": work,
        "SHEET": {l: work / f"silver_sheet_{l}.csv" for l in "AB"}, "META": {l: work / f"meta_{l}.json" for l in "AB"},
        "ADJUDICATION": work / "adjudication_sheet.csv", "ADJ_META": work / "adjudication_meta.json",
        "SILVER": data / "silver_standard.jsonl", "CACHE": JsonCache(tmp_path / "cache"),
        "FREEZE": results / "freeze.json", "AGREEMENT": results / "agreement.json",
        "SUMMARY": results / "summary.json", "FROZEN_FILES": [], "GUIDELINES": ROOT / script.GUIDELINES,
    }.items():
        monkeypatch.setattr(script, name, value)

    ns = type("NS", (), {"limit": None, "amend": None, "reason": None})
    script.cmd_freeze(ns)
    for label in "AB":
        ns.annotator = label
        script.cmd_annotate(ns)
    script.cmd_agree(ns)
    agreement = json.loads((results / "agreement.json").read_text())
    # S3: A and B disagree on location (and B's quote fails); S1, S2 agree with verified quotes.
    assert agreement["needs_adjudication"] == 1
    script.cmd_adjudicate(ns)
    script.cmd_finalize(ns)
    silver = {r["id"]: r for r in map(json.loads, (data / "silver_standard.jsonl").read_text().splitlines())}
    assert silver["S1"]["method"] == "llm_consensus" and silver["S2"]["labels"]["has_lesion"] is False
    assert silver["S3"]["method"] == "llm_adjudication" and silver["S3"]["labels"]["location_segments"] == [4]
    assert silver["S3"]["source_label_agreement"]["largest_lesion.location_segments"] is False
    summary = json.loads((results / "summary.json").read_text())
    assert summary["resolved"] == 3 and summary["unresolved"] == 0
    assert "BDMAP" not in json.dumps(summary) and "S1" not in json.dumps(summary)
    # three reports in one batch per annotator: one request each, no single-report fallback
    assert clients["silver_a"].calls == 1 and clients["silver_b"].calls == 1


# ── Challenge-B generation ──────────────────────────────────────────────────
def full_plan():
    pairs = [("count", "segments"), ("attenuation", "diameter_cm"), ("count", "attenuation"),
             ("segments", "diameter_cm")]
    plan = [{"name": "clean_plain", "category": "clean", "targets": list(gen.FIELDS), "n_items": 60,
             "min_lesions": 1, "max_lesions": 3, "description": "ordinary routine description of lesions"},
            {"name": "negative_plain", "category": "negative", "targets": ["count"], "n_items": 60,
             "min_lesions": 0, "max_lesions": 0, "description": "explicitly normal liver without lesions"}]
    plan += [{"name": f"targeted_{k}", "category": "targeted", "targets": list(pairs[k % 4]), "n_items": 20,
              "min_lesions": 1, "max_lesions": 12, "description": "a construction under test for these fields"}
             for k in range(14)]
    return plan


def test_validate_plan():
    plan = full_plan()
    assert gen.validate_plan({"subtypes": plan}) is None
    short = json.loads(json.dumps(plan))
    short[-1]["n_items"] = 10
    assert "exactly 280" in gen.validate_plan({"subtypes": short})
    one_field = json.loads(json.dumps(plan))
    for s in one_field[2:]:
        s["targets"] = ["count"]
    assert "at least 80" in gen.validate_plan({"subtypes": one_field})


def test_scene_has_a_unique_largest_lesion():
    subtype = {"min_lesions": 1, "max_lesions": 15}
    for seed in range(200):
        scene = gen.sample_scene(random.Random(seed), subtype, "s")
        sizes = [lesion["size_cm"][0] for lesion in scene["lesions"]]
        largest = [lesion for lesion in scene["lesions"] if lesion.get("largest")]
        assert len(largest) == 1 and 1 <= len(sizes) <= gen.MAX_DESCRIBED
        assert all(s <= largest[0]["size_cm"][0] / 1.15 + 0.05 for s in sizes if s != largest[0]["size_cm"][0])
        assert 0.2 <= min(sizes) and max(sizes) <= 20
        truth = gen.scene_truth(scene)
        assert truth["count"] == gen.count_class(scene["total_lesions"])
    assert gen.sample_scene(random.Random(1), subtype, "s") == gen.sample_scene(random.Random(1), subtype, "s")


def test_consistency_problems():
    scene = {"scene_id": "s", "total_lesions": 2, "lesions": [
        {"lesion": 1, "segments": [6], "size_cm": [3.1, 2.0], "attenuation": "hypoattenuating", "largest": True},
        {"lesion": 2, "segments": [2], "size_cm": [0.8, 0.5], "attenuation": "hypoattenuating"}]}
    text = "Two hypodense lesions; the dominant one in segment VI measures 31 mm, the other 8 mm in segment II."
    ok = {"count": "2", "segments": [6], "attenuation": "hypoattenuating", "diameter_cm": 3.1}
    assert gen.consistency_problems(text, ok, scene, "clean", vcb._label_errors) == []
    assert gen.consistency_problems(text, {**ok, "segments": [2]}, scene, "targeted", vcb._label_errors) == \
        ["contradicts_case:segments"]
    assert "clean_not_fully_stated" in gen.consistency_problems(text, {**ok, "count": None}, scene, "clean",
                                                                vcb._label_errors)
    assert "diameter_not_in_text" in gen.consistency_problems(text.replace("31 mm", "large"), ok, scene, "targeted",
                                                              vcb._label_errors)
    assert "mentions_instructions" in gen.consistency_problems(text + " (subtype: x)", ok, scene, "targeted",
                                                               vcb._label_errors)


def test_verifiers_never_share_the_generator_family():
    verifiers = [{"model": "g", "family": "google"}, {"model": "o", "family": "openai"},
                 {"model": "k", "family": "moonshot"}]
    assert [v["model"] for v in gen.verifier_order("openai", verifiers)] == ["g", "k"]
    assert gen.field_agreement({"count": "2", "segments": [6], "attenuation": None, "diameter_cm": 3.1},
                               {"count": "2", "segments": [6], "attenuation": None, "diameter_cm": 3.14}) == \
        dict.fromkeys(gen.FIELDS, True)


def test_label_rules_is_section_3_of_the_brief():
    rules = gen.label_rules((ROOT / "docs/nlp/challenge_b_brief.md").read_text(encoding="utf-8"))
    assert rules.startswith("## 3.") and "## 4." not in rules and "diameter_cm" in rules


def test_generation_pipeline_end_to_end(tmp_path, monkeypatch, capsys):
    from scripts.nlp.llm import roles as roles_module
    from scripts.nlp.transformers.extraction import generate_challenge_b as script

    monkeypatch.setattr(roles_module, "USAGE", tmp_path / "usage.jsonl")

    plan = full_plan()
    written: dict[str, dict] = {}
    rng = random.Random(0)
    vocab = [f"w{k}" for k in range(400)]

    def planner(system, messages):
        return {"subtypes": plan}

    def generator(system, messages):
        cases = json.loads(messages[-1]["content"].split("Cases:\n", 1)[1])
        items = []
        for scene in cases:
            labels = gen.scene_truth(scene)
            size = labels["diameter_cm"]
            filler = " ".join(rng.sample(vocab, 14))
            text = (f"Liver: no focal lesion. {filler}." if labels["count"] == "0"
                    else f"Liver: lesions as described, largest {size} cm. {filler}.")
            written[text] = labels
            items.append({"scene_id": scene["scene_id"], "text": text, "labels": labels})
        return {"items": items}

    def verifier(system, messages):
        content = messages[-1]["content"]
        if content.startswith("=== text_id: "):  # a batch: one entry per text, keyed by its id
            parts = re.split(r"=== text_id: (\S+) ===\n", content)[1:]
            return {"labels": [{"text_id": tid, **written[text.strip()]} for tid, text in zip(parts[::2], parts[1::2])]}
        return written[content.split("Text:\n", 1)[1]]

    roles = {"cb_planner": {"provider": "x", "model": "planner", "family": "moonshot"},
             "cb_generators": [{"provider": "x", "model": "gen-k", "family": "moonshot"},
                               {"provider": "x", "model": "gen-o", "family": "openai"}],
             "cb_verifiers": [{"provider": "x", "model": "ver-g", "family": "google"},
                              {"provider": "x", "model": "ver-o", "family": "openai"},
                              {"provider": "x", "model": "ver-k", "family": "moonshot"}],
             "cb_coverage": {"provider": "x", "model": "cov", "family": "google"}}
    answers = {"planner": planner, "gen-k": generator, "gen-o": generator, "ver-g": verifier, "ver-o": verifier,
               "ver-k": verifier}
    made: dict[str, FakeClient] = {}
    monkeypatch.setattr(script, "load_roles", lambda: roles)
    monkeypatch.setattr(script, "build",
                        lambda role: made.setdefault(role["model"], FakeClient(role["model"], answers[role["model"]])))
    folder = tmp_path / "challenge_b"
    splits = tmp_path / "splits.json"
    splits.write_text(json.dumps({"train": ["T1"], "val": ["V1"], "test": ["X1"]}))
    for name, value in {"FOLDER": folder, "ITEMS": folder / "challenge_b_items.jsonl",
                        "COVERAGE": folder / "challenge_b_coverage.jsonl", "FREEZE": tmp_path / "cb_freeze.json",
                        "SPLITS": splits}.items():
        monkeypatch.setattr(vcb, name, value)
    work = folder / "generation"
    for name, value in {"WORK": work, "PLAN": work / "plan.json", "CANDIDATES": work / "candidates.jsonl",
                        "BATCHES": work / "batches.jsonl", "VERDICTS": work / "verdicts.json",
                        "CACHE": JsonCache(tmp_path / "cache"), "RECORD": tmp_path / "generation.json",
                        "FROZEN_FILES": [], "BRIEF": ROOT / script.BRIEF}.items():
        monkeypatch.setattr(script, name, value)
    monkeypatch.setattr(vcb, "TAXONOMY", ROOT / "docs/nlp/extraction_train_aug_taxonomy.json")

    ns = type("NS", (), {"limit": None, "max_batches": 1000, "amend": None, "reason": None, "keep_work": False})
    script.cmd_freeze(ns)
    script.cmd_plan(ns)
    script.cmd_generate(ns)
    script.cmd_verify(ns)
    script.cmd_select(ns)
    items, errors = vcb.read_jsonl(vcb.ITEMS)
    assert not errors and len(items) == 400
    more, _ = vcb.validate_items(items, {"X1"}, {"T1", "V1"})
    assert more == []
    record = json.loads((tmp_path / "generation.json").read_text())
    assert record["generation"]["items_sha256"] == vcb.sha256(vcb.ITEMS)
    assert record["generation"]["first_verifier_full_agreement"] == 1.0
    out = capsys.readouterr().out
    assert not re.search(r"w\d{1,3} w\d{1,3}", out)  # no item text is printed
    # every text was verified in batches: about one request per five texts, no single-text fallback
    verify_calls = sum(made[m].calls for m in ("ver-g", "ver-o", "ver-k") if m in made)
    assert verify_calls <= record["generation"]["candidates"] // 5 + 4


def test_first_reads_follow_the_weights_and_never_the_generator_family():
    verifiers = [{"model": "g", "family": "google"}, {"model": "q", "family": "alibaba", "first_read_weight": 2},
                 {"model": "o", "family": "openai", "first_read_weight": 1}]
    orders = [[v["model"] for v in gen.verifier_order("google", verifiers, k)] for k in range(300)]
    assert all(set(o) == {"q", "o"} for o in orders)
    assert sum(o[0] == "q" for o in orders) == 200


@pytest.mark.parametrize("raw, expected", [
    ("4/8", "4,8"), ("4 / 8", "4,8"), ("1/3,8", "1,3,8"), ("5,6", "5,6"), ("7", "7"),
    ("4a/4b", "4a/4b"), ("4/8 or 5", "4/8 or 5"), ("4/9", "4/9"), ("right lobe/4", "right lobe/4"),
    ("UNDOCUMENTED", "UNDOCUMENTED"), ("NOT_APPLICABLE", "NOT_APPLICABLE"), (None, None),
])
def test_location_slash_normalization(raw, expected):
    assert ss.normalize_location(raw) == expected


def test_normalization_touches_the_location_value_only():
    row = {**GOOD, "reviewed_location": "4/8", "quotes": {**GOOD["quotes"], "location": "segments IV/VIII"}}
    out = ss.normalize(row)
    assert out["reviewed_location"] == "4,8" and out["quotes"]["location"] == "segments IV/VIII"
    assert ss.validate(row) is None  # accepted in a batch, no retry
    assert ss.normalized_values(row)["reviewed_location"] == "4,8"
    text = "Liver: 2.1 cm hypoattenuating lesion spanning segments IV/VIII."
    row = {**row, "quotes": {**row["quotes"], "presence": "2.1 cm hypoattenuating lesion", "count": "lesion",
                             "diameter": "2.1 cm", "attenuation": "hypoattenuating", "location": "segments IV/VIII"},
           "reviewed_count": "1", "reviewed_diameter_cm": "2.1"}
    assert ss.evidence_failures(row, text) == []
    assert ss.validate({**row, "reviewed_location": "4a/4b"})  # still rejected


def test_plan_needs_twelve_targeted_subtypes_of_at_most_thirty():
    plan = full_plan()
    assert gen.validate_plan({"subtypes": plan}) is None
    big = json.loads(json.dumps(plan))
    big[2]["n_items"], big[3]["n_items"] = 40, 0  # 0 fails the minimum first; use two edits that keep 280
    big = [s for s in big if s["n_items"]]
    assert "at most 30" in gen.validate_plan({"subtypes": big})
    few = plan[:2] + [{**s, "n_items": 28} for s in plan[2:12]]  # ten targeted subtypes of 28 = 280
    assert "at least 12" in gen.validate_plan({"subtypes": few})


def test_batch_split_keeps_valid_rows_and_drops_bad_ones():
    obj = {"rows": [{"report_id": "r1", **GOOD}, {"report_id": "r2", **GOOD, "review_presence": "MAYBE"}]}
    assert ss.validate_batch(["r1", "r2"])(obj) is None
    split = ss.split_batch(obj, ["r1", "r2"])
    assert split["r1"] is not None and split["r2"] is None
    assert ss.validate_batch(["r1", "r2", "r3"])(obj)
    labels = {"labels": [{"text_id": "t1", "count": 2, "segments": [6], "attenuation": "hypoattenuating",
                          "diameter_cm": 3.1}, {"text_id": "t2", "count": "1"}]}
    split = gen.split_verify_batch(labels, ["t1", "t2"])
    assert split["t1"]["count"] == "2" and split["t2"] is None


def test_run_pool_stops_on_a_daily_cap_and_skips_transport_errors():
    from liversira_ai.nlp.llm_extraction import DailyLimitReached
    from scripts.nlp.llm.roles import run_pool

    seen = []

    def work(unit):
        if unit == 2:
            raise TimeoutError
        if unit == 4:
            raise DailyLimitReached("cap")
        return unit

    outcome = run_pool(range(1, 4), work, lambda u, v: seen.append(v), workers=1)
    assert outcome.skipped == 1 and outcome.stopped is None and sorted(seen) == [1, 3]
    outcome = run_pool(range(4, 9), work, lambda u, v: seen.append(v), workers=1)
    assert outcome.stopped == "daily cap reached" and outcome.done == 0


def test_a_batch_too_large_for_one_request_is_asked_report_by_report(monkeypatch, tmp_path):
    from scripts.nlp import silver_set as script
    from scripts.nlp.llm import roles as roles_module

    monkeypatch.setattr(roles_module, "USAGE", tmp_path / "usage.jsonl")
    monkeypatch.setattr(script, "CACHE", JsonCache(tmp_path / "cache"))

    class TooLarge(Exception):
        status_code = 413

    def answer(system, messages):
        if "=== report_id: " in messages[-1]["content"]:
            raise TooLarge("request too large")
        return GOOD

    client = FakeClient("m", answer)
    out = script.ask_batch("t", client, "sys-batch", "sys-single", {"r1": REPORT, "r2": REPORT},
                           "=== report_id: r1 ===", lambda rid: f"Report:\n{REPORT}")
    # the rejected batch, then one single call (the second report has the same text: a cache hit)
    assert {k: v[1] for k, v in out.items()} == {"r1": "ok", "r2": "ok"} and client.calls == 2



def test_acceptance_needs_agreement_on_the_tested_fields_only():
    assert gen.tested_fields("clean", ["count"]) == list(gen.FIELDS)
    assert gen.tested_fields("negative", ["count"]) == ["count"]
    assert gen.tested_fields("targeted", ["count"]) == ["count"]
    off_target = {"count": True, "segments": False, "attenuation": False, "diameter_cm": True}
    reads = [{"verifier": "q", "agreement": off_target}]
    assert gen.decide(reads, ["count"], 2) == ("accepted", "q")  # targeted on count: segments do not matter
    assert gen.decide(reads, list(gen.FIELDS), 2) == ("second_pending", None)  # clean: every field matters
    wrong = [{"verifier": "q", "agreement": {**off_target, "count": False}},
             {"verifier": "o", "agreement": {**off_target, "count": False}}]
    assert gen.decide(wrong, ["count"], 2) == ("rejected", None)
    assert gen.decide([{"verifier": "q", "agreement": None}], ["count"], 2) == ("second_pending", None)
    second = [wrong[0], {"verifier": "o", "agreement": off_target}]
    assert gen.decide(second, ["count"], 2) == ("accepted", "o")


def test_selected_targeted_items_say_their_other_fields_are_unverified():
    plan = [{"name": "t", "category": "targeted", "targets": ["count"], "n_items": 1},
            {"name": "c", "category": "clean", "targets": list(gen.FIELDS), "n_items": 1},
            {"name": "f", "category": "targeted", "targets": list(gen.FIELDS), "n_items": 1},
            {"name": "n", "category": "negative", "targets": ["count"], "n_items": 1}]
    accepted = [{"candidate_id": "c1", "subtype": "t", "text": "a b c", "labels": {}, "generator": "g",
                 "verified_by": "q"},
                {"candidate_id": "c2", "subtype": "c", "text": "x y z", "labels": {}, "generator": "g",
                 "verified_by": "q"},
                {"candidate_id": "c3", "subtype": "f", "text": "p q r", "labels": {}, "generator": "g",
                 "verified_by": "o"},
                {"candidate_id": "c4", "subtype": "n", "text": "u v w", "labels": {}, "generator": "g",
                 "verified_by": "q"}]
    notes = {i["subtype"]: i["notes"] for i in gen.select(plan, accepted, 1).items}
    assert "on count; the other fields" in notes["t"] and "not scored" in notes["t"]
    assert "on count, segments, attenuation, diameter_cm" in notes["c"] and "not scored" not in notes["c"]
    assert "not scored" not in notes["n"]  # negative: the other labels are null by the category rule
    assert "not scored" not in notes["f"]  # a targeted item testing all four fields has no unverified field


def test_coverage_answers_need_a_basis_and_a_reason():
    fams = {"segment/roman", "count/present"}
    ok = {"coverage": "segment/roman", "basis": "family", "reason": "Roman numeral segment, as in the family."}
    assert gen.coverage_entry_error(ok, fams) is None
    assert gen.coverage_entry_error({**ok, "coverage": "new", "basis": "unsure"}, fams) is None
    assert gen.coverage_entry_error({**ok, "coverage": "new"}, fams)  # new needs no_family or unsure
    assert gen.coverage_entry_error({**ok, "basis": "unsure"}, fams)  # a family id needs basis family
    assert gen.coverage_entry_error({**ok, "coverage": "segment/arabic"}, fams)  # not in the taxonomy
    assert gen.coverage_entry_error({**ok, "reason": " "}, fams)
    batch = {"coverage": [{"item_id": "B0001", **ok}, {"item_id": "B0002", **ok, "basis": "no_family"}]}
    assert gen.validate_coverage_batch(["B0001", "B0002"])(batch) is None
    split = gen.split_coverage_batch(batch, ["B0001", "B0002"], fams)
    assert split["B0001"]["coverage"] == "segment/roman" and split["B0002"] is None
    rules = gen.COVERAGE_RULES
    assert "only after that comparison" in rules and "unsure" in rules and "no_family" in rules


def test_coverage_mixups_are_read_without_changing_their_meaning():
    fams = {"segment/roman"}
    assert gen.normalize_coverage_entry({"coverage": "new", "basis": "new", "reason": "x"})["basis"] == "unspecified"
    moved = gen.normalize_coverage_entry({"coverage": "no_family", "basis": "no_family", "reason": "x"})
    assert (moved["coverage"], moved["basis"]) == ("new", "no_family")
    assert gen.coverage_entry_error({"coverage": "unsure", "basis": "new", "reason": "x"}, fams) is None
    kept = {"coverage": "segment/roman", "basis": "family", "reason": "x"}
    assert gen.normalize_coverage_entry(kept) == kept
    assert gen.coverage_entry_error({"coverage": "segment/roman", "basis": "new", "reason": "x"}, fams)  # still wrong
