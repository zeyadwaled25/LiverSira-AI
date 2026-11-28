"""Challenge-B written by LLMs, label-first (Phase 8 Amendment 5).

The truth comes first. Code samples a *scene* (how many lesions, and each one's segments,
size and attenuation, with one marked largest). A generator model writes the liver part of a
CT report that describes the scene in the way a subtype asks for, and labels what its text
states under the brief's rules. Code then checks the labels against the scene (a stated value
may never contradict it), and a blind verifier from another model family reads the text alone
and labels it again. An item is kept only if the generator's labels, the scene and a blind
verifier all agree; a second verifier is asked when the first disagrees.

The subtypes come from a planner model that sees the brief only. Nobody who develops a
candidate writes, chooses or reads the phrasings. This module never prints item text.
"""

from __future__ import annotations

import json
import math
import random
import re
from dataclasses import dataclass
from typing import Any

FIELDS = ("count", "segments", "attenuation", "diameter_cm")
CATEGORIES = {"clean": 60, "negative": 60, "targeted": 280}
MIN_PER_SUBTYPE = 10
MIN_PER_FIELD = 80
# Amendment 6: the pilot plan put 250 of 280 targeted items in five subtypes of 50, although the prompt asked
# for many constructions. These bounds enforce that instruction by structure only, without naming any phrasing.
MAX_PER_TARGETED_SUBTYPE = 30
MIN_TARGETED_SUBTYPES = 12
SUBTYPE_RE = re.compile(r"^[a-z][a-z0-9_]{1,40}$")
ATTENUATION = ("hypoattenuating", "isoattenuating", "hyperattenuating")
ATTENUATION_WEIGHTS = (0.6, 0.2, 0.2)
SEGMENT_PAIRS = ((2, 3), (4, 5), (4, 8), (5, 6), (5, 8), (6, 7), (7, 8))
SIZE_RANGE_CM = (0.3, 20.0)
MAX_DESCRIBED = 4  # scenes with more lesions describe only some of them and give the total
DIAMETER_TOLERANCE_CM = 0.05
META_WORDS = re.compile(r"\b(scene|scene_id|subtype|labels?|diameter_cm|largest_index)\b", re.I)


def count_class(n: int) -> str:
    return str(n) if n <= 9 else "10+"


# ── 1. Plan (subtypes) ──────────────────────────────────────────────────────
PLAN_RULES = """\
You are the author of Challenge-B, described in the brief above. Before writing any item, plan your subtypes.

Return one JSON object:
{"subtypes": [{"name": "<lower_snake_case>", "category": "clean" | "negative" | "targeted",
               "targets": ["count" | "segments" | "attenuation" | "diameter_cm", ...],
               "n_items": <integer>, "min_lesions": <integer>, "max_lesions": <integer>,
               "description": "<what the items of this subtype do, concretely enough that another writer could
                               produce them: the phrasing, construction or trap being tested, and how the fields
                               it does not test are handled>"}]}

Constraints (all checked by code):
- Item totals per category: clean 60, negative 60, targeted 280. At least 10 items per subtype.
- At least 12 targeted subtypes, each with at most 30 items.
- Each field is tested by at least 80 targeted items (an item may test several fields).
- clean subtypes target all four fields; negative subtypes target ["count"] with min_lesions = max_lesions = 0.
- Other subtypes: 1 <= min_lesions <= max_lesions <= 20 (the number of liver lesions in each item's case).
  A subtype about counts of ten or more needs max_lesions of at least 10.
- Names are unique.
Choose the phrasings you expect real reports to use, as the brief asks. Spread the targeted items over many
different constructions rather than a few large subtypes.
"""

PLAN_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {"subtypes": {"type": "array", "items": {"type": "object", "properties": {
        "name": {"type": "string"}, "category": {"type": "string"},
        "targets": {"type": "array", "items": {"type": "string"}}, "n_items": {"type": "integer"},
        "min_lesions": {"type": "integer"}, "max_lesions": {"type": "integer"}, "description": {"type": "string"}},
        "required": ["name", "category", "targets", "n_items", "min_lesions", "max_lesions", "description"]}}},
    "required": ["subtypes"],
}


def validate_plan(obj: dict[str, Any]) -> str | None:
    """None if the plan meets the brief's numbers; otherwise the first problem (names only, no descriptions)."""
    subtypes = obj.get("subtypes")
    if not isinstance(subtypes, list) or not subtypes:
        return "subtypes must be a non-empty list"
    names = set()
    totals = {c: 0 for c in CATEGORIES}
    per_field = {f: 0 for f in FIELDS}
    for s in subtypes:
        if not isinstance(s, dict):
            return "each subtype must be an object"
        name = s.get("name")
        if not isinstance(name, str) or not SUBTYPE_RE.match(name):
            return "every name must be lower_snake_case, 2-41 characters"
        if name in names:
            return f"subtype name {name} is used twice"
        names.add(name)
        category, targets, n = s.get("category"), s.get("targets"), s.get("n_items")
        lo, hi = s.get("min_lesions"), s.get("max_lesions")
        if category not in CATEGORIES:
            return f"{name}: category must be clean, negative or targeted"
        if not isinstance(targets, list) or not targets or not set(targets) <= set(FIELDS) \
                or len(set(targets)) != len(targets):
            return f"{name}: targets must be distinct fields from {list(FIELDS)}"
        if not isinstance(n, int) or isinstance(n, bool) or n < MIN_PER_SUBTYPE:
            return f"{name}: n_items must be an integer of at least {MIN_PER_SUBTYPE}"
        if not all(isinstance(v, int) and not isinstance(v, bool) for v in (lo, hi)):
            return f"{name}: min_lesions and max_lesions must be integers"
        if not isinstance(s.get("description"), str) or len(s["description"].strip()) < 20:
            return f"{name}: the description must say what the items do"
        if category == "clean" and sorted(targets) != sorted(FIELDS):
            return f"{name}: a clean subtype targets all four fields"
        if category == "negative" and (targets != ["count"] or lo != 0 or hi != 0):
            return f"{name}: a negative subtype targets [\"count\"] with 0 lesions"
        if category != "negative" and not 1 <= lo <= hi <= 20:
            return f"{name}: need 1 <= min_lesions <= max_lesions <= 20"
        if category == "clean" and hi > MAX_DESCRIBED:
            return f"{name}: a clean subtype has at most {MAX_DESCRIBED} lesions so every one can be described"
        if category == "targeted" and n > MAX_PER_TARGETED_SUBTYPE:
            return f"{name}: a targeted subtype has at most {MAX_PER_TARGETED_SUBTYPE} items"
        totals[category] += n
        if category == "targeted":
            for f in targets:
                per_field[f] += n
    n_targeted = sum(s["category"] == "targeted" for s in subtypes)
    if n_targeted < MIN_TARGETED_SUBTYPES:
        return f"there are {n_targeted} targeted subtypes, there must be at least {MIN_TARGETED_SUBTYPES}"
    for category, want in CATEGORIES.items():
        if totals[category] != want:
            return f"category {category} has {totals[category]} items in total, it must have exactly {want}"
    for f, k in per_field.items():
        if k < MIN_PER_FIELD:
            return f"field {f} is tested by {k} targeted items, it must be at least {MIN_PER_FIELD}"
    return None


# ── 2. Scenes (the truth, sampled by code) ──────────────────────────────────
def _size(rng: random.Random) -> float:
    lo, hi = SIZE_RANGE_CM
    return round(math.exp(rng.uniform(math.log(lo), math.log(hi))), 1)


def _segments(rng: random.Random) -> list[int]:
    if rng.random() < 0.25:
        return list(rng.choice(SEGMENT_PAIRS))
    return [rng.randint(1, 8)]


def sample_scene(rng: random.Random, subtype: dict[str, Any], scene_id: str) -> dict[str, Any]:
    """The case an item must describe. Lesion 'largest' is unique: every other lesion is at most
    1/1.15 of its longest dimension, so 'the largest' is never a tie."""
    total = rng.randint(subtype["min_lesions"], subtype["max_lesions"])
    scene: dict[str, Any] = {"scene_id": scene_id, "total_lesions": total,
                             "liver_craniocaudal_span_cm": round(rng.uniform(13.0, 21.0), 1)}
    if total == 0:
        scene["lesions"] = []
        return scene
    described = total if total <= MAX_DESCRIBED else rng.randint(1, MAX_DESCRIBED)
    largest_size = max(_size(rng), 0.6) if described > 1 else _size(rng)
    lesions = []
    for _ in range(described - 1):
        size = _size(rng)
        while size > round(largest_size / 1.15, 1) or size < 0.2:
            size = round(rng.uniform(0.2, max(0.2, largest_size / 1.15)), 1)
        lesions.append(size)
    position = rng.randrange(described)
    lesions.insert(position, largest_size)
    scene["lesions"] = [{
        "lesion": k + 1,
        "segments": _segments(rng),
        "size_cm": [s, max(0.1, round(s * rng.uniform(0.5, 0.95), 1))] if s >= 0.4 else [s],
        "attenuation": rng.choices(ATTENUATION, ATTENUATION_WEIGHTS)[0],
        **({"largest": True} if k == position else {}),
    } for k, s in enumerate(lesions)]
    if described < total:
        scene["note"] = f"{total} liver lesions in all; only the {described} listed are described individually"
    return scene


def scene_truth(scene: dict[str, Any]) -> dict[str, Any]:
    """The labels if the text stated everything about the case."""
    if scene["total_lesions"] == 0:
        return {"count": "0", "segments": None, "attenuation": None, "diameter_cm": None}
    largest = next(lesion for lesion in scene["lesions"] if lesion.get("largest"))
    return {"count": count_class(scene["total_lesions"]), "segments": sorted(largest["segments"]),
            "attenuation": largest["attenuation"], "diameter_cm": largest["size_cm"][0]}


# ── 3. Generation ───────────────────────────────────────────────────────────
GENERATION_RULES = """\
You are the author of Challenge-B, described in the brief above, writing the items of one subtype.

For each case below, write one item: the liver part of a CT report in English, as a radiologist might write it,
describing the case in the way the subtype calls for. Then give the item's four labels under section 3 of the
brief, from what YOUR TEXT states.

- The case is the truth. Never state anything that contradicts it. You may leave a value unstated (its label is
  then null) when the subtype is about that, or for a field the item does not test.
- Sizes in the case are in cm, longest dimension first; write them in cm or mm as a report would. The lesion
  marked "largest" is the largest one: when the text states its segments, attenuation or size, those are the labels.
- If the case has more lesions than it describes, the text gives the total in the way the subtype calls for.
- Any other measurement you add (the liver span, vessels, ducts, lymph nodes, other organs) is not a lesion size.
- Category clean: state the count and all three values of the largest lesion in ordinary wording.
  Category negative: the liver has no lesion and the text says so explicitly.
- Vary sentence structure, vocabulary, lesion order and length from item to item. Do not reuse a sentence frame.
- The text never mentions the case, the labels, the subtype or these instructions.

Return one JSON object:
{"items": [{"scene_id": "<as given>", "text": "<the item>",
            "labels": {"count": "0".."9" | "10+" | null, "segments": [<int>, ...] | null,
                       "attenuation": "hypoattenuating" | "isoattenuating" | "hyperattenuating" | null,
                       "diameter_cm": <number> | null}}]}
with one entry per case, in the order given.
"""

LABELS_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {"count": {"type": ["string", "null"]},
                   "segments": {"type": ["array", "null"], "items": {"type": "integer"}},
                   "attenuation": {"type": ["string", "null"]}, "diameter_cm": {"type": ["number", "null"]}},
    "required": list(FIELDS),
}
GENERATION_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {"items": {"type": "array", "items": {"type": "object", "properties": {
        "scene_id": {"type": "string"}, "text": {"type": "string"}, "labels": LABELS_SCHEMA},
        "required": ["scene_id", "text", "labels"]}}},
    "required": ["items"],
}


def generation_user(subtype: dict[str, Any], scenes: list[dict[str, Any]]) -> str:
    shown = {k: subtype[k] for k in ("name", "category", "targets", "description")}
    return f"Subtype:\n{json.dumps(shown, indent=1)}\n\nCases:\n{json.dumps(scenes, indent=1)}"


def normalize_labels(labels: Any) -> dict[str, Any] | None:
    """Labels in the brief's exact form, or None if they cannot be read as such."""
    if not isinstance(labels, dict) or set(labels) != set(FIELDS):
        return None
    out = dict(labels)
    if isinstance(out["count"], int) and not isinstance(out["count"], bool):
        out["count"] = count_class(out["count"]) if out["count"] >= 0 else out["count"]
    if isinstance(out["segments"], list):
        if out["segments"] == []:
            out["segments"] = None
        elif all(isinstance(s, int) and not isinstance(s, bool) for s in out["segments"]):
            out["segments"] = sorted(set(out["segments"]))
    if isinstance(out["diameter_cm"], (int, float)) and not isinstance(out["diameter_cm"], bool):
        out["diameter_cm"] = round(float(out["diameter_cm"]), 1)
    if isinstance(out["attenuation"], str):
        out["attenuation"] = out["attenuation"].strip().lower()
    return out


def validate_generation(scene_ids: list[str]):
    def check(obj: dict[str, Any]) -> str | None:
        items = obj.get("items")
        if not isinstance(items, list) or [i.get("scene_id") if isinstance(i, dict) else None for i in items] != scene_ids:
            return f"items must be a list with one entry per case, scene_id in this order: {scene_ids}"
        for item in items:
            if not isinstance(item.get("text"), str) or not item["text"].strip():
                return f"{item['scene_id']}: text must be a non-empty string"
            if normalize_labels(item.get("labels")) is None:
                return f"{item['scene_id']}: labels must have exactly the keys {list(FIELDS)}"
        return None
    return check


def _numbers(text: str) -> set[float]:
    return {float(x) for x in re.findall(r"\d+(?:\.\d+)?", text)}


def consistency_problems(text: str, labels: dict[str, Any], scene: dict[str, Any], category: str,
                         label_errors) -> list[str]:
    """Why a generated item cannot be kept (empty list = consistent with its case and the brief).

    ``label_errors`` is the Challenge-B validator's label check, so both use one definition."""
    problems = list(label_errors("item", labels))
    if problems:
        return ["label_space"]
    truth = scene_truth(scene)
    if category == "clean" and (any(labels[f] is None for f in FIELDS) or labels["count"] == "0"):
        problems.append("clean_not_fully_stated")
    if category == "negative" and labels != truth:
        problems.append("negative_labels")
    if category == "targeted" and labels["count"] == "0":
        problems.append("targeted_count_zero")
    for f in FIELDS:
        value = labels[f]
        if value is None:
            continue
        if f == "diameter_cm":
            if abs(value - truth[f]) > DIAMETER_TOLERANCE_CM:
                problems.append("contradicts_case:diameter_cm")
        elif value != truth[f]:
            problems.append(f"contradicts_case:{f}")
    if labels["diameter_cm"] is not None:
        d = labels["diameter_cm"]
        if not any(abs(x - d) < 1e-9 or abs(x / 10 - d) < 1e-9 for x in _numbers(text)):
            problems.append("diameter_not_in_text")
    if not 40 <= len(text) <= 3000:
        problems.append("length")
    if META_WORDS.search(text):
        problems.append("mentions_instructions")
    return problems


# ── 4. Blind verification ───────────────────────────────────────────────────
VERIFY_RULES = """\
Read the text below: the liver part of a CT report. Give its four labels under the rules above, from what the
text states. Do not guess from medical knowledge; a value the text does not state is null.

Return one JSON object:
{"count": "0".."9" | "10+" | null, "segments": [<int>, ...] | null,
 "attenuation": "hypoattenuating" | "isoattenuating" | "hyperattenuating" | null, "diameter_cm": <number> | null}
"""


def label_rules(brief: str) -> str:
    """Section 3 of the brief (the label rules), which is all a verifier is told."""
    match = re.search(r"^## 3\..*?(?=^## 4\.)", brief, re.S | re.M)
    if not match:
        raise ValueError("the brief has no section 3")
    return match.group(0).strip()


def validate_labels(obj: dict[str, Any]) -> str | None:
    return None if normalize_labels(obj) is not None else f"the object must have exactly the keys {list(FIELDS)}"


def field_agreement(a: dict[str, Any], b: dict[str, Any]) -> dict[str, bool]:
    out = {}
    for f in FIELDS:
        x, y = a[f], b[f]
        if f == "diameter_cm" and x is not None and y is not None:
            out[f] = abs(float(x) - float(y)) <= DIAMETER_TOLERANCE_CM
        else:
            out[f] = x == y
    return out


def tested_fields(category: str, targets: list[str]) -> list[str]:
    """The fields an item is scored on (§5): all four for clean, count for negative, its targets otherwise."""
    if category == "clean":
        return list(FIELDS)
    if category == "negative":
        return ["count"]
    return list(targets)


def decide(reads: list[dict[str, Any]], tested: list[str], n_verifiers: int) -> tuple[str, str | None]:
    """Amendment 8: an item is accepted when a blind read agrees with the generator on every field the item is
    scored on. Untargeted fields are not scored (§5) and no longer decide acceptance. Returns (status,
    verifier): "accepted", "second_pending" (a second verifier may still read it) or "rejected"."""
    for read in reads:
        agreement = read.get("agreement")
        if agreement and all(agreement[f] for f in tested):
            return "accepted", read["verifier"]
    return ("second_pending" if len(reads) < min(2, n_verifiers) else "rejected"), None


def verifier_order(generator_family: str, verifiers: list[dict[str, Any]], rotation: int = 0) -> list[dict[str, Any]]:
    """The verifiers an item may have, never the generator's family, first reader first. ``rotation`` (the
    candidate's number) spreads first reads over them in proportion to each one's ``first_read_weight``
    (default 1); the second read is the next allowed verifier in the list."""
    allowed = [v for v in verifiers if v["family"] != generator_family]
    if not allowed:
        return []
    slots = [k for k, v in enumerate(allowed) for _ in range(v.get("first_read_weight", 1))]
    k = slots[rotation % len(slots)]
    return allowed[k:] + allowed[:k]


VERIFY_BATCH_RULES = """\
This request holds several texts, each with a text_id. They are unrelated: label each one on its own, from its own
words only, exactly as if it were the only text.

Return one JSON object: {"labels": [{"text_id": "<as given>", "count": ..., "segments": ..., "attenuation": ...,
"diameter_cm": ...}, ...]} with one entry per text.
"""

VERIFY_BATCH_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {"labels": {"type": "array", "items": {
        "type": "object", "properties": {"text_id": {"type": "string"}, **LABELS_SCHEMA["properties"]},
        "required": ["text_id", *FIELDS]}}},
    "required": ["labels"],
}


def verify_batch_user(texts: list[tuple[str, str]]) -> str:
    return "\n\n".join(f"=== text_id: {tid} ===\n{text}" for tid, text in texts)


def _batch_shape(key: str, id_key: str, ids: list[str]):
    def check(obj: dict[str, Any]) -> str | None:
        rows = obj.get(key)
        if not isinstance(rows, list) or not all(isinstance(r, dict) for r in rows):
            return f"{key} must be a list of objects"
        if sorted(str(r.get(id_key)) for r in rows) != sorted(ids):
            return f"{key} must have exactly one entry for each {id_key}: {ids}"
        return None
    return check


def validate_verify_batch(ids: list[str]):
    return _batch_shape("labels", "text_id", ids)


def split_verify_batch(obj: dict[str, Any], ids: list[str]) -> dict[str, dict[str, Any] | None]:
    """text_id -> its labels if they are valid on their own, else None (asked again alone)."""
    rows = {str(r.get("text_id")): normalize_labels({f: r.get(f) for f in FIELDS} if set(FIELDS) <= set(r) else None)
            for r in obj["labels"]}
    return {tid: rows.get(tid) for tid in ids}


# ── 5. Selection ────────────────────────────────────────────────────────────
def _words(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9.]+", text.lower()))


def near_duplicate(text: str, others: list[set[str]], threshold: float = 0.85) -> bool:
    words = _words(text)
    return any(len(words & o) / max(1, len(words | o)) >= threshold for o in others)


@dataclass
class Selection:
    items: list[dict[str, Any]]
    shortfall: dict[str, int]
    near_duplicates_dropped: int


def select(plan: list[dict[str, Any]], accepted: list[dict[str, Any]], seed: int) -> Selection:
    """Take n_items per subtype from the accepted candidates at random (fixed seed), skipping near
    duplicates, then number the items B0001... in a shuffled order. No candidate result is used."""
    rng = random.Random(seed)
    chosen, shortfall, dropped = [], {}, 0
    for subtype in plan:
        pool = sorted((c for c in accepted if c["subtype"] == subtype["name"]), key=lambda c: c["candidate_id"])
        rng.shuffle(pool)
        kept: list[dict[str, Any]] = []
        seen: list[set[str]] = []
        for c in pool:
            if len(kept) == subtype["n_items"]:
                break
            if near_duplicate(c["text"], seen):
                dropped += 1
                continue
            kept.append(c)
            seen.append(_words(c["text"]))
        if len(kept) < subtype["n_items"]:
            shortfall[subtype["name"]] = subtype["n_items"] - len(kept)
        chosen += [(subtype, c) for c in kept]
    rng.shuffle(chosen)
    items = [{
        "id": f"B{k:04d}",
        "category": subtype["category"],
        "subtype": subtype["name"],
        "targets": list(subtype["targets"]) if subtype["category"] == "targeted"
        else (["count"] if subtype["category"] == "negative" else list(FIELDS)),
        "text": c["text"],
        "labels": c["labels"],
        "base_id": None,
        "notes": f"LLM-generated (Phase 8 Amendment 5): written by {c['generator']}, "
                 f"verified blind by {c['verified_by']} on "
                 f"{', '.join(tested_fields(subtype['category'], subtype['targets']))}"
                 + ("" if subtype["category"] != "targeted" or set(subtype["targets"]) == set(FIELDS) else
                    "; the other fields are the generator's labels, not verified and not scored (Amendment 8)"),
    } for k, (subtype, c) in enumerate(chosen, start=1)]
    return Selection(items, shortfall, dropped)


# ── 6. Coverage (after the items are frozen) ────────────────────────────────
COVERAGE_RULES = """\
Above is the Train-aug taxonomy. Below is a Challenge-B item and the field(s) it tests. Mark it as the taxonomy says,
in three steps:

1. Take the families whose "Fields it carries" include a tested field. Compare each one's construction with the
   wording the item uses for that field.
2. If one family's construction is the one the item uses (other values, numbers or surrounding words are fine), give
   that family id exactly as written. If the item tests several fields, mark the first tested field that a family
   describes.
3. Give "new" only after that comparison: "no_family" if no family describes the construction, or "unsure" if you
   cannot decide (the taxonomy counts unsure as new).

Return one JSON object:
{"coverage": "<family id>" | "new", "basis": "family" | "no_family" | "unsure",
 "reason": "<one short sentence: which family construction the wording matches, or why none does>"}
"""


COVERAGE_BATCH_RULES = """\
This request holds several items, each with an item_id. Mark each one on its own, with the three steps above.

Return one JSON object: {"coverage": [{"item_id": "<as given>", "coverage": ..., "basis": ..., "reason": ...}, ...]}
with one entry per item.
"""

_COVERAGE_ITEM = {"coverage": {"type": "string"}, "basis": {"type": "string"}, "reason": {"type": "string"}}
COVERAGE_SCHEMA: dict[str, Any] = {"type": "object", "properties": dict(_COVERAGE_ITEM),
                                   "required": ["coverage", "basis", "reason"]}
COVERAGE_BATCH_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {"coverage": {"type": "array", "items": {"type": "object", "properties": {
        "item_id": {"type": "string"}, **_COVERAGE_ITEM}, "required": ["item_id", "coverage", "basis", "reason"]}}},
    "required": ["coverage"],
}


def normalize_coverage_entry(entry: Any) -> Any:
    """Amendment 9 correction: two mix-ups seen in the run, read without changing their meaning.
    "no_family" or "unsure" written as the coverage value is "new" with that basis; "new" written as the basis of
    a "new" answer is "new" with basis "unspecified" (the taxonomy counts every kind of new the same)."""
    if not isinstance(entry, dict):
        return entry
    entry = dict(entry)
    if entry.get("coverage") in {"no_family", "unsure"} and entry.get("basis") in {None, "", "new", entry["coverage"]}:
        entry["basis"], entry["coverage"] = entry["coverage"], "new"
    if entry.get("coverage") == "new" and entry.get("basis") in {None, "", "new"}:
        entry["basis"] = "unspecified"
    return entry


def coverage_entry_error(entry: Any, families: set[str]) -> str | None:
    """One coverage answer (after ``normalize_coverage_entry``): a family id with basis "family", or "new" with
    basis "no_family", "unsure" or "unspecified"."""
    entry = normalize_coverage_entry(entry)
    if not isinstance(entry, dict):
        return "each answer must be an object"
    value, basis = entry.get("coverage"), entry.get("basis")
    if value != "new" and value not in families:
        return "coverage must be a family id from the taxonomy or \"new\""
    new_bases = {"no_family", "unsure", "unspecified"}
    if (value == "new") != (basis in new_bases) or basis not in {"family"} | new_bases:
        return "basis must be \"family\" for a family id, and \"no_family\" or \"unsure\" for \"new\""
    if not isinstance(entry.get("reason"), str) or not entry["reason"].strip():
        return "reason must be a short sentence"
    return None


def coverage_user(item: dict[str, Any]) -> str:
    return f"Tested field(s): {', '.join(item['targets'])}\n\nItem:\n{item['text']}"


def coverage_batch_user(items: list[dict[str, Any]]) -> str:
    return "\n\n".join(f"=== item_id: {i['id']} ===\n{coverage_user(i)}" for i in items)


def validate_coverage(families: set[str]):
    return lambda obj: coverage_entry_error(obj, families)


def validate_coverage_batch(ids: list[str]):
    return _batch_shape("coverage", "item_id", ids)


def split_coverage_batch(obj: dict[str, Any], ids: list[str], families: set[str]) -> dict[str, dict[str, Any] | None]:
    """item_id -> its answer if valid on its own, else None (asked again alone)."""
    rows = {str(r.get("item_id")): normalize_coverage_entry(r) for r in obj["coverage"] if isinstance(r, dict)}
    return {i: ({k: rows[i][k] for k in ("coverage", "basis", "reason")}
                if i in rows and coverage_entry_error(rows[i], families) is None else None) for i in ids}
