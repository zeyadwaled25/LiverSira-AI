"""Write Challenge-B with LLMs, label-first, so that nobody on the team sees it (Phase 8 Amendment 5).

    python -m scripts.nlp.transformers.extraction.generate_challenge_b freeze     # fix models, prompts, seed; commit
    python -m scripts.nlp.transformers.extraction.generate_challenge_b plan       # planner model -> subtypes
    python -m scripts.nlp.transformers.extraction.generate_challenge_b generate   # cases (code) -> items (generators)
    python -m scripts.nlp.transformers.extraction.generate_challenge_b verify     # blind verifiers, other families
    python -m scripts.nlp.transformers.extraction.generate_challenge_b select     # writes challenge_b_items.jsonl
    python -m scripts.nlp.transformers.extraction.generate_challenge_b status

Repeat generate and verify until select reports no shortfall (every step resumes after a daily cap).
Then freeze the items with the validator (step 1 of the brief), and after that:

    python -m scripts.nlp.transformers.extraction.generate_challenge_b coverage   # challenge_b_coverage.jsonl

and freeze coverage with the validator (step 2). The models see the brief (planner, generators), the
label rules of the brief (verifiers) or the taxonomy (coverage, after the items are frozen). They never
see parser code, training data, Challenge Sets v1-v3 or predictions, and no candidate is ever run.
Several cases, texts or items go in one request (annotation_roles.json, settings.batch); each is checked
and kept on its own, and one that is missing or invalid is asked again alone.
This script prints subtype names and counts only, never item text, plan descriptions or labels.
"""

import argparse
import json
import math
import random
import sys
from collections import Counter
from datetime import date
from pathlib import Path
from typing import Any

from liversira_ai.common.provenance import git_commit
from liversira_ai.nlp import challenge_b_generation as gen
from liversira_ai.nlp.llm_json import JsonCache, sha256_str
from scripts.nlp.llm.roles import build, call, load_roles, load_settings, report_outcome, run_pool
from scripts.nlp.transformers.extraction import validate_challenge_b as vcb
from scripts.nlp.transformers.extraction.freeze_candidates import freeze_hash

BRIEF = Path("docs/nlp/challenge_b_brief.md")
WORK = vcb.FOLDER / "generation"  # untracked, like the items
PLAN = WORK / "plan.json"
CANDIDATES = WORK / "candidates.jsonl"
BATCHES = WORK / "batches.jsonl"
VERDICTS = WORK / "verdicts.json"
CACHE = JsonCache(Path("data/processed/nlp/llm_cache/challenge_b"))
RECORD = Path("results/nlp/phase8/challenge_b_generation.json")  # no text; commit it
SEED = 20261124
OVERSAMPLE = 1.3
FROZEN_FILES = [
    BRIEF,
    vcb.TAXONOMY,
    Path("src/liversira_ai/nlp/challenge_b_generation.py"),
    Path("src/liversira_ai/nlp/llm_json.py"),
    Path("scripts/nlp/transformers/extraction/generate_challenge_b.py"),
    Path("scripts/nlp/transformers/extraction/validate_challenge_b.py"),
    Path("scripts/nlp/llm/roles.py"),
    Path("scripts/nlp/llm/annotation_roles.json"),
]
ROLE_NAMES = ("cb_planner", "cb_generators", "cb_verifiers", "cb_coverage")


def load_json(path: Path, default: Any = None) -> Any:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else default


def save_json(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def append_jsonl(rows: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)


def roles_used() -> dict[str, Any]:
    roles = load_roles()
    return {name: roles[name] for name in ROLE_NAMES}


def batch_size(step: str) -> int:
    return load_settings()["batch"][step]


def workers_for(roles: list[dict[str, Any]]) -> int:
    per_provider = load_settings()["workers"]
    return sum(per_provider.get(p, 1) for p in {r["provider"] for r in roles})


def brief() -> str:
    return BRIEF.read_text(encoding="utf-8")


def prompts() -> dict[str, str]:
    verify = f"{gen.label_rules(brief())}\n\n---\n\n{gen.VERIFY_RULES}"
    coverage = (f"{vcb.TAXONOMY.with_suffix('.md').read_text(encoding='utf-8').strip()}\n\n---\n\n"
                f"{gen.COVERAGE_RULES}")
    return {
        "plan_system": f"{brief().strip()}\n\n---\n\n{gen.PLAN_RULES}",
        "generation_system": f"{brief().strip()}\n\n---\n\n{gen.GENERATION_RULES}",
        "verify_system": verify,
        "verify_batch_system": f"{verify}\n\n---\n\n{gen.VERIFY_BATCH_RULES}",
        "coverage_system": coverage,
        "coverage_batch_system": f"{coverage}\n\n---\n\n{gen.COVERAGE_BATCH_RULES}",
    }


def interleave(groups: list[list[Any]]) -> list[Any]:
    """Round-robin across groups, so every provider's queue moves from the start of a run."""
    out = []
    for k in range(max((len(g) for g in groups), default=0)):
        out += [g[k] for g in groups if k < len(g)]
    return out


# ── freeze ──────────────────────────────────────────────────────────────────
def cmd_freeze(args: argparse.Namespace) -> None:
    previous = None
    if RECORD.exists():
        if not args.amend or not args.reason:
            sys.exit(f"{RECORD} exists; re-freeze only with --amend N --reason \"...\" after amending the plan")
        if f"### Amendment {args.amend} " not in Path("docs/nlp/phase8_analysis_plan.md").read_text(encoding="utf-8"):
            sys.exit(f"the analysis plan has no Amendment {args.amend}")
        if (PLAN.exists() or CANDIDATES.exists()) and not args.keep_work:
            sys.exit(f"{WORK} still holds items made under the old set-up; archive them first (Amendment 6), "
                     "or pass --keep-work if the amendment keeps them (Amendment 8)")
        old = load_json(RECORD)
        previous = {"amendment": old.get("amendment"), "git_commit": old["git_commit"], "frozen_on": old["frozen_on"],
                    "record_sha256": sha256_str(RECORD.read_text(encoding="utf-8")), "record": old}
    items_frozen = load_json(vcb.FREEZE)
    if items_frozen is not None and (items_frozen["coverage"] is not None or not args.keep_work or previous is None):
        sys.exit("Challenge-B is frozen; only the coverage set-up may be re-frozen, with --amend N --keep-work, "
                 "before the coverage freeze (Amendment 9)")
    roles = roles_used()
    for g in roles["cb_generators"]:
        if len(gen.verifier_order(g["family"], roles["cb_verifiers"])) < 2:
            sys.exit(f"generator {g['model']} needs two verifiers of other families")
    if any(r["family"] == "nvidia" for r in roles["cb_generators"] + roles["cb_verifiers"] + [roles["cb_planner"]]):
        sys.exit("Nemotron's family (R1) may not write or select Challenge-B items (Amendment 5)")
    record = {
        "schema_version": "1.0",
        "purpose": "Phase 8 Amendment 5: Challenge-B written by LLMs, label-first; no team member reads it",
        "frozen_on": date.today().isoformat(),
        "git_commit": git_commit(),
        "seed": SEED,
        "oversample": OVERSAMPLE,
        "roles": roles,
        "settings": load_settings(),
        "generator_families": sorted({g["family"] for g in roles["cb_generators"]}),
        "prompts_sha256": {k: sha256_str(v) for k, v in prompts().items()},
        "files_sha256": {f.as_posix(): freeze_hash(f) for f in FROZEN_FILES},
        "amendment": args.amend or 5,
        "amendment_reason": args.reason,
        "previous": previous,
        "kept_work_sha256": {p.name: sha256_str(p.read_text(encoding="utf-8"))
                             for p in (PLAN, CANDIDATES, BATCHES, VERDICTS) if p.exists()} if args.keep_work else None,
        # After the items freeze the selection is final: its record is carried over unchanged (Amendment 9).
        "generation": previous["record"]["generation"] if items_frozen is not None else None,
        "coverage_run": None,
    }
    save_json(record, RECORD)
    print(f"Frozen -> {RECORD}. Commit it before running plan.")


def check_freeze() -> dict[str, Any]:
    record = load_json(RECORD)
    if record is None:
        sys.exit("run `freeze` first and commit the record (Amendment 5: set-up fixed before any item exists)")
    changed = [f for f, h in record["files_sha256"].items() if freeze_hash(Path(f)) != h]
    current = {k: sha256_str(v) for k, v in prompts().items()}
    if changed or record["roles"] != roles_used() or record["prompts_sha256"] != current \
            or record["settings"] != load_settings():
        sys.exit(f"the generation set-up changed after the freeze: {changed or 'roles, settings or prompts'}")
    return record


def check_not_frozen() -> None:
    if vcb.FREEZE.exists():
        sys.exit("Challenge-B items are frozen; generation steps may not run any more")


# ── plan ────────────────────────────────────────────────────────────────────
def cmd_plan(_: argparse.Namespace) -> None:
    check_freeze()
    check_not_frozen()
    if PLAN.exists():
        sys.exit(f"{PLAN} exists; the plan is fixed")
    client = build(load_roles()["cb_planner"])
    for attempt in range(1, 4):
        user = "Write your subtype plan now." + (f" (attempt {attempt})" if attempt > 1 else "")
        result = call("cb_plan", client, prompts()["plan_system"], user, gen.PLAN_SCHEMA, gen.validate_plan, CACHE)
        if result.obj is not None:
            break
        print(f"attempt {attempt}: no valid plan ({result.error})")
    else:
        sys.exit("the planner gave no valid plan in three attempts")
    save_json({"planner": client.model, "subtypes": result.obj["subtypes"]}, PLAN)
    _print_plan(result.obj["subtypes"])


def _print_plan(subtypes: list[dict[str, Any]]) -> None:
    for s in subtypes:
        print(f"  {s['category']:9} {s['name']:42} n={s['n_items']:3}  targets={','.join(s['targets'])}")
    per_field = {f: sum(s["n_items"] for s in subtypes if s["category"] == "targeted" and f in s["targets"])
                 for f in gen.FIELDS}
    print(f"{len(subtypes)} subtypes; targeted items per field: {per_field}")


def load_plan() -> list[dict[str, Any]]:
    plan = load_json(PLAN)
    if plan is None:
        sys.exit("run plan first")
    return plan["subtypes"]


# ── generate ────────────────────────────────────────────────────────────────
def progress(plan: list[dict[str, Any]]) -> dict[str, dict[str, int]]:
    candidates, verdicts = read_jsonl(CANDIDATES), load_json(VERDICTS, {})
    out = {}
    for s in plan:
        mine = [c for c in candidates if c["subtype"] == s["name"]]
        consistent = [c for c in mine if not c["problems"]]
        accepted = sum(verdicts.get(c["candidate_id"], {}).get("status") == "accepted" for c in consistent)
        pending = sum(verdicts.get(c["candidate_id"], {}).get("status", "pending") in {"pending", "second_pending"}
                      for c in consistent)
        out[s["name"]] = {"n_items": s["n_items"], "generated": len(mine), "consistent": len(consistent),
                          "accepted": accepted, "pending_verification": pending}
    return out


def cmd_generate(args: argparse.Namespace) -> None:
    record = check_freeze()
    check_not_frozen()
    plan = load_plan()
    generators = load_roles()["cb_generators"]
    clients = {g["model"]: build(g) for g in generators}
    system = prompts()["generation_system"]
    size = batch_size("cb_generate")
    done_batches = Counter(b["subtype"] for b in read_jsonl(BATCHES))
    state = progress(plan)

    units = []  # (subtype index, batch number); a batch number fixes its cases and its generator
    for k, s in enumerate(plan):
        st = state[s["name"]]
        need = math.ceil(OVERSAMPLE * s["n_items"]) - st["accepted"] - st["pending_verification"]
        units += [(k, done_batches[s["name"]] + j) for j in range(max(0, math.ceil(need / size)))]
    units = units[: args.max_batches]

    def scenes_of(unit):
        k, batch_no = unit
        rng = random.Random(f"{record['seed']}:{plan[k]['name']}:{batch_no}")
        return [gen.sample_scene(rng, plan[k], f"s{k:02d}b{batch_no:03d}c{j}") for j in range(size)]

    def work(unit):
        k, batch_no = unit
        g = generators[batch_no % len(generators)]
        scenes = scenes_of(unit)
        result = call("cb_generate", clients[g["model"]], system, gen.generation_user(plan[k], scenes),
                      gen.GENERATION_SCHEMA, gen.validate_generation([sc["scene_id"] for sc in scenes]), CACHE)
        return g, scenes, result

    n_candidates = [len(read_jsonl(CANDIDATES))]

    def save(unit, value) -> None:
        k, batch_no = unit
        g, scenes, result = value
        s = plan[k]
        append_jsonl([{"subtype": s["name"], "batch": batch_no, "generator": g["model"], "status": result.status}],
                     BATCHES)
        if result.obj is None:
            return
        rows = []
        for scene, item in zip(scenes, result.obj["items"]):
            labels = gen.normalize_labels(item["labels"])
            text = item["text"].strip()
            n_candidates[0] += 1
            rows.append({
                "candidate_id": f"c{n_candidates[0]:05d}", "subtype": s["name"], "category": s["category"],
                "generator": g["model"], "generator_family": g["family"], "batch": batch_no, "scene": scene,
                "text": text, "labels": labels,
                "problems": gen.consistency_problems(text, labels, scene, s["category"], vcb._label_errors),
            })
        append_jsonl(rows, CANDIDATES)

    outcome = run_pool(units, work, save, workers_for(generators))
    report_outcome("generate, batches", outcome)
    _report(plan)


def _report(plan: list[dict[str, Any]]) -> None:
    for name, st in progress(plan).items():
        print(f"  {name:42} need {st['n_items']:3} | generated {st['generated']:3} consistent {st['consistent']:3} "
              f"accepted {st['accepted']:3} pending {st['pending_verification']:3}")


# ── verify ──────────────────────────────────────────────────────────────────
def cmd_verify(args: argparse.Namespace) -> None:
    """Phase 1: the first verifier reads every new consistent candidate. Phase 2: the second verifier
    reads those the first one labelled differently. Both phases go in batches of texts, each text with
    its own id; a text the batch answer lacks or gets wrong is asked again alone."""
    record = check_freeze()
    check_not_frozen()
    plan = load_plan()
    verifiers = load_roles()["cb_verifiers"]
    clients: dict[str, Any] = {v["model"]: build(v) for v in verifiers}
    system = prompts()
    size = batch_size("cb_verify")
    verdicts = load_json(VERDICTS, {})
    candidates = {c["candidate_id"]: c for c in read_jsonl(CANDIDATES) if not c["problems"]}
    plan_by_name = {s["name"]: s for s in plan}
    rescore(verdicts, candidates, plan_by_name, verifiers)

    for phase in (0, 1):
        wanted = "pending" if phase == 0 else "second_pending"
        groups: dict[str, list[str]] = {}
        for cid, c in candidates.items():
            if verdicts.get(cid, {}).get("status", "pending") != wanted:
                continue
            order = gen.verifier_order(c["generator_family"], verifiers, int(cid[1:]))
            if phase < len(order):
                groups.setdefault(order[phase]["model"], []).append(cid)
        units = []
        for model, cids in sorted(groups.items()):
            random.Random(f"{record['seed']}:verify:{phase}:{model}").shuffle(cids)
            units.append([(model, cids[k:k + size]) for k in range(0, len(cids), size)])
        units = interleave(units)
        if args.limit:
            units = units[: args.limit]
        if not units:
            continue

        def work(unit):
            model, cids = unit
            client = clients[model]
            tids = [f"t{j + 1}" for j in range(len(cids))]
            reads: dict[str, dict[str, Any] | None] = {}
            if len(cids) > 1:
                result = call("cb_verify", client, system["verify_batch_system"],
                              gen.verify_batch_user([(t, candidates[c]["text"]) for t, c in zip(tids, cids)]),
                              gen.VERIFY_BATCH_SCHEMA, gen.validate_verify_batch(tids), CACHE)
                if result.obj is not None:
                    reads = {c: r for c, r in zip(cids, gen.split_verify_batch(result.obj, tids).values())}
            statuses = {c: "ok" for c in reads if reads[c] is not None}
            for c in cids:
                if reads.get(c) is None:
                    single = call("cb_verify", client, system["verify_system"], f"Text:\n{candidates[c]['text']}",
                                  gen.LABELS_SCHEMA, gen.validate_labels, CACHE)
                    reads[c] = gen.normalize_labels(single.obj) if single.obj else None
                    statuses[c] = single.status
            return {c: (reads[c], statuses[c]) for c in cids}

        def save(unit, answers) -> None:
            model, _ = unit
            for cid, (read, status) in answers.items():
                c = candidates[cid]
                verdict = verdicts.setdefault(cid, {"status": "pending", "verified_by": None, "reads": []})
                agreement = gen.field_agreement(c["labels"], read) if read else None
                verdict["reads"].append({"verifier": model, "status": status, "agreement": agreement})
                status_now, by = gen.decide(verdict["reads"], tested_of(c, plan_by_name),
                                            len(gen.verifier_order(c["generator_family"], verifiers)))
                verdict.update(status=status_now, verified_by=by)
            save_json(verdicts, VERDICTS)

        outcome = run_pool(units, work, save, workers_for([v for v in verifiers if v["model"] in groups]))
        report_outcome(f"verify phase {phase + 1}, batches", outcome)
        if outcome.stopped:
            break
    _report(plan)


# ── select ──────────────────────────────────────────────────────────────────
def generation_stats(plan, candidates, verdicts, selection) -> dict[str, Any]:
    consistent = [c for c in candidates if not c["problems"]]
    first_reads = [verdicts[c["candidate_id"]]["reads"][0] for c in consistent
                   if c["candidate_id"] in verdicts and verdicts[c["candidate_id"]]["reads"]]
    agreed = [r["agreement"] for r in first_reads if r["agreement"]]
    by_gen = Counter((c["generator"], verdicts.get(c["candidate_id"], {}).get("status", "inconsistent")
                      if not c["problems"] else "inconsistent") for c in candidates)
    return {
        "plan_sha256": sha256_str(PLAN.read_text(encoding="utf-8")),
        "candidates_sha256": sha256_str(CANDIDATES.read_text(encoding="utf-8")),
        "subtypes": {s["name"]: {"category": s["category"], "targets": s["targets"], "n_items": s["n_items"]}
                     for s in plan},
        "candidates": len(candidates),
        "inconsistent_with_case": len(candidates) - len(consistent),
        "inconsistency_reasons": dict(Counter(p for c in candidates for p in c["problems"])),
        "verdicts": dict(Counter(v["status"] for v in verdicts.values())),
        "accepted_by_first_verifier": sum(v["status"] == "accepted" and v["verified_by"] == v["reads"][0]["verifier"]
                                          for v in verdicts.values()),
        "accepted_by_second_verifier": sum(v["status"] == "accepted" and len(v["reads"]) > 1
                                           and v["verified_by"] == v["reads"][1]["verifier"]
                                           for v in verdicts.values()),
        "first_verifier_field_agreement": {f: round(sum(a[f] for a in agreed) / len(agreed), 4) if agreed else None
                                           for f in gen.FIELDS},
        "first_verifier_full_agreement": round(sum(all(a.values()) for a in agreed) / len(agreed), 4) if agreed else None,
        "by_generator": {f"{g} / {s}": k for (g, s), k in sorted(by_gen.items())},
        "near_duplicates_dropped": selection.near_duplicates_dropped,
        "selected_by_generator": dict(Counter(i["notes"].split("written by ")[1].split(", verified")[0]
                                              for i in selection.items)),
        "label_noise_note": "1 - first_verifier_full_agreement estimates how often a consistent item's labels were "
                            "read differently by an independent model before filtering.",
    }


def tested_of(c: dict[str, Any], plan_by_name: dict[str, dict[str, Any]]) -> list[str]:
    s = plan_by_name[c["subtype"]]
    return gen.tested_fields(s["category"], s["targets"])


def rescore(verdicts: dict[str, Any], candidates: dict[str, dict[str, Any]], plan_by_name, verifiers) -> int:
    """Amendment 8: re-decide every verdict from its stored reads under the tested-fields rule. The reads
    themselves (who read what, field by field) are never changed. Returns how many verdicts changed."""
    changed = 0
    for cid, verdict in verdicts.items():
        if cid not in candidates:
            continue
        c = candidates[cid]
        status, by = gen.decide(verdict["reads"], tested_of(c, plan_by_name),
                                len(gen.verifier_order(c["generator_family"], verifiers)))
        if (status, by) != (verdict["status"], verdict["verified_by"]):
            verdict.update(status=status, verified_by=by)
            changed += 1
    return changed


def cmd_select(_: argparse.Namespace) -> None:
    record = check_freeze()
    check_not_frozen()
    plan = load_plan()
    candidates, verdicts = read_jsonl(CANDIDATES), load_json(VERDICTS, {})
    full_rule_accepted = sum(v["status"] == "accepted" for v in verdicts.values())
    changed = rescore(verdicts, {c["candidate_id"]: c for c in candidates if not c["problems"]},
                      {s["name"]: s for s in plan}, load_roles()["cb_verifiers"])
    print(f"Amendment 8: {changed} verdicts re-decided from their stored reads (tested fields only)")
    pending = [c for c in candidates if not c["problems"]
               and verdicts.get(c["candidate_id"], {}).get("status", "pending") in {"pending", "second_pending"}]
    if pending:
        sys.exit(f"{len(pending)} candidates are not verified yet; run verify")
    accepted = [{**c, "verified_by": verdicts[c["candidate_id"]]["verified_by"]} for c in candidates
                if not c["problems"] and verdicts[c["candidate_id"]]["status"] == "accepted"]
    selection = gen.select(plan, accepted, record["seed"])
    if selection.shortfall:
        _report(plan)
        sys.exit(f"short of accepted items: {selection.shortfall}; run generate and verify again")
    splits = json.loads(vcb.SPLITS.read_text(encoding="utf-8"))
    errors, warnings = vcb.validate_items(selection.items, set(splits["test"]), set(splits["train"]) | set(splits["val"]))
    if errors:
        sys.exit(f"{len(errors)} validator errors (first: {errors[0]}); nothing written")
    vcb.ITEMS.parent.mkdir(parents=True, exist_ok=True)
    vcb.ITEMS.write_text("".join(json.dumps(i, ensure_ascii=False) + "\n" for i in selection.items), encoding="utf-8")
    record["generation"] = {**generation_stats(plan, candidates, verdicts, selection),
                            "acceptance_rule": "Amendment 8: agreement on the fields each item is scored on",
                            "verdicts_redecided_by_amendment_8": changed,
                            "accepted_under_the_amendment_5_rule": full_rule_accepted,
                            "items_sha256": vcb.sha256(vcb.ITEMS), "validator_warnings": len(warnings),
                            "selected_on": date.today().isoformat()}
    save_json(record, RECORD)
    print(f"{len(selection.items)} items -> {vcb.ITEMS} (validator: 0 errors, {len(warnings)} warnings).")
    print("Next: commit the record, then freeze the items with validate_challenge_b items "
          "(--author \"LLM pipeline, Amendment 5\" and the --seen flags answered for the models: no).")


# ── coverage ────────────────────────────────────────────────────────────────
def cmd_coverage(args: argparse.Namespace) -> None:
    """Amendment 9: each answer carries a basis ("family", "no_family" or "unsure") and a short reason; both are
    kept in the working folder (untracked), and only counts go to the record. A batch too large for one request
    (413) is split in half until it fits."""
    record = check_freeze()
    frozen = load_json(vcb.FREEZE)
    if frozen is None or frozen["coverage"] is not None:
        sys.exit("coverage runs after the items freeze and before the coverage freeze")
    if vcb.sha256(vcb.ITEMS) != frozen["items_sha256"] or frozen["items_sha256"] != record["generation"]["items_sha256"]:
        sys.exit("the items file is not the one this pipeline wrote and froze")
    families = set(json.loads(vcb.TAXONOMY.read_text(encoding="utf-8"))["families"])
    role = load_roles()["cb_coverage"]
    client = build(role)
    system = prompts()
    items, _ = vcb.read_jsonl(vcb.ITEMS)
    by_id = {i["id"]: i for i in items}
    partial = WORK / "coverage_answers.json"
    done = load_json(partial, {})
    todo = [i for i in items if i["id"] not in done]
    size = batch_size("cb_coverage")
    units = [todo[k:k + size] for k in range(0, len(todo), size)]

    def ask(unit):
        ids = [i["id"] for i in unit]
        if len(unit) == 1:
            single = call("cb_coverage", client, system["coverage_system"], gen.coverage_user(unit[0]),
                          gen.COVERAGE_SCHEMA, gen.validate_coverage(families), CACHE)
            return {ids[0]: gen.normalize_coverage_entry(single.obj) if single.obj else None}
        try:
            result = call("cb_coverage", client, system["coverage_batch_system"], gen.coverage_batch_user(unit),
                          gen.COVERAGE_BATCH_SCHEMA, gen.validate_coverage_batch(ids), CACHE)
        except Exception as exc:  # noqa: BLE001
            if getattr(exc, "status_code", None) != 413:
                raise
            half = len(unit) // 2
            return {**ask(unit[:half]), **ask(unit[half:])}
        answers = gen.split_coverage_batch(result.obj, ids, families) if result.obj is not None else {}
        for item in unit:
            if answers.get(item["id"]) is None:
                answers.update(ask([item]))
        return answers

    def save(unit, answers) -> None:
        done.update({k: {**v, "model": client.model} for k, v in answers.items() if v is not None})
        save_json(done, partial)

    outcome = run_pool(units, ask, save, workers_for([role]))
    report_outcome("coverage, batches", outcome)
    missing = [i["id"] for i in items if i["id"] not in done]
    if missing:
        sys.exit(f"{len(missing)} items have no coverage yet; run coverage again")
    vcb.COVERAGE.write_text("".join(json.dumps({"id": i["id"], "coverage": done[i["id"]]["coverage"]}) + "\n"
                                    for i in items), encoding="utf-8")
    stats = {
        "model": client.model,
        "coverage_file_sha256": vcb.sha256(vcb.COVERAGE),
        "answers_sha256": sha256_str(partial.read_text(encoding="utf-8")),
        "by_value": dict(Counter(a["coverage"] for a in done.values())),
        "by_basis": dict(Counter(a["basis"] for a in done.values())),
        "family_by_subtype": dict(Counter(f"{by_id[k]['subtype']} / {a['coverage']}" for k, a in done.items())),
    }
    record["coverage_run"] = stats
    save_json(record, RECORD)
    print(f"{vcb.COVERAGE}: {stats['by_value'].get('new', 0)} new, "
          f"{sum(v for k, v in stats['by_value'].items() if k != 'new')} Train-aug family; basis {stats['by_basis']}.")
    print("Next: review the counts, then validate_challenge_b coverage.")


def cmd_status(_: argparse.Namespace) -> None:
    if not RECORD.exists():
        print("not frozen")
        return
    if not PLAN.exists():
        print("frozen; no plan yet")
        return
    _report(load_plan())
    print(f"items written: {vcb.ITEMS.exists()}; items frozen: {vcb.FREEZE.exists()}")


# ── load estimate (no API call) ─────────────────────────────────────────────
TOKENS_PER_CHAR = 0.25
CASE_TOKENS = 150  # one case as JSON
ITEM_TOKENS = 220  # one generated item: text + labels
ITEM_TEXT_TOKENS = 170
LABEL_TOKENS = 45
SECOND_READ_SHARE = 0.15  # expected share of candidates the first verifier reads differently (an assumption)


def estimate() -> list[tuple[str, dict[str, Any], float, float, float]]:
    roles, settings = load_roles(), load_settings()["batch"]
    p = {k: len(v) * TOKENS_PER_CHAR for k, v in prompts().items()}
    total = math.ceil(OVERSAMPLE * sum(gen.CATEGORIES.values()))
    generators, verifiers = roles["cb_generators"], roles["cb_verifiers"]
    rows = [("cb plan", roles["cb_planner"], 1, p["plan_system"], 4000)]
    share = total / len(generators)
    for g in generators:
        calls = math.ceil(share / settings["cb_generate"])
        rows.append((f"cb generate ({g['family']})", g, calls, calls * p["generation_system"] + share * CASE_TOKENS,
                     share * ITEM_TOKENS))
    for g in generators:
        allowed = gen.verifier_order(g["family"], verifiers)
        weights = [v.get("first_read_weight", 1) for v in allowed]
        for k, v in enumerate(allowed):  # first reads by weight; a second read goes to the next verifier
            first = share * weights[k] / sum(weights)
            second = share * SECOND_READ_SHARE * weights[k - 1] / sum(weights)
            for phase, part in ((0, first), (1, second)):
                calls = math.ceil(part / settings["cb_verify"])
                rows.append((f"cb verify {phase + 1} ({g['family']} items)", v, calls,
                             calls * p["verify_batch_system"] + part * ITEM_TEXT_TOKENS, part * LABEL_TOKENS))
    calls = math.ceil(sum(gen.CATEGORIES.values()) / settings["cb_coverage"])
    rows.append(("cb coverage", roles["cb_coverage"], calls,
                 calls * p["coverage_batch_system"] + sum(gen.CATEGORIES.values()) * ITEM_TEXT_TOKENS,
                 sum(gen.CATEGORIES.values()) * 20))
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    freeze = sub.add_parser("freeze")
    freeze.add_argument("--amend", type=int, help="amendment number in the analysis plan this re-freeze follows")
    freeze.add_argument("--reason", help="one line, required with --amend")
    freeze.add_argument("--keep-work", action="store_true",
                        help="keep the plan, candidates and reads already made (their hashes are recorded)")
    freeze.set_defaults(run=cmd_freeze)
    sub.add_parser("plan").set_defaults(run=cmd_plan)
    g = sub.add_parser("generate")
    g.add_argument("--max-batches", type=int, default=1000, help="a pilot runs a few")
    g.set_defaults(run=cmd_generate)
    v = sub.add_parser("verify")
    v.add_argument("--limit", type=int, help="batches per phase (a pilot)")
    v.set_defaults(run=cmd_verify)
    sub.add_parser("select").set_defaults(run=cmd_select)
    sub.add_parser("coverage").set_defaults(run=cmd_coverage)
    sub.add_parser("status").set_defaults(run=cmd_status)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
