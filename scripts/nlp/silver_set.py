"""Silver set: the gold-set sample annotated by three LLMs instead of people (Phase 8 Amendment 5).

    python -m scripts.nlp.silver_set freeze            # record the hashes of prompts, code and models (commit it)
    python -m scripts.nlp.silver_set annotate --annotator A     # A and B may run at once, in two terminals
    python -m scripts.nlp.silver_set annotate --annotator B
    python -m scripts.nlp.silver_set agree             # kappa + adjudication sheet (quote failures force adjudication)
    python -m scripts.nlp.silver_set adjudicate        # the third model settles the flagged rows
    python -m scripts.nlp.silver_set finalize          # data/processed/nlp/silver_standard.jsonl + summary
    python -m scripts.nlp.silver_set status

Reports go to a model in batches (annotation_roles.json, settings.batch). Each report in a batch is answered,
quote-checked and kept on its own; a row that is missing or invalid is asked again alone. Each step resumes
where it stopped (free-tier daily caps). Guidelines: docs/nlp/gold_set_annotation_guidelines.md, the same ones
the human annotators would use. The models see the report text only, never the key or the source labels.
Nothing here prints report text. The human workflow (scripts/nlp/gold_set.py) is left untouched.
"""

import argparse
import json
import random
import shutil
import sys
from collections import Counter
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from liversira_ai.common.provenance import git_commit
from liversira_ai.nlp import silver_set as ss
from liversira_ai.nlp.data.adjudication import compare_with_source, parse_review_values
from liversira_ai.nlp.data.gold_set import ID, TEXT, VALUE_COLUMNS, compare_annotations
from liversira_ai.nlp.llm_json import JsonCache, sha256_str
from liversira_ai.nlp.schemas.ground_truth_schema import GroundTruthRecord
from scripts.nlp.llm.roles import build, call, load_roles, load_settings, report_outcome, run_pool
from scripts.nlp.transformers.extraction.freeze_candidates import freeze_hash

DATA = Path("data/processed/nlp")
SOURCE = {"A": DATA / "gold_set" / "annotation_sheet_A.csv", "B": DATA / "gold_set" / "annotation_sheet_B.csv"}
KEY = DATA / "gold_set" / "gold_set_key.csv"
WORK = DATA / "silver_set"  # report text and model output; gitignored with the rest of data/
SHEET = {"A": WORK / "silver_sheet_A.csv", "B": WORK / "silver_sheet_B.csv"}
META = {"A": WORK / "meta_A.json", "B": WORK / "meta_B.json"}
ADJUDICATION = WORK / "adjudication_sheet.csv"
ADJ_META = WORK / "adjudication_meta.json"
SILVER = DATA / "silver_standard.jsonl"
CACHE = JsonCache(DATA / "llm_cache" / "silver_set")
RESULTS = Path("results/nlp/silver_set")  # ID-free summaries only
FREEZE = RESULTS / "silver_set_freeze.json"
AGREEMENT = RESULTS / "inter_annotator_agreement.json"
SUMMARY = RESULTS / "silver_set_summary.json"
GUIDELINES = Path("docs/nlp/gold_set_annotation_guidelines.md")
FROZEN_FILES = [
    GUIDELINES,
    Path("src/liversira_ai/nlp/silver_set.py"),
    Path("src/liversira_ai/nlp/llm_json.py"),
    Path("scripts/nlp/silver_set.py"),
    Path("scripts/nlp/llm/roles.py"),
    Path("scripts/nlp/llm/annotation_roles.json"),
    Path("results/nlp/gold_set/gold_set_sample_manifest.json"),
]
ROLE = {"A": "silver_a", "B": "silver_b"}
# Amendment 7 (tooling): Groq rejects a request (413) when its input plus max_tokens exceeds 8,000 tokens per
# minute. Adjudication batches of 5 with max_tokens 6,000 were rejected for 12 of 21 batches. Four reports per
# request and max_tokens 4,000 keep a request under the limit; a batch still rejected is asked report by report.
ADJUDICATION_BATCH = 4
ADJUDICATOR_MAX_TOKENS = 4000
SEED = 20261124
UNANSWERED = {"review_presence": "UNCLEAR", "quotes": {}, "review_notes": "no valid answer"}


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def read_sheet(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, dtype=object, keep_default_na=False, encoding="utf-8-sig")


def write_sheet(frame: pd.DataFrame, path: Path) -> None:
    tmp = path.with_suffix(".tmp")
    frame.to_csv(tmp, index=False, encoding="utf-8-sig")
    tmp.replace(path)


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def save_json(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def roles_used() -> dict[str, Any]:
    roles = load_roles()
    return {name: roles[name] for name in ("silver_a", "silver_b", "silver_adjudicator")}


def guidelines() -> str:
    return GUIDELINES.read_text(encoding="utf-8")


def prompts() -> dict[str, str]:
    return {"single": ss.system_prompt(guidelines()), "batch": ss.batch_system(guidelines())}


def batches(ids: list[str], size: int) -> list[list[str]]:
    """Fixed-seed shuffle, then chunks: a batch mixes strata and splits, as the sheets are sorted."""
    order = sorted(ids)
    random.Random(SEED).shuffle(order)
    return [order[k:k + size] for k in range(0, len(order), size)]


def workers(role: dict[str, Any]) -> int:
    return load_settings()["workers"].get(role["provider"], 1)


# ── freeze ──────────────────────────────────────────────────────────────────
def previous_freeze(path: Path, args: argparse.Namespace) -> dict[str, Any] | None:
    """A re-freeze needs --amend N and --reason, and an amendment N in the analysis plan; the old record is
    kept inside the new one ("previous"), and in git history."""
    if not path.exists():
        return None
    if not args.amend or not args.reason:
        sys.exit(f"{path} exists; re-freeze only with --amend N --reason \"...\" after amending the plan")
    if f"### Amendment {args.amend} " not in Path("docs/nlp/phase8_analysis_plan.md").read_text(encoding="utf-8"):
        sys.exit(f"the analysis plan has no Amendment {args.amend}")
    old = load_json(path)
    return {"amendment": old.get("amendment"), "git_commit": old["git_commit"], "frozen_on": old["frozen_on"],
            "record_sha256": sha256_str(path.read_text(encoding="utf-8")), "record": old}


def cmd_freeze(args: argparse.Namespace) -> None:
    previous = previous_freeze(FREEZE, args)
    roles = roles_used()
    if len({r["family"] for r in roles.values()}) != 3:
        sys.exit("annotator A, annotator B and the adjudicator must be three different model families")
    record = {
        "schema_version": "1.0",
        "purpose": "Phase 8 Amendment 5: LLM silver set in place of the human gold set",
        "frozen_on": date.today().isoformat(),
        "git_commit": git_commit(),
        "roles": roles,
        "settings": load_settings(),
        "seed": SEED,
        "prompts_sha256": {k: sha256_str(v) for k, v in prompts().items()},
        "files_sha256": {f.as_posix(): freeze_hash(f) for f in FROZEN_FILES},
        "amendment": args.amend or 5,
        "amendment_reason": args.reason,
        "previous": previous,
    }
    save_json(record, FREEZE)
    print(f"Frozen -> {FREEZE}. Commit it before running annotate.")


def check_freeze() -> dict[str, Any]:
    if not FREEZE.exists():
        sys.exit("run `freeze` first and commit the freeze file (Amendment 5: set-up fixed before any annotation)")
    record = load_json(FREEZE)
    changed = [f for f, h in record["files_sha256"].items() if freeze_hash(Path(f)) != h]
    current = {k: sha256_str(v) for k, v in prompts().items()}
    if changed or record["roles"] != roles_used() or record["prompts_sha256"] != current \
            or record["settings"] != load_settings():
        sys.exit(f"the silver-set set-up changed after the freeze: {changed or 'roles, settings or prompts'}")
    return record


# ── one batch, with a single-report fallback ────────────────────────────────
def ask_batch(task: str, client, system_batch: str, system_single: str, cases: dict[str, str],
              batch_text: str, single_text) -> dict[str, tuple[dict[str, Any] | None, str]]:
    """report id -> (row or None, status). The batch is asked first; any row it lacks or gets wrong is
    asked again alone (``single_text(id)``)."""
    ids = list(cases)
    out: dict[str, tuple[dict[str, Any] | None, str]] = {}
    if len(ids) > 1:
        try:
            result = call(task, client, system_batch, batch_text, ss.BATCH_SCHEMA, ss.validate_batch(ids), CACHE)
        except Exception as exc:  # noqa: BLE001
            if getattr(exc, "status_code", None) != 413:  # 413: the batch is too large for one request
                raise
            result = None  # Amendment 7: ask each report alone instead
        if result is not None and result.obj is not None:
            out = {rid: (row, "ok") for rid, row in ss.split_batch(result.obj, ids).items() if row is not None}
    for rid in ids:
        if rid not in out:
            single = call(task, client, system_single, single_text(rid), ss.SCHEMA, ss.validate, CACHE)
            out[rid] = (single.obj, single.status)
    return out


# ── annotate ────────────────────────────────────────────────────────────────
def cmd_annotate(args: argparse.Namespace) -> None:
    check_freeze()
    label = args.annotator
    role = load_roles()[ROLE[label]]
    WORK.mkdir(parents=True, exist_ok=True)
    if not SHEET[label].exists():
        source = read_sheet(SOURCE[label])
        if (source["reviewer_id"].str.strip() != "").any():
            sys.exit(f"{SOURCE[label]} already holds human work; the silver set starts from the blank sheet")
        shutil.copyfile(SOURCE[label], SHEET[label])
    sheet = read_sheet(SHEET[label])
    row_of = {sheet.at[i, ID]: i for i in sheet.index}
    meta = load_json(META[label])
    client = build(role)
    system = prompts()
    todo = [s for s, i in row_of.items() if not sheet.at[i, "reviewer_id"].strip()]
    units = batches(todo, load_settings()["batch"]["silver_annotate"])
    if args.limit:
        units = units[: args.limit]

    texts = {s: sheet.at[i, TEXT] for s, i in row_of.items()}  # read once; workers never touch the sheet

    def work(unit: list[str]):
        cases = {s: texts[s] for s in unit}
        return ask_batch(f"silver_annotate_{label}", client, system["batch"], system["single"], cases,
                         ss.batch_user(list(cases.items())), lambda s: ss.annotator_user(cases[s]))

    def save(unit: list[str], answers) -> None:
        for study, (obj, status) in answers.items():
            text = sheet.at[row_of[study], TEXT]
            if obj is None:  # no valid answer after the retries: UNCLEAR, so the adjudicator decides
                failures = ["no_valid_answer"]
                row = ss.sheet_row({**UNANSWERED, "review_notes": f"no valid answer ({status})"}, [],
                                   f"llm:{client.model}", now())
            else:
                failures = ss.evidence_failures(obj, text)
                row = ss.sheet_row(obj, failures, f"llm:{client.model}", now())
            for column, value in row.items():
                sheet.at[row_of[study], column] = value
            meta[study] = {"status": status, "failures": failures, "answer": obj}
        write_sheet(sheet, SHEET[label])
        save_json(meta, META[label])

    outcome = run_pool(units, work, save, workers(role))
    report_outcome(f"annotator {label} ({client.model}), batches", outcome)
    remaining = int((sheet["reviewer_id"].str.strip() == "").sum())
    failed = sum(bool(m["failures"]) for m in meta.values())
    print(f"  {remaining} rows remaining; rows with a failed quote check or no valid answer: {failed}")


# ── agree ───────────────────────────────────────────────────────────────────
def cmd_agree(_: argparse.Namespace) -> None:
    check_freeze()
    for label in "AB":
        if not SHEET[label].exists() or (read_sheet(SHEET[label])["reviewer_id"].str.strip() == "").any():
            sys.exit(f"sheet {label} is not complete; run annotate --annotator {label}")
    agreement = compare_annotations(SHEET["A"], SHEET["B"], ADJUDICATION, AGREEMENT)
    meta = {label: load_json(META[label]) for label in "AB"}
    sheet = read_sheet(ADJUDICATION)
    forced = 0
    for i in sheet.index:
        study = sheet.at[i, ID]
        if sheet.at[i, "needs_clinician"] == "NO" and (meta["A"][study]["failures"] or meta["B"][study]["failures"]):
            forced += 1
            sheet.at[i, "needs_clinician"] = "YES"
            for column in (*VALUE_COLUMNS, "evidence_quote", "review_notes", "reviewer_id", "reviewed_at"):
                sheet.at[i, column] = ""
        if sheet.at[i, "needs_clinician"] == "YES":
            sheet.at[i, "review_method"] = "llm_adjudication"
    write_sheet(sheet, ADJUDICATION)
    agreement["agreed_but_quote_check_failed"] = forced
    agreement["needs_adjudication"] = int((sheet["needs_clinician"] == "YES").sum())
    agreement["quote_check_failures_by_field"] = {
        label: dict(Counter(f for m in meta[label].values() for f in m["failures"])) for label in "AB"}
    agreement["note"] = "Annotators are LLMs (Phase 8 Amendment 5); 'needs_clinician' means the LLM adjudicator."
    save_json(agreement, AGREEMENT)
    print(json.dumps({k: agreement[k] for k in ("studies", "presence", "lesion_count", "needs_adjudication",
                                                "agreed_but_quote_check_failed")}, indent=2))


# ── adjudicate ──────────────────────────────────────────────────────────────
def cmd_adjudicate(args: argparse.Namespace) -> None:
    check_freeze()
    if not ADJUDICATION.exists():
        sys.exit("run agree first")
    sheet = read_sheet(ADJUDICATION)
    row_of = {sheet.at[i, ID]: i for i in sheet.index}
    meta = {label: load_json(META[label]) for label in "AB"}
    adj_meta = load_json(ADJ_META)
    role = load_roles()["silver_adjudicator"]
    client = build(role)
    client.max_tokens = ADJUDICATOR_MAX_TOKENS  # Amendment 7: Groq counts max_tokens in its per-request TPM check
    system = prompts()
    todo = [s for s, i in row_of.items() if sheet.at[i, "needs_clinician"] == "YES"
            and not sheet.at[i, "reviewer_id"].strip() and s not in adj_meta]
    units = batches(todo, ADJUDICATION_BATCH)
    if args.limit:
        units = units[: args.limit]

    texts = {s: sheet.at[i, TEXT] for s, i in row_of.items()}  # read once; workers never touch the sheet

    def case(study: str):
        rows = {label: meta[label][study]["answer"] or UNANSWERED for label in "AB"}
        failures = {label: meta[label][study]["failures"] for label in "AB"}
        return study, texts[study], rows, failures

    def work(unit: list[str]):
        cases = {s: case(s) for s in unit}
        return ask_batch("silver_adjudicate", client, system["batch"], system["single"],
                         {s: c[1] for s, c in cases.items()}, ss.adjudicator_batch_user(list(cases.values())),
                         lambda s: ss.adjudicator_user(cases[s][1], cases[s][2], cases[s][3]))

    def save(unit: list[str], answers) -> None:
        for study, (obj, _) in answers.items():
            text = sheet.at[row_of[study], TEXT]
            failed = ss.evidence_failures(obj, text) if obj else ["no_valid_answer"]
            if obj is None or obj["review_presence"].strip() == "UNCLEAR" or failed:
                adj_meta[study] = {"status": "unresolved", "reason": "unclear" if obj and not failed else "quote_check",
                                   "failures": failed, "answer": obj}
                continue
            for column, value in ss.sheet_row(obj, [], f"llm:{client.model}", now()).items():
                sheet.at[row_of[study], column] = value
            adj_meta[study] = {"status": "resolved", "failures": [], "answer": obj}
        write_sheet(sheet, ADJUDICATION)
        save_json(adj_meta, ADJ_META)

    outcome = run_pool(units, work, save, workers(role))
    report_outcome(f"adjudicator ({client.model}), batches", outcome)
    status = Counter(m["status"] for m in adj_meta.values())
    print(f"  resolved {status['resolved']}, unresolved {status['unresolved']}")


# ── finalize ────────────────────────────────────────────────────────────────
def cmd_finalize(_: argparse.Namespace) -> None:
    record = check_freeze()
    if SILVER.exists():
        sys.exit(f"{SILVER} exists; the silver standard is final")
    sheet = read_sheet(ADJUDICATION)
    adj_meta = load_json(ADJ_META)
    pending = [sheet.at[i, ID] for i in sheet.index if sheet.at[i, "needs_clinician"] == "YES"
               and not sheet.at[i, "reviewer_id"].strip() and sheet.at[i, ID] not in adj_meta]
    if pending:
        sys.exit(f"{len(pending)} rows still wait for the adjudicator; run adjudicate")
    key = pd.read_csv(KEY, dtype=str).set_index(ID)
    with (DATA / "ground_truth.jsonl").open(encoding="utf-8") as handle:
        truth = {r.id: r for r in (GroundTruthRecord.model_validate_json(line) for line in handle if line.strip())}

    records, unresolved = [], []
    for i in sheet.index:
        study = sheet.at[i, ID]
        if not sheet.at[i, "reviewer_id"].strip():
            unresolved.append(study)
            continue
        values = parse_review_values(*(sheet.at[i, c] for c in VALUE_COLUMNS))
        adjudicated = sheet.at[i, "review_method"] == "llm_adjudication"
        records.append({
            "id": study,
            "split": key.at[study, "split"],
            "stratum": key.at[study, "stratum"],
            "labels": {"has_lesion": values.has_lesion, "lesion_count": values.lesion_count,
                       "location_segments": values.location_segments, "diameter_cm": values.diameter_cm,
                       "attenuation": values.attenuation},
            "method": "llm_adjudication" if adjudicated else "llm_consensus",
            "annotators": sheet.at[i, "annotator_ids"].split(";"),
            "adjudicator": sheet.at[i, "reviewer_id"] if adjudicated else None,
            "evidence_quote": sheet.at[i, "evidence_quote"] or None,
            "source_label_agreement": compare_with_source(truth[study], values),
            "reference": "silver standard (LLM annotators, Phase 8 Amendment 5); not a clinical gold standard",
        })
    SILVER.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records), encoding="utf-8")

    def source_agreement(rows: list[dict[str, Any]]) -> dict[str, Any]:
        fields = sorted({f for r in rows for f in r["source_label_agreement"]})
        out = {}
        for f in fields:
            scored = [r["source_label_agreement"][f] for r in rows if f in r["source_label_agreement"]]
            out[f] = {"n": len(scored), "agree": sum(scored), "disagree": len(scored) - sum(scored)}
        return out

    summary = {
        "schema_version": "1.0",
        "reference": "silver standard (LLM annotators, Phase 8 Amendment 5); not a clinical gold standard",
        "freeze": FREEZE.as_posix(),
        "roles": record["roles"],
        "finalized_on": date.today().isoformat(),
        "studies": len(sheet),
        "resolved": len(records),
        "unresolved": len(unresolved),
        "unresolved_by_split": dict(Counter(key.at[s, "split"] for s in unresolved)),
        "unresolved_by_stratum": dict(Counter(key.at[s, "stratum"] for s in unresolved)),
        "by_method": dict(Counter(r["method"] for r in records)),
        "by_split": dict(Counter(r["split"] for r in records)),
        "lesion_positive_by_split": dict(Counter(r["split"] for r in records if r["labels"]["has_lesion"])),
        "agreement_file": AGREEMENT.as_posix(),
        "source_label_agreement": {
            split: {
                "all": source_agreement([r for r in records if r["split"] == split]),
                "label_conflict_stratum": source_agreement(
                    [r for r in records if r["split"] == split and r["stratum"] == "label_conflict"]),
            } for split in ("val", "test")
        },
        "silver_standard_sha256": sha256_str(SILVER.read_text(encoding="utf-8")),
    }
    save_json(summary, SUMMARY)
    print(f"[DONE] {SILVER}: {len(records)} studies, {len(unresolved)} unresolved -> {SUMMARY}")


def cmd_status(_: argparse.Namespace) -> None:
    for label in "AB":
        if SHEET[label].exists():
            s = read_sheet(SHEET[label])
            print(f"sheet {label}: {int((s['reviewer_id'].str.strip() != '').sum())}/{len(s)} rows filled")
        else:
            print(f"sheet {label}: not started")
    if ADJUDICATION.exists():
        s = read_sheet(ADJUDICATION)
        status = Counter(m["status"] for m in load_json(ADJ_META).values())
        print(f"adjudication: {int((s['needs_clinician'] == 'YES').sum())} rows; resolved {status['resolved']}, "
              f"unresolved {status['unresolved']}")
    print(f"silver standard: {'written' if SILVER.exists() else 'not yet'}")


# ── load estimate (no API call) ─────────────────────────────────────────────
TOKENS_PER_CHAR = 0.25
ROW_OUTPUT_TOKENS = 260  # values, five short quotes, notes
ADJUDICATION_SHARE = 0.6  # share of rows sent to the adjudicator: 7 of 12 in the pilot (Amendment 6)


def estimate() -> list[tuple[str, dict[str, Any], float, float, float]]:
    roles, settings = load_roles(), load_settings()["batch"]
    texts = [len(t) for t in read_sheet(SOURCE["A"])[TEXT]]
    system = len(prompts()["batch"]) * TOKENS_PER_CHAR
    rows = []
    for label in "AB":
        calls = -(-len(texts) // settings["silver_annotate"])
        rows.append((f"silver annotate {label}", roles[ROLE[label]], calls,
                     calls * system + sum(texts) * TOKENS_PER_CHAR, len(texts) * ROW_OUTPUT_TOKENS))
    n = len(texts) * ADJUDICATION_SHARE
    calls = -(-int(n) // settings["silver_adjudicate"])
    mean_text = sum(texts) / len(texts) * TOKENS_PER_CHAR
    rows.append(("silver adjudicate (60%, pilot)", roles["silver_adjudicator"], calls,
                 calls * system + n * (mean_text + 2 * ROW_OUTPUT_TOKENS), n * ROW_OUTPUT_TOKENS))
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    freeze = sub.add_parser("freeze")
    freeze.add_argument("--amend", type=int, help="amendment number in the analysis plan this re-freeze follows")
    freeze.add_argument("--reason", help="one line, required with --amend")
    freeze.set_defaults(run=cmd_freeze)
    annotate = sub.add_parser("annotate")
    annotate.add_argument("--annotator", choices=["A", "B"], required=True)
    annotate.add_argument("--limit", type=int, help="number of batches (a pilot)")
    annotate.set_defaults(run=cmd_annotate)
    sub.add_parser("agree").set_defaults(run=cmd_agree)
    adjudicate = sub.add_parser("adjudicate")
    adjudicate.add_argument("--limit", type=int, help="number of batches")
    adjudicate.set_defaults(run=cmd_adjudicate)
    sub.add_parser("finalize").set_defaults(run=cmd_finalize)
    sub.add_parser("status").set_defaults(run=cmd_status)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
