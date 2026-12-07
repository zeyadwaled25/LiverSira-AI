"""Freeze parser v1.3 and the post-Phase-8 candidates before the held-out evaluation.

Writes results/nlp/parser_v1_3/freeze.json: the hash of every file that decides
their output (same hash as Phase 8: LF-normalized text). tests/test_parser_v1_3.py
fails if a file changes without a new freeze, so no rule is added before the
held-out result. Run with --check to compare without writing.
"""

import json
import sys
from datetime import date
from pathlib import Path

from liversira_ai.common.provenance import git_commit
from liversira_ai.nlp.pipeline import freeze_hash

FREEZE = Path("results/nlp/parser_v1_3/freeze.json")
FILES = [
    "src/liversira_ai/nlp/parser_v1_3.py",
    "src/liversira_ai/nlp/candidates_v2.py",
    # Phase 8 files these build on (already frozen there; listed so one file shows everything).
    "src/liversira_ai/nlp/baseline.py",
    "src/liversira_ai/nlp/hybrid.py",
    "src/liversira_ai/nlp/liver_text.py",
]


def hashes() -> dict[str, str]:
    return {f: freeze_hash(Path(f)) for f in FILES}


def check() -> list[str]:
    frozen = json.loads(FREEZE.read_text(encoding="utf-8"))["sha256"]
    return [f"{f}: changed since the freeze" for f, h in hashes().items() if frozen.get(f) != h]


if __name__ == "__main__":
    if "--check" in sys.argv:
        problems = check()
        print("\n".join(problems) or "unchanged")
        sys.exit(1 if problems else 0)
    FREEZE.write_text(json.dumps({
        "frozen_on": date.today().isoformat(),
        "git_commit_at_freeze": git_commit(),
        "parser_version": "1.3.0",
        "rules": "M1-M13; M7 is now liver-only input (liver the only organ, every sentence the liver's), M11 removed (parser_v1_3 docstring); candidates: hybrid_h3, hybrid_h3_zero, presence_parser_first",
        "note": "Refrozen on 7 December 2026 for liver-only input: the other organs were removed from the parser, and the dev scripts read each report through the frozen liver-text filter. No rule is added or changed until the held-out result. git_commit_at_freeze is HEAD when "
                "this was written; the frozen files are committed in the next commit.",
        "hash_method": "sha256 of the file bytes, CRLF normalized to LF (as results/nlp/phase8/candidates_freeze.json)",
        "sha256": hashes(),
    }, indent=2) + "\n", encoding="utf-8")
    print(FREEZE.read_text(encoding="utf-8"))
