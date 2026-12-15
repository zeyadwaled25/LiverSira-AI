"""Freeze the NLP release named in ``liversira_ai.nlp.release.RELEASE``.

    python -m scripts.nlp.freeze_release

Writes ``results/nlp/release/nlp_<release>.json`` with the hash of every release file, once.
It refuses if that file exists (a frozen release is never re-frozen: change ``RELEASE`` instead)
or if any Phase 8 file differs from its freeze. Steps: ``docs/nlp/release_procedure.md``.
"""

import json
from datetime import date

from liversira_ai.common.paths import ROOT
from liversira_ai.nlp.pipeline import PIPELINE_VERSION, check_frozen
from liversira_ai.nlp.release import RELEASE, RELEASE_MANIFEST, release_hashes
from liversira_ai.nlp.schemas.pipeline_schema import RECORD_SCHEMA_VERSION


def main() -> None:
    path = ROOT / RELEASE_MANIFEST
    if path.exists():
        raise SystemExit(f"{RELEASE_MANIFEST} exists: release {RELEASE} is frozen. Set a new RELEASE in release.py.")
    problems = check_frozen()
    if problems:
        raise SystemExit("a Phase 8 file differs from its freeze:\n- " + "\n- ".join(problems))
    manifest = {
        "release": RELEASE,
        "frozen_on": date.today().isoformat(),
        "pipeline": PIPELINE_VERSION,
        "record_schema": RECORD_SCHEMA_VERSION,
        "sha256": release_hashes(),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"wrote {RELEASE_MANIFEST}: release {RELEASE}, {len(manifest['sha256'])} files")


if __name__ == "__main__":
    main()
