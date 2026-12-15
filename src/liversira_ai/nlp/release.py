"""NLP release 1.0: the files the release runs, and a check that none changed since its freeze.

The Phase 8 files the routed systems run are checked by ``pipeline.check_frozen`` against
``candidates_freeze.json``. A release adds the code around them (the pipeline, the record schema,
the API) and the two Phase 8 files the pipeline reads. ``scripts/nlp/freeze_release.py`` writes
their hashes once to ``results/nlp/release/nlp_<release>.json``; ``check_release`` compares the
files with it. Because ``candidates_freeze.json`` is one of them, the release also pins the
Phase 8 freeze. How to freeze and how to make the next release: ``docs/nlp/release_procedure.md``.
"""

from __future__ import annotations

import json
from pathlib import Path

from liversira_ai.common.paths import ROOT
from liversira_ai.nlp.pipeline import check_frozen, freeze_hash

RELEASE = "1.0.0"
RELEASE_MANIFEST = f"results/nlp/release/nlp_{RELEASE}.json"

# What the release runs on top of pipeline.FROZEN_FILES.
RELEASE_FILES = (
    "src/liversira_ai/nlp/pipeline.py",
    "src/liversira_ai/nlp/schemas/pipeline_schema.py",
    "src/liversira_ai/nlp/schemas/inference_schema.py",
    "src/liversira_ai/nlp/release.py",
    "src/liversira_ai/nlp/api.py",
    "results/nlp/phase8/phase8_results.json",
    "results/nlp/phase8/candidates_freeze.json",
)


def release_hashes(root: Path = ROOT) -> dict[str, str]:
    return {name: freeze_hash(root / name) for name in RELEASE_FILES}


def check_release(root: Path = ROOT) -> list[str]:
    """Problems that mean this is not release ``RELEASE`` as frozen; empty when it is."""
    problems = check_frozen(root)
    path = root / RELEASE_MANIFEST
    if not path.exists():
        return problems + [f"{RELEASE_MANIFEST}: missing (release {RELEASE} is not frozen)"]
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest["release"] != RELEASE:
        problems.append(f"{RELEASE_MANIFEST}: is release {manifest['release']}, not {RELEASE}")
    for name in RELEASE_FILES:
        if name not in manifest["sha256"]:
            problems.append(f"{name}: not in {RELEASE_MANIFEST}")
        elif not (root / name).exists():
            problems.append(f"{name}: missing")
        elif freeze_hash(root / name) != manifest["sha256"][name]:
            problems.append(f"{name}: changed since the release {RELEASE} freeze")
    return problems
