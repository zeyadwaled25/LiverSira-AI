# NLP releases: what 1.0 is, how a release is frozen, and how to make the next one

## Release 1.0.0

| Part | Version or file |
|---|---|
| Pipeline | 1.2.0 (`src/liversira_ai/nlp/pipeline.py`) |
| Record schema | 1.1 (`schemas/pipeline_schema.py`) |
| Routing | Phase 8 verdicts: presence P1, count hybrid H, three fields not ready |
| Interfaces | `scripts/nlp/run_pipeline.py` (files), `scripts/nlp/serve.py` + `liversira_ai.nlp.api` (HTTP, local) |
| Monitoring | `scripts/nlp/monitor.py`, baseline `results/nlp/phase10/monitor_validation.{json,md}` |
| Manifest | `results/nlp/release/nlp_1.0.0.json` |
| Git tag | `nlp-v1.0.0`, on the merge commit that holds the manifest |

## Two freezes, both checked

1. **Phase 8 freeze** (`results/nlp/phase8/candidates_freeze.json`). It holds every file the routed systems run: parser v1.2, C3 seed 42 weights and config, P1 and its config, the liver-text code, hybrid H. `pipeline.check_frozen` compares them, and `Pipeline.load` refuses to run on a mismatch. **These files are never edited.**
2. **Release freeze** (`results/nlp/release/nlp_<release>.json`). It holds the code around the routed systems (`release.RELEASE_FILES`): the pipeline, the record schemas, the API, the release module, and the two Phase 8 files the pipeline reads. `release.check_release` runs check 1 and compares these files. Because `candidates_freeze.json` is one of them, the release also pins the Phase 8 freeze.

Where the checks run:

- `python -m scripts.nlp.serve` will not start unless both pass (`--dev` skips check 2 while a next release is being built).
- `GET /versions` runs both on every call.
- `tests/test_api.py` fails if a committed release file differs from the manifest. The model files are gitignored, so CI checks the code files only.

## Freezing a release (steps)

1. **Finish the work on its branch, up to date with `main`.** Run `pytest`. Run `tests/test_pipeline_real_models.py` on a machine that has the model files: CI skips it.
2. **If the output may have changed** (a routed system, the composition, the record):
   - Run `python -m scripts.nlp.pipeline_check --device cuda` and `--device cpu` (Validation).
   - Run `python -m scripts.nlp.monitor --validation` to rebuild the baseline.
   - If the 20 fixed records changed on purpose, rebuild them with the command in the test's docstring. Write down which records changed and why, in the pull request and in the release notes.
3. **Set the new number** in `release.RELEASE` (see the rules below). If the record changed, also bump `PIPELINE_VERSION` and, for a schema change, `RECORD_SCHEMA_VERSION`.
4. **Freeze:** `python -m scripts.nlp.freeze_release`. It writes the manifest once. It refuses if the manifest exists, or if a Phase 8 file differs from its freeze.
5. **Check:** `pytest tests/test_api.py`, and `python -m scripts.nlp.serve`, then `GET /versions` must show `"frozen": true`.
6. **Commit the manifest** in a pull request. After the merge, tag the merge commit `nlp-v<release>` and push the tag.

## The next release: which number

| Change | Example | Number |
|---|---|---|
| Release files change, output does not | a fix in the API, a schema description | patch: 1.0.1 |
| The record gains a field or a flag; old records still load | a new optional field, schema 1.2 | minor: 1.1.0 |
| The output changes for the same input | Amendment 10 step B (H3+Z safe replaces H), a newly routed field | major: 2.0.0 |

A major release also needs, before step 1:

- its own registered plan and a new held-out set (Test and Challenge-B are used up);
- the new system's own freeze (for example `results/nlp/parser_v1_3/freeze.json`), added to the files `check_frozen` reads.

## Never

- Edit a Phase 8 frozen file, or a frozen file of a later candidate, without a new freeze.
- Re-freeze a release that has a manifest. Change the number instead.
- Rebuild `tests/fixtures/pipeline_expected.jsonl` just to make the test pass, without recording why the records changed.
- Tag a commit that is not on `main`.
