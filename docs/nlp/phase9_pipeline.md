# Phase 9: the NLP pipeline (text in, schema out)

Phase 9 turns the Phase 8 verdicts into one pipeline. A report's text goes in, and one `PipelineRecord` comes out. Nothing in it is tuned or new: each field runs the frozen system Phase 8 routed to it, and the values pass through unchanged.

- Code: `src/liversira_ai/nlp/pipeline.py`, output schema `src/liversira_ai/nlp/schemas/pipeline_schema.py`
- Command line: `python -m scripts.nlp.run_pipeline` (below)
- Reproduction check: `python -m scripts.nlp.pipeline_check --device cuda|cpu`, results in `results/nlp/phase9/pipeline_check_{cuda,cpu}.md`
- Tests: `tests/test_pipeline.py`

## Scope

**In scope now:** plain report text (the form of `narrative_clean`) to a validated record, using the Phase 8 routing.

**Deferred, not built** (recorded here so they are not forgotten):

| Item | Why it matters | Where it goes |
|---|---|---|
| PDF ingestion | Real reports arrive as PDFs, not as clean text | Phase 9, next step |
| OCR | Scanned PDFs have no text layer; OCR noise is untested (Challenge sets had no OCR subtype) | Phase 9, with PDF ingestion |
| End-to-end evaluation, PDF to schema | Every number so far starts from clean text | After PDF ingestion; needs its own plan and held-out PDFs |
| Human-review workflow and UI | `needs_review` and `review_flags` mark the reports a person should check, but nothing collects, shows or resolves them yet | Phase 9 or 10 |
| Segments, attenuation, diameter | "Not ready" in Phase 8 | A new candidate, with its own registered plan and a new held-out set (Challenge-B has been read by every candidate) |
| Model card, data card, monitoring | Deployment documentation and drift checks | Phase 10 |

## The routing

From `results/nlp/phase8/phase8_results.json` (`verdicts`). `check_frozen` compares the file's verdicts with the ones below and refuses to run if they differ.

| Field | System | What runs |
|---|---|---|
| presence | **P1** | the frozen TF-IDF + LR model (`333d4e2a…`) on the full report text, threshold 0.5 |
| count | **C5, hybrid H** | parser v1.2 on the liver-only text; where it gives no count, C3 (ClinicalBERT, 6.2, seed 42) on the same text |
| segments | not ready | nothing; the record says `not_ready` and gives no value |
| attenuation | not ready | same |
| diameter_cm | not ready | same |

## Decisions made in composing the systems

Phase 8 registered one system per field. It did not say how to run them together. These choices were fixed before the pipeline produced any output, and none of them uses Test or Challenge-B.

1. **One C3 seed: 42.** H was registered once per C3 seed. A deployed pipeline runs one. Seed 42 is the project's default seed (the split and P1 use it), so the choice does not rest on any result. H's count also scored the same in all three seeds on every Phase 8 set (E1 1.000, E2 0.992, E3 1.000), so no seed would have done better on the registered numbers. Majority voting over seeds was not used: it would be a new system that Phase 8 never evaluated.
2. **C3 runs only where H uses it**, i.e. where parser v1.2 gives no count. H ignores C3 wherever the parser has a value, so the count is the same as running C3 everywhere. The reproduction check confirms that the smaller batches do not change C3's output.
3. **Presence and count are not reconciled.** P1 and H are different systems and can disagree: P1 says no lesion while H counts two, or the reverse. The record keeps both values as the systems gave them and flags the report (`presence_count_conflict`). A rule that overrode one with the other would be a new, unevaluated system.
4. **Fields that are not ready get no value.** The record does not carry parser v1.2's segments, size or attenuation as "low confidence" values. On Test the parser scores at least 0.976 on them, but they failed the registered control, and a value in the output would be read as a result.
5. **The frozen files are checked at load.** Every file the routed systems run (code, configs, P1, C3 seed 42 weights and run manifest) must match its hash in `candidates_freeze.json`. A changed file stops the pipeline. Changing a routed system therefore means a new freeze and a new evaluation, not a quiet edit.
6. **"10+".** The count is a class, as in Phase 8 (`"0"`–`"9"`, `"10+"`). `fields[count].value` keeps the class. `liver_lesions.lesion_count` is an integer, so `"10+"` becomes 10 there.

## The record

`PipelineRecord` (one per report):

- `liver_lesions`: `has_lesion` from P1, `lesion_count` from H, `largest_lesion` always `null` (its fields are not ready).
- `fields`: one entry per field with `status` (`extracted`, `abstained`, `not_ready`), the routed `system` (`P1`, `C5`), the `source` that supplied the value (`P1`, `parser_v1_2`, `C3`), the `value` in Phase 8 target form, and a `score`. The score is P1's probability or C3's count softmax. It is **not calibrated**, and the parser has none.
- `evidence_spans`: when the parser supplied the count, its verbatim spans, with offsets into the **input** text (mapped back from the liver-only text; a span that does not map verbatim is dropped). P1 and C3 give no spans.
- `missing_or_unclear`: the parser's reason when the count is empty (for example `unquantified`).
- `review_flags` and `needs_review`:

| Flag | When |
|---|---|
| `presence_count_conflict` | P1's presence and H's count disagree (no lesion with count ≥ 1, or a lesion with count 0) |
| `count_abstained` | neither parser v1.2 nor C3 gave a count |
| `unquantified_count_from_c3` | the parser found a lesion statement with no number ("multiple", "several"), and the count is C3's: the H weakness recorded in plan §9 |
| `empty_liver_text` | the liver-only filter found no liver text; H's count then comes from C3 reading an empty text |
| `truncated_input` | C3 was used and the liver-only text is longer than its 512 tokens |

- `versions`: pipeline, liver-text filter, parser, P1 hash, C3 seed and weights hash, the hash of the Phase 8 results file, and the device.

## Reproduction check (Validation)

`scripts/nlp/pipeline_check.py` runs the pipeline on all 1,389 Validation studies, from the full `narrative_clean`. Test and Challenge-B are not opened. It was run with C3 on the GPU and on the CPU, with the same result:

| Check | Equal (GPU and CPU) |
|---|---|
| Liver-only text of the full report = the stored liver-only text | 1,389 / 1,389 |
| C3 seed 42, all four fields = the stored 6.2 Validation predictions | 1,389 / 1,389 |
| Pipeline count = H computed the Phase 8 way from parser v1.2 and the stored C3 predictions | 1,389 / 1,389 |

P1 is checked by its hash only. Its stored Validation predictions come from the Train-only model, not from the frozen Train + Validation model, so there is nothing to compare them with.

Descriptive, deciding nothing: on Validation the count came from the parser in 629 reports and from C3 in 740 (all of them reports where the parser found no lesion mention, reason `not_mentioned`), and was empty in 20 (all with the parser reason `unquantified`). These 20 are the only flagged reports. No presence/count conflict occurred, and no `unquantified_count_from_c3`. P1 was trained on Validation, so this conflict rate is optimistic.

## Running it

```
python -m scripts.nlp.run_pipeline --text "The liver shows two hypoattenuating lesions ..."
python -m scripts.nlp.run_pipeline --input reports.jsonl --output records.jsonl
```

A `.jsonl` input has `id` and `text` on each line; any other file is read as one report. The output is JSON Lines. C3 runs on the GPU when there is one, otherwise on the CPU. The base ClinicalBERT checkpoint is read from the local Hugging Face cache only, unless `--allow-download` is given. The report text never leaves the machine.

From Python:

```python
from liversira_ai.nlp.pipeline import Pipeline

pipeline = Pipeline.load()
record = pipeline.run_one(text, report_id="study-1")
records = pipeline.run([(id_1, text_1), (id_2, text_2)])
```

## Limits

- **No human reference.** Every Phase 8 number the routing rests on is agreement with source labels or LLM-built references, not clinical accuracy.
- **P1 on unfamiliar wording.** P1 is near perfect on AbdomenAtlas reports (Test 0.999, silver Test half 0.991) but scored 0.830 on the LLM-written Challenge-B (targeted items 0.796, negative items 0.833; `phase8_results.json`). On reports written differently, expect more `presence_count_conflict` flags. Two one-sentence reports written by hand while building the pipeline both triggered it: "The liver shows three lesions in segment 2" (P1 0.38, no lesion; count 3), and "No focal liver lesion" (P1 0.72, lesion; count 0).
- **The Validation conflict rate is optimistic.** Validation had no presence/count conflict, but P1 was trained on Train and Validation (`learned_presence_word_logreg_final_model_manifest.json`: `splits: ["train", "val"]`, 7,871 records). The only real reports P1 never saw are Test, which is closed. No unbiased conflict rate exists for now.
- **Unquantified counts** ("multiple", "several", "a cluster of" lesions). Phase 8 recorded this H weakness before Challenge-B (plan §9): parser v1.2 rightly gives no count, and H then takes C3's. On Challenge-A `count/unquantified` the parser scored 1.00 and H 0.43, so C3's count there is more often wrong than right. Phase 8 could not test it, because Challenge-B has no such subtype. The pipeline keeps C3's count, as H does, and flags it `unquantified_count_from_c3`. When C3 gives no count either, the count is empty and flagged `count_abstained`. On Validation, all 20 unquantified reports ended that way, and C3's 740 counts all came from reports that never mention a lesion.
- **CPU vs GPU.** C3's stored predictions were made on the GPU in bf16; on the CPU it runs in float32. On Validation both reproduce every stored prediction (`pipeline_check_cuda.md`, `pipeline_check_cpu.md`). That shows agreement on these 1,389 texts, not identical arithmetic: a borderline item elsewhere could still differ.
- **Text only.** The input must already be clean report text. See the deferred items above.
