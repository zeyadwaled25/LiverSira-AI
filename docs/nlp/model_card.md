# Model card: LiverSira NLP, release 1.0.0

> **Not for clinical use.** Every number below is agreement with source labels or LLM-built references on **CT** reports. No person checked any of it, and the system has never been evaluated on an ultrasound report.

## What it is

Liver-only report text goes in. One validated `PipelineRecord` (record schema 1.1) comes out. It runs on one machine and calls no LLM or outside service.

| Field | What gives it | Value in the record |
|---|---|---|
| presence | **P1**: frozen TF-IDF + logistic regression, threshold 0.5 | `has_lesion`, with P1's probability as `score` |
| count | **C5, hybrid H**: parser v1.2; where it gives no count, C3 (ClinicalBERT, seed 42) | `"0"`–`"9"`, `"10+"`, or empty, with a `reason` (`explicit`, `c3_fallback`, `unresolved`) |
| segments, attenuation, diameter_cm | nothing (`not_ready`) | no value: no candidate passed the Phase 8 control |

The record also carries the parser's verbatim evidence spans, review flags with a severity, `needs_review`, and the version of every component. Design and decisions: [`phase9_pipeline.md`](phase9_pipeline.md) and [Amendment 10](amendment_10_record_schema.md).

## Intended use

- **For:** turning liver-only report text into a structured record in this graduation project, with a person checking every report the record flags.
- **Not for:** diagnosis, triage or any decision about a patient; reports of other organs; segment, size or attenuation values (the record gives none).

## Versions

| Component | Version |
|---|---|
| Release | 1.0.0, manifest `results/nlp/release/nlp_1.0.0.json` |
| Pipeline | 1.2.0 (liver-only input; the liver-text filter is not run) |
| Record schema | 1.1 |
| P1 | `learned_presence_word_logreg_final.joblib`, sha256 `333d4e2a…` |
| Parser | v1.2.0 |
| C3 | ClinicalBERT 6.2 extraction model, seed 42, weights sha256 `8145de7f…` |
| Routing | `results/nlp/phase8/phase8_results.json`, sha256 `c043195f…` |

The pipeline refuses to load if any routed file differs from the Phase 8 freeze (`candidates_freeze.json`). The server also refuses to start if a release file differs from the release manifest. `GET /versions` runs both checks on every call.

## Performance

From the single Phase 8 run (30 November 2026, [`phase8_report.md`](phase8_report.md)). The references are source labels found in the text (Test), and LLM-written, blind-checked items (Challenge-B). C3 seed 42 is the seed the pipeline runs; H scored the same in all three seeds.

| Field | Challenge-B targeted | Challenge-B control (needs ≥ 0.98) | Test, lesion-positive |
|---|---|---|---|
| count (H) | 1.000 (280) | 0.992 (120) | 1.000 (183) |
| segments (best: H) | 0.90 (100) | 0.850 (60) | 0.990 (208) |
| attenuation (best: H) | 0.917 (120) | 0.950 (60) | 1.000 (220) |
| diameter_cm (best: H) | 0.88 (100) | 0.850 (60) | 0.995 (220) |

| Presence (P1) | Accuracy |
|---|---|
| Test, 1,390 reports (source label) | 0.999 [0.996, 1.000] |
| Silver set, Test half, 116 (LLM annotators) | 0.991 |
| Challenge-B, 400 LLM-written items | 0.830 [0.790, 0.864] |

**Reproduction (Validation, 1,389 reports, GPU and CPU):** the pipeline gives the stored C3 predictions and the Phase 8 count on every report (`results/nlp/phase9/pipeline_check_{cuda,cpu}.md`).

## Behaviour on 20 fixed reports

`tests/test_pipeline_real_models.py` runs the real models on 20 short synthetic reports written for this check (`tests/fixtures/pipeline_reports.jsonl`) and requires the stored records. The reports were written to reach every path. They are not a sample of real reports, and the expected records are what the system gives, not a claim that it is right. GPU and CPU give the same records; the C3 scores differ by less than 0.001.

| Report | P1 (probability) | Count (source) | Flags |
|---|---|---|---|
| r01 "two hypoattenuating lesions in segment 6" | lesion (0.75) | 2 (parser) | |
| r02 "Three hypodense lesions" | lesion (0.58) | 3 (parser) | |
| r03 "A 2.4 cm hypoattenuating lesion" | lesion (0.96) | 1 (parser) | |
| r04 "Twelve hypodense lesions" | lesion (0.53) | 10+ (parser) | |
| r05 "The liver is normal in size. No focal liver lesion is identified." | **lesion (0.63)** | 0 (parser) | presence_count_conflict |
| r06 CT "No evidence of tumor ... in the liver" | none (0.04) | 0 (parser) | |
| r07 "normal in size and contour, mean HU 58" | none (0.08) | 0 (C3) | |
| r08 "multiple hypodense lesions" | lesion (0.94) | empty | count_abstained |
| r09 "Several small hypoattenuating foci" | lesion (0.55) | 1 (C3) | unquantified_count_from_c3 |
| r10 empty text | none (0.12) | **0 (C3)** | empty_liver_text |
| r11 whitespace only | none (0.12) | **0 (C3)** | empty_liver_text |
| r12 ultrasound "a 3.0 cm hypoechoic lesion" | lesion (0.70) | 1 (parser) | |
| r13 ultrasound "increased echogenicity ... No focal lesion" | none (0.12) | 0 (parser) | |
| r14 ultrasound "Two hyperechoic lesions ... 18 mm" | **none (0.11)** | 2 (parser) | presence_count_conflict |
| r15 "The liver shows three lesions in segment 2" | **none (0.38)** | 3 (parser) | presence_count_conflict |
| r16 "No focal liver lesion" | **lesion (0.72)** | 0 (parser) | presence_count_conflict |
| r17 OCR "two hyp0attenuating lesi0ns in segmcnt 4" | **none (0.29)** | 2 (C3) | presence_count_conflict |
| r18 "A 2.0 cm lesion is seen in segment 4." (no "liver") | lesion (0.62) | 1 (C3) | none |
| r19 "a 15 mm hypoattenuating lesion" | lesion (1.00) | 1 (parser) | |
| r20 a long normal liver text (> 512 tokens) | none (0.17) | 0 (C3) | truncated_input |

10 of the 20 are flagged. In every presence/count conflict above, the count is the right one and P1 is wrong.

## Known limitations: read before any use

- **CT only.** All 9,262 development reports are CT ([data card](data_card.md)). On ultrasound wording, P1 can miss lesions (r14: "two hyperechoic lesions", P1 0.11). Nothing measures this yet.
- **No human reference.** No person read any report or reference item.
- **P1 on wording unlike AbdomenAtlas.** 0.830 on Challenge-B, and 5 of the 20 fixed reports disagree with the count, including plain sentences (r05, r15, r16). The count is kept, and the report is flagged `presence_count_conflict`. The Validation conflict rate (0 of 1,389) is optimistic because P1 was trained on Validation.
- **An empty input still gets a count.** C3 reads the empty text and gives 0 (r10, r11). The record is flagged `empty_liver_text` (critical). Do not read the count of a flagged empty report.
- **Unquantified counts** ("multiple", "several"). Either the count is empty (`count_abstained`) or it is C3's, which was right 0.43 of the time on Challenge-A (`unquantified_count_from_c3`).
- **Text without the word "liver"** (r18). Parser v1.2 needs that word, so the count is C3's, with no flag. The review queue lists such counts above 0 (below).
- **OCR damage** (r17). Parser v1.2 misses damaged words, and the count falls to C3.
- **Scores are not calibrated.** P1's probability and C3's softmax are not probabilities of being right.
- **Long inputs.** C3 reads the first 512 tokens (`truncated_input`).

## Monitoring and review

`python -m scripts.nlp.monitor --records records.jsonl --queue review.csv` summarizes any set of records and sets each rate beside the Validation baseline (`results/nlp/phase10/monitor_validation.md`). On Validation: 20 of 1,389 reports need review (all `count_abstained`), P1 says lesion in 220 (15.8%), the count comes from the parser in 629, from C3 in 740 (all 0), and is empty in 20. Watch first:

- the `presence_count_conflict` rate (0 on Validation);
- `count_from_c3_above_0` (0 on Validation);
- `empty_input`;
- `not_ready_field_with_value` (must stay 0);
- the versions line, which must name one version.

`--queue` lists the reports to check, most urgent first: critical flags, then review flags, then unflagged C3 counts above 0. It writes ids and values only, never text.

## How to run

```powershell
python -m scripts.nlp.run_pipeline --input reports.jsonl --output records.jsonl
python -m scripts.nlp.serve        # http://127.0.0.1:8000, docs at /docs
```

- `POST /records` takes `{"id": "...", "text": "..."}` and returns the record.
- `GET /versions` returns the versions and the freeze checks.

The API keeps no report text: the access log has the method and path only. The model files are gitignored, and the base ClinicalBERT checkpoint is read from the local Hugging Face cache.

## Provenance

- Phase 8 plan and amendments: [`phase8_analysis_plan.md`](phase8_analysis_plan.md); freeze `results/nlp/phase8/candidates_freeze.json`.
- Release manifest: `results/nlp/release/nlp_1.0.0.json`.
- Freezing a release and making the next one: [`release_procedure.md`](release_procedure.md).
- Not in this release: [`after_1_0.md`](after_1_0.md).
