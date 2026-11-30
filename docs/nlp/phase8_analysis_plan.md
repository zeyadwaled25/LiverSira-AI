# Phase 8 analysis plan: the single final evaluation of extraction and presence

Status: **registered**. This plan was written before Challenge-B existed and before any candidate was run on Test. It is frozen together with the candidates; `results/nlp/phase8/candidates_freeze.json` records the hash of this file. Any later change must be an amendment, appended at the end with its date and reason. Any amendment made after a result has been seen must be labelled post hoc, and the original analysis must be reported too.

## 1. What runs once

Phase 8 is one run: one script, executed once. It is the only code that reads Challenge-B predictions or Test reports for extraction. Nothing is tuned, selected or re-run after it. Phase 6.2's Challenge Sets (v1, v2_liver, v3) were seen during development. They are used for diagnosis only, and none of their numbers enter this decision.

## 2. Candidates (closed list)

Every candidate reads the liver-only text `extract_liver_text(text).text` (liver_text v1.0.1).

| Id | Candidate | Frozen as |
|---|---|---|
| C1 | Parser v1.1 | `parser_v1_1.py` (frozen since Phase 5) |
| C2 | Parser v1.2 | `parser_v1_2.py` + `parser_v1_2_rules.py`: 14 rules, each justified by a Train-aug item (`results/nlp/parser_v1_2/train_aug_report.md`) |
| C3 | First extraction model (6.2), ClinicalBERT, seeds 13 / 42 / 87 | `config.json`, `models/transformers/extraction/clinicalbert/seed*/model.safetensors` |
| C5 | Hybrid H = C2 + C3 (rule in §4), one run per C3 seed. **The hybrid.** | `hybrid.py` (`hybrid_h`) |

Retired by Amendment 3, to keep the comparison simple: C4 (per-lesion model; it failed its own registered rule) and C6 (hybrid H2; it lost to H on Train-aug). The masked retraining of C3 (Amendment 3) did not meet its condition and is reported only. Their results stay in the repository; they are not run in Phase 8.

References, not candidates (Amendment 4): R1 Nemotron 3.5 Lightning and R2 Gemini 3.5 Flash-Lite, the Phase 7 API LLMs. They are never eligible (§6, deployability) and are not run in Phase 8; their Phase 7 results are the record.

Phase 7 (LLM extraction) candidates may join this list only by an amendment. The amendment must freeze their prompt, model id and settings the same way, and it must be made before the Phase 8 run starts (`freeze_candidates` refuses once `results/nlp/phase8/run_started.json` exists). Nobody who develops a candidate reads Challenge-B, so Challenge-B may be frozen before or after that amendment. After the run starts, the list is closed.

## 3. Evaluation sets

| Id | Set | Items | Reference |
|---|---|---|---|
| E1 | Challenge-B, targeted items | per the brief (`challenge_b_brief.md`) | labels written by the Challenge-B author |
| E2 | Challenge-B, `clean` and `negative` items (the control) | per the brief | same |
| E3 | Test, lesion-positive studies | studies whose source labels have a liver lesion | source-derived extraction targets (`targets_from_source`), as for Validation |
| E4 | Gold Set, Test half | the Test studies of the gold-set sample (`results/nlp/gold_set/gold_set_sample_manifest.json`) | finalized human annotation (`gold_standard.jsonl`) |

The Gold Set must be finalized before the run, as the roadmap requires. E4 is the only clinical (human) reference. It is reported per field with Wilson intervals, but it does not enter the decision rule, because it holds about 40 lesion-positive Test studies and is too small to separate candidates field by field. The Validation half of the gold set is not used here.

Challenge-B is used only once both of its hashes are recorded: the items hash, and the coverage hash (each item marked as a Train-aug family or `new`). Both are checked by `validate_challenge_b.py`. If the files do not match the recorded hashes, the run stops.

E3 scores verifiable fields only (§5, Amendment 3): a field whose source value is not found in the report text is left out, and the number left out is reported. Parser v1.1 (C1) is scored on it here under that scoring. Its earlier Test results (`results/nlp/parser_v1_1/test_evaluation.*`) stay as they are and are not replaced.

## 4. Hybrid rule H (fixed now)

For each study and each field:

- If parser v1.2 decides "no lesion" (presence False), H outputs count `0` and leaves the other fields empty.
- Otherwise, H takes parser v1.2's value for the field when it is not empty, and the first model's value (C3, same seed) when it is.
- Count classes, segment lists, attenuation labels and diameters pass through unchanged. There is no averaging and no thresholds.

H does not use the parser's `field_status` (added by Amendment 1, verified for count only). H2, which used it, was retired by Amendment 3.

Why H: parser v1.2 is deterministic and gives evidence spans for every value it outputs. The model fills only the fields the parser leaves empty. C3, not C4, is the fallback because C4 failed its registered rule in 6.2 (`runs_lesion/comparison.md`: it tags non-lesion sizes as lesions).

## 5. Metrics

Fields: `count` (classes `0`–`9`, `10+`, or unstated), `segments` (set of Couinaud segments 1–8, or unstated), `attenuation` (`hypoattenuating` / `isoattenuating` / `hyperattenuating`, or unstated), `diameter_cm` (largest lesion's longest dimension, in cm).

- **Correct.** A prediction must equal the target:
  - Segments are compared as sets.
  - A diameter must be within 0.05 cm.
  - An empty prediction is correct only when the target is unstated, and wrong otherwise.
  - **Real reports (E3, and Validation during development):** on a report with a lesion, a field whose source value is not found in the text has no verified target. It is not scored, and the count of such fields is reported (`extraction_targets.unverifiable_fields`, Amendment 3). Challenge-B and the Gold Set have human labels, so every field there is scored.
- **Per field.** Accuracy over the items that target the field, with a Wilson 95% interval and n. On E1 the pooled targeted accuracy is the primary metric.
- **Per subtype.** Accuracy with a Wilson 95% interval and n for every Challenge-B category × subtype, and for every coverage group (Train-aug family / `new`).
- **Seeds.** Model-based candidates (C3, C5) are reported per seed, plus the mean ± SD.
- **Paired tests.** On the items of each field, every candidate is compared with C2 using an exact McNemar test, per seed.
- **Descriptive only.** The following are reported but do not decide anything:
  - Accuracy on `new` items vs Train-aug-family items, per candidate.
  - E3 per field, beyond the guard in §6.
  - E4 (Gold Set) per field.
  - Abstention rate per field.

## 6. Decision rule (per field)

For each field, a candidate is **eligible** only if all of these hold:

1. **Control.** E2 accuracy ≥ 0.98 for every model seed.
2. **Clean data.** E3 accuracy ≥ (C1's E3 accuracy − 0.01) for every model seed.
3. **Deployable (Amendment 3).** It can run on patient reports under the Phase 9 data policy: it runs locally, or the project has a data agreement that allows the reports to be sent to its provider. A candidate that is not deployable is reported as a reference only.

Among eligible candidates, the one with the highest E1 accuracy wins (mean over seeds for model-based candidates). It replaces C2 only if all three of these hold:

- Its E1 accuracy is higher than C2's in every seed.
- The McNemar test against C2 on E1 has p < 0.05 in every seed.
- It is not C1, since C2 contains C1's rules.

Otherwise C2 is selected for that field. If C2 is not eligible either, the field is marked **not ready** for Phase 9.

The verdict is one system per field. It goes into Phase 9 as the per-field routing.

## 7. What may not change after the freeze

None of the following may change after the freeze:

- Candidate code and weights.
- liver_text.
- The hybrid rule.
- Metrics and tolerance.
- The decision rule.
- The candidate list, except through the Phase 7 amendment in §2.

If a bug is found in the scoring code, the fix is recorded as an amendment. If it is found after results were seen, both versions are reported.

## 8. Presence (Amendment 3)

Phase 6.1 left the presence decision to Phase 8; it is registered here the same way.

| Id | Candidate | Frozen as |
|---|---|---|
| P1 | TF-IDF + LR, the frozen Phase 5 model. **The default.** | `results/nlp/final_test/learned_presence_word_logreg_final.joblib` |
| P2 | ClinicalBERT presence model, seeds 13 / 42 / 87 | `scripts/nlp/transformers/presence/config.json`, `models/transformers/presence/clinicalbert/seed*/model.safetensors` |

ClinicalBERT is the only transformer candidate because every extraction model uses the same encoder, not because of its 6.1 Challenge result. Parser v1.1 presence is reported for reference: it abstains on reports that never mention a lesion, so it cannot serve as the presence system.

- **Sets.** Challenge-B (every item: `negative` = no lesion, the others = lesion), all 1,390 Test studies (source label), and the Gold Set Test half (descriptive).
- **Rule.** P2 replaces P1 only if, for every seed: its Challenge-B accuracy is higher with an exact McNemar p < 0.05, its Test accuracy is ≥ P1's − 0.01, and it is deployable (§6). Otherwise P1 stays.
- **Test.** P1's Test predictions already exist (Phase 5); they are re-scored, not re-run.

## 9. Known limitations (written before Challenge-B)

- **H and unquantified counts.** When a report states the count as unquantified ("Countless lesions", "A cluster of lesions"), parser v1.2 correctly leaves the count empty. H cannot tell this apart from a count the parser failed to read, so it takes the first model's count instead. On Challenge-A (v3 `count/unquantified`, 50 items) the parser scores 1.00 and H scores 0.43, which is the first model's own accuracy there. If Challenge-B contains such items, this weakness is expected to show in H's count accuracy. It is stated here before Challenge-B is written. H2 was the attempted fix; see Amendment 1.
- **H on order and listed counts (Amendment 4).** On Challenge-A, H keeps the parser's first-lesion values when the largest lesion is not listed first, and misses counts given as one lesion per sentence. This is an observation only; nothing was changed.

## Amendments

### Amendment 1 (23 November 2026): parser field status and hybrid H2

**Reason.** The Challenge-A diagnostics (`results/nlp/phase8/challenge_a_diagnostics.md`) showed the weakness in §8. Because it was found on Challenge-A, the fix was allowed one attempt only, checked on Train-aug only. It was not to be repeated or tuned on Challenge-A.

**Change.**

- **Parser v1.2:** now outputs `field_status` for each field (§4). This is additive: on all 21,964 Train-aug items its values are identical to the originally frozen `parser_v1_2.py` (commit `9b088a8`).
- **`hybrid.py`:** holds H (unchanged) and H2.

**The single attempt** (`results/nlp/phase8/amendment1_train_aug.md`):

- **Evidence:** no Train-aug item with an unquantified count has H wrong and H2 right. On Train-aug, the first model already leaves those counts empty (`count/vague`: 166 / 166 for both H and H2). The weakness is known only from the Challenge-A diagnostics.
- **Result:** H and H2 can differ on 871 Train-aug items (938 fields). There H is right on 934 fields (935 for seed 42) and H2 on 613, the same for seeds 13, 42 and 87.
- **Cause:** H2 empties correct model values wherever the status cue misses. The segment and attenuation cues are searched only in affirmative lesion clauses, so they miss attenuation stated in a separate or relative sentence and segments stated outside such clauses. OCR damage breaks the cue words. The loss is in `ocr` (all four fields) and in `real` and `repeat/multiple` attenuation. On `count/vague`, `segment/lobe` and `real` count and segments, H and H2 are equal.
- **Stopped** as the one-attempt condition requires. The status cues were not revised.

**Decision.**

- **H stays the primary hybrid (C5).** H2 is added as C6: exploratory, appendix only, never eligible (§2, §6).
- **Field status is kept.** Its semantics are documented as verified for count only (§4).
- **Known limitation recorded** in §8.

**Timing.** This amendment was made before Challenge-B was written: no `results/nlp/phase8/challenge_b_freeze.json` exists, and no candidate has read Challenge-B or Test. The candidates were re-frozen once, after Amendment 2 (`candidates_freeze.json`, `amendment` = 2).

### Amendment 2 (23 November 2026): line endings in the freeze hashes (tooling only)

**Reason.** On Windows with `core.autocrlf`, git may check text files out with CRLF. A raw-byte hash would then change even though the content did not, and `freeze --check` would fail for no real reason.

**Change.**

- A new `.gitattributes` stores and checks out text files with LF. Weights and other binaries are marked `binary`.
- The freeze hashes text files after normalizing CRLF to LF, and hashes binaries as raw bytes (`freeze_candidates.freeze_hash`). The Challenge-B validator normalizes the same way.
- No analysis, candidate or rule changed.

**Note on the original freeze.** The freeze in commit `9b088a8` hashed raw bytes for every file. Its hashes are kept in git history, and the new freeze file records the old method under `original_freeze` and `supersedes`.

**Timing.** Like Amendment 1, this was made before Challenge-B was written.

### Amendment 3 (23 November 2026): verifiable targets, a masked C3, simpler candidates, presence, deployability

**Reason.** A check on Train only, before any new run, showed that the reference for real reports was wrong. `targets_from_source` sets a field to null when the source value is not found literally in the text, and the scoring then demanded a null prediction. A null therefore meant "not checked", not "not stated". Example: a report with "a large mass ... six smaller lesions" states 7 lesions, and the parser reads 7, but its target was null.

- On the 1,029 real Train reports with a lesion, 158 count targets and 86 segment targets were such nulls.
- On Validation (220 lesion-positive reports), the same held for 46 counts and 24 segments.
- This produced almost all of the parser's Validation count and segment "errors": count 0.886 under the old rule, 1.000 when only verifiable fields are scored (`results/nlp/phase8/validation_rescored.md`).
- The 6.2 first model was trained to output null on these reports.

The evidence is from Train and Validation only. Challenge-A, Challenge-B and Test were not used.

**Changes.**

1. **Scoring.** On real reports with a lesion, unverifiable fields (`unverifiable_fields`) are not scored. This applies to Validation and E3 (§3, §5).
2. **C3.** Retrained with the loss of unverifiable fields masked (`config_v2.json`). Data, model, seeds and every other setting are identical. Before its results were seen, this condition was fixed: C3 becomes the masked model if, for every seed, its Validation accuracy (verifiable fields, lesion-positive) on each field is at least the 6.2 model's − 0.01. Otherwise C3 stays the 6.2 model and the masked model is reported only. The outcome is recorded below.
3. **Simpler list.** C4 and C6 are retired (§2).
4. **Timing.** The candidate list closes when the Phase 8 run starts, not when Challenge-B is frozen (§2). The freeze tool enforces this.
5. **Deployability.** A new eligibility condition (§6).
6. **Presence.** Registered in §8.

**Timing.** Made before Challenge-B was written, and before any candidate read Test.

**Outcome of change 2 (recorded after the masked runs).** The condition was not met. On Validation (verifiable fields, lesion-positive), the masked model beside the 6.2 model was:

| Seed | count | segments | attenuation | diameter |
|---|---|---|---|---|
| 13 | 1.000 vs 1.000 | 0.995 vs 0.974 | 1.000 vs 1.000 | 1.000 vs 1.000 |
| 42 | 0.994 vs 1.000 | 0.995 vs 0.974 | 0.995 vs 1.000 | 1.000 vs 1.000 |
| 87 | **0.977** vs 1.000 | 0.985 vs 0.974 | 1.000 vs 1.000 | 1.000 vs 1.000 |

Seed 87 is below 0.990 on count: it reads "five liver lesions" as 4. Masking removes about 15% of the real count labels from training. As registered, **C3 stays the 6.2 model**. The masked model (`config_v2.json`, `runs_v2/`) is reported only, and it is not a candidate.

Hybrid H gives the same Validation accuracy with either model (count 1.000, segments 0.995, attenuation 0.986, diameter 1.000), because H takes the parser's value whenever the parser reads one. The decision was taken by the rule alone.

### Amendment 4 (24 November 2026): the Phase 7 LLMs as references only; two H observations from Challenge-A

**Reason.** Phase 7 finished (`docs/nlp/phase7_report.md`), and §2 lets its models join the list only by an amendment made before the Phase 8 run starts. `results/nlp/phase8/run_started.json` does not exist. No candidate and no LLM has read Challenge-B or Test.

**1. References, not candidates.** Both models are frozen with the prompt and settings of Phase 7 (`results/nlp/llm/prompt_freeze.json`):
- prompt v2, hash `337a2921ba519b5b77b9ae48d3daf9dbc09148b980b61dc68d1f549779c4ec74`;
- few-shot examples `scripts/nlp/llm/few_shot_v1.json` (3 Train reports);
- pipeline `src/liversira_ai/nlp/llm_extraction.py` (schema, one retry, evidence check);
- both read the liver-only text, like every candidate.

| Id | Model | Provider | Settings |
|---|---|---|---|
| R1 | `nvidia/nemotron-3.5-lightning-30b-a3b` (open weights) | NVIDIA NIM, free tier | JSON schema, `max_tokens` 4,000, `chat_template_kwargs.enable_thinking` false, provider default temperature |
| R2 | `gemini-3.5-flash-lite` (closed) | Google Gemini API, free tier | JSON schema, `max_tokens` 4,000, provider default temperature |

- **Not in the routing decision.** Both are API models: the reports would be sent to a provider, and the project has no data agreement for patient reports. They fail the deployability condition (§6), so they are never eligible and never replace C2 or any field's verdict.
- **Not run in Phase 8 at all.** R1 and R2 read neither Challenge-B nor Test in the Phase 8 run, for three reasons:
  - Challenge-B is confidential to its author until the run.
  - A free tier may keep or use what is sent (Gemini's terms say so; NVIDIA's trial terms do not address training), which is at odds with a held-out set.
  - No Phase 8 decision would depend on them.

  Their Phase 7 results (`docs/nlp/phase7_report.md`) are the record.
- **A later, separate appendix (optional).** After the Phase 8 run, Nemotron (R1) may be run on Challenge-B as an appendix of its own, only after NVIDIA's data terms are reviewed and accepted by the team. It would be reported apart from the Phase 8 results and would never enter the decision or change a verdict. R2 is not run there.
- **Phase 7 coverage, for the record.** R1 ran every Phase 7 set (920 items). R2 is partial: Extraction Challenge v3 174 of 260 (no non-lesion subtype), and neither the repeat run nor Presence Challenge v1 ran (daily quota, Phase 7 Amendment 3). gpt-oss-120b was dropped in Phase 7 for the rate limit only and is not registered.
- **R1 as a possible local candidate later.** Its weights are open, so it could run locally and become deployable. That would be a new candidate, with its own amendment and freeze before the Phase 8 run starts. Nothing here registers it as one.
- **Freeze.** `freeze_candidates.py` now hashes the R1/R2 files (prompt freeze record, pipeline, few-shot examples and their check) like every candidate's. The LLM `config.json` is not hashed, because it holds the pacing; models and settings are fixed by `prompt_freeze.json`.

**2. Two H weaknesses seen on Challenge-A (observation only).** Challenge-A is diagnosis (§1), so this changes nothing: not H, not parser v1.2, not the decision rule. It is written down before Challenge-B, as the unquantified-count limitation was (§9). The full v3 numbers are in `results/nlp/phase8/challenge_a_diagnostics.json`:

- **Largest lesion not listed first (v3 `order/ascending`, 67 items).** Segments: C1/C2 0.09, C3 0.92, H 0.09. Diameter: C1/C2 0.00, C3 0.60, H 0.00. The parser answers with the first lesion's values instead of leaving the field empty, so H keeps them and never asks C3. The diagnostics `.md` lists only targeted rows, so this row shows only in the `.json`.
- **Counts given as one lesion per sentence (v3 `count/listed_sentences`, 50 items).** C1/C2 0.00, C3 0.01, H 0.01. The parser and C3 both miss them.
- **Expected effect on Challenge-B.** The brief asks for "which lesion is the largest" and for "lesions listed one by one so they can be counted" (`challenge_b_brief.md`). If Challenge-B holds such items, H's segment, diameter and count accuracy is expected to drop on them. In Phase 7, the LLMs read the listed counts better (0.85 on the 20-item subsample, both models). On order they are not consistent (R1 0.00–0.45 on `order` segments, R2 1.00 but partial). They are references and are not run in Phase 8, so neither result changes anything here.

**Timing.** Made on 24 November 2026, before Challenge-B was written and before any candidate or reference read Test. The candidates were re-frozen after this amendment (`candidates_freeze.json`, `amendment` = 4). The first version of this amendment (commit `c1d6adf`) allowed R1/R2 to run on E1–E3 as references. Before anything was run, and before the branch was shared, it was corrected the same day to "not run in Phase 8", and the candidates were re-frozen again under the same amendment number.

### Amendment 5 (24 November 2026): no human reference; an LLM silver set and an LLM-written Challenge-B

**Reason.** The team cannot provide two annotators, a clinician and an independent Challenge-B author before Phase 8, and the run needs both sets (§3). This amendment replaces the people with models. Every other part of the plan stays as it is, and what is lost is stated in change 4.

**1. Challenge-B (E1, E2): written by LLMs, label-first.** Code: `scripts/nlp/transformers/extraction/generate_challenge_b.py`, `src/liversira_ai/nlp/challenge_b_generation.py`.

- **Plan.** A planner model that sees only the brief (`challenge_b_brief.md`) chooses the subtypes. Code checks the brief's numbers: 60 / 60 / 280 items, at least 10 items per subtype, and at least 80 targeted items per field.
- **Truth first.** For every item, code samples a case: the number of lesions, and each lesion's segments, size (0.3–20 cm) and attenuation. One lesion is marked largest, and every other lesion is at most 1/1.15 of its size.
- **Writing.** A generator model writes the liver part of a report that describes the case the way the subtype asks. It labels what its own text states, under §3 of the brief. Code rejects the item if any of these hold:
  - a stated label contradicts the case;
  - a label is outside the label space or breaks the category rules;
  - the labelled diameter is not in the text;
  - the text mentions the instructions.
- **Blind check.** A verifier from another model family reads the text alone, with §3 of the brief, and labels it again.
  - The item is kept if all four labels agree.
  - If they do not, a second verifier from a third family reads it, and the item is kept only if this verifier agrees.
  - Otherwise the item is dropped.
- **Selection.** About 1.3× the needed items are generated. Each subtype's items are drawn from the accepted ones at random with a fixed seed, and near-duplicates (word Jaccard ≥ 0.85) are skipped. No candidate is run, and no candidate output is used anywhere in writing or selecting the items.
- **Models** (`scripts/nlp/llm/annotation_roles.json`):

  | Role | Models (family) |
  |---|---|
  | Planner | gpt-oss-120b (OpenAI, Groq) |
  | Generator | Gemini 3.5 Flash-Lite (Google) |
  | Blind verifiers | Qwen3.8-27B (Alibaba, Groq) reads two thirds of the items first and gpt-oss-120b one third; the second read goes to the other one |
  | Coverage | Gemini 3.5 Flash-Lite |

  The models were chosen by a smoke test before this freeze (`annotation_roles.json`, `model_choice`). Kimi K3.1 Pro and Gemma 4 on NVIDIA NIM timed out.
  - **One generator family.** This choice follows from the free-tier limits. Groq allows 200,000 tokens per model per day, and Gemini Flash-Lite allows 500 requests with no token cap. All writing therefore goes to Gemini, and the Groq models only read. The variety of constructions comes from the planner, which is another family.
  - **R1 and R2.** Nemotron (R1) has no Challenge-B role, so the optional R1 appendix (Amendment 4) is never run on items its own family helped select. Gemini (R2) writes the items, so R2 may never be scored on Challenge-B. It is not scored there anyway (Amendment 4).
- **Batches and pacing.** Several cases, texts or items go in one request: 10 cases per generation request, 5 texts per verification request, 10 items per coverage request (`settings.batch`). Each has its own id. Each is checked, labelled and kept on its own, exactly as if it had been sent alone. One that the batch answer lacks, or gets wrong in form, is asked again alone. Requests to different providers run at the same time (`settings.workers`), each paced under its provider's limits. Tokens per request are logged without any content (`python -m scripts.nlp.llm.roles usage`).
- **Independence.** Nobody on the team reads the items, the plan's descriptions or the labels. The scripts print subtype names and counts only.
- **Freezing, unchanged from the brief.**
  - Step 1 is `validate_challenge_b items`, run with `--author "LLM pipeline, Amendment 5"` and the three `--seen` flags answered `no`: the models saw none of those files.
  - Step 2, the coverage, is written by a model that reads the taxonomy, after step 1.
- **Set-up frozen before any item exists.** `results/nlp/phase8/challenge_b_generation.json` records the models, prompts and seed, and the hashes of the brief, the taxonomy, the code and the roles file. Every step refuses to run if any of them changed. After selection, the same file records the statistics, with no text:
  - the reasons items were rejected;
  - each field's agreement with the first verifier before filtering (the label-noise estimate);
  - how many items the first and the second verifier accepted;
  - the hash of the items file.
- **Data.** The items are sent to the providers' APIs, and Gemini's free tier may use its inputs (accepted in Phase 7 Amendment 1). The candidates run locally and are frozen, so this cannot reach them.

**2. Gold Set → silver set (E4).** Code: `scripts/nlp/silver_set.py`, `src/liversira_ai/nlp/silver_set.py`.

- **Sample and guidelines.** The same 234-study sample and blinded sheets, and the same guidelines (`gold_set_annotation_guidelines.md`). The models see the report text only, never the key or the source labels.
- **Models.**
  - Annotator A: Gemini 3.5 Flash-Lite (Google).
  - Annotator B: Nemotron 3.5 Lightning (NVIDIA, NIM, no daily token cap).
  - Adjudicator: gpt-oss-120b (OpenAI, Groq).

  These are three families, and none of them is a candidate. Nemotron is R1. A model cannot be scored against a reference it helped write, so R1 may never be scored on the silver set. It is not scored there anyway (Amendment 4).
- **Batches.** Six reports per annotation request and five per adjudication request (`settings.batch`), drawn in a fixed-seed random order so that one request mixes strata and splits. Each report is annotated, quote-checked and kept on its own. A row the batch answer lacks, or gets wrong in form, is asked again alone.
- **Quotes checked by code.** Every stated value needs a verbatim quote. The quote must be in the report, and the value must be visible in it (the Phase 7 evidence check). A failed check sends the row to adjudication, even when A and B agree.
- **Agreement and adjudication.** Agreement is computed by the same `compare_annotations` (Cohen's kappa). The adjudicator sees both rows and decides every field. A study is left unresolved, and out of the set, if the adjudicator answers `UNCLEAR` or its own quote fails. The number of unresolved studies is reported.
- **Outputs.**
  - `data/processed/nlp/silver_standard.jsonl`.
  - `results/nlp/silver_set/silver_set_summary.json`, with no study ids. It holds agreement with the source labels per field and split, also on the `label_conflict` stratum alone.
  - The human workflow (`gold_set.py`, `gold_standard.jsonl`) is left untouched, and `ground_truth.jsonl` is not modified.
- **Data.** Test reports (public, de-identified AbdomenAtlas) are sent to providers for the first time. They are read by annotators, not candidates, as the human gold set would have read them. R1 and R2 may never be scored on the silver set.
- **Frozen first.** The set-up is recorded in `results/nlp/silver_set/silver_set_freeze.json`.

**3. Plan text, read with this amendment.**

- **§3, E1/E2 reference.** The labels are fixed by a sampled case, written by the generator, and confirmed by a blind verifier from another family (change 1).
- **§3, E4.** E4 becomes the silver set's Test half (`silver_standard.jsonl`). Unresolved studies are left out and counted. "The Gold Set must be finalized before the run" now refers to the silver set. "E4 is the only clinical (human) reference" no longer holds: Phase 8 has no human reference.
- **§5.** "Challenge-B and the Gold Set have human labels" now reads: Challenge-B and the silver set have checked labels, so every field there is scored (on the silver set, every field of a resolved study).
- **§8.** "Gold Set Test half" now reads: silver set Test half (descriptive).
- **Unchanged.** The candidates, E3, the metrics and the decision rule. E4 was already descriptive, so no verdict depends on it.

**4. Limitations (added to §9).**

- No person reads any report or item. Results are reported as accuracy against LLM-built references, never as clinical accuracy.
- Challenge-B's text is written by models, so it may not read like a radiologist's report. The E3 guard on real reports stays.
- An item is kept only if a model from another family reads it the same way, so items that every verifier misreads are dropped. Challenge-B may therefore be easier than a human-written set. The share of items dropped is reported.
- The silver set's errors are correlated wherever all three models read a report the same wrong way. Three families and the quote check reduce this but do not remove it.
- The subtype examples in the brief were written by the team, before this amendment. The planner sees them, as a human author would have.
- One model family (Gemini Flash-Lite, a small model) writes every Challenge-B item, so the wording reflects one model's style. The planner (another family) chooses the constructions, and two other families must read each item the same way.
- In a batch, a model sees several reports or items at once. It is told to treat each one alone, and each answer is checked alone. Some influence between neighbours cannot be ruled out. Batches are drawn in a random order so that this influence is not tied to a stratum or a subtype.

**Timing.** Made on 24 November 2026, before any Challenge-B item exists (no `results/nlp/phase8/challenge_b_freeze.json`), before any silver-set annotation, and before any candidate read Test. The candidates were re-frozen after this amendment, because the plan changed (`candidates_freeze.json`, `amendment` = 5).

### Amendment 6 (27 November 2026): changes after the Amendment 5 pilot

**Reason.** A small pilot ran on the frozen Amendment 5 set-up (commit `89914d7`), as the team required before the full run. No candidate was run.

| Step | What ran | Result |
|---|---|---|
| Silver, annotators A and B | 2 batches each, 12 reports | 12/12 valid answers each |
| Challenge-B plan | gpt-oss, one call | a valid plan |
| Challenge-B generation | 2 batches, 20 items | 20/20 consistent with their cases |
| Challenge-B verification | 2 batches, 10 items | 10/10 accepted |

What the pilot showed:

1. **The plan was too concentrated.**
   - It had 12 subtypes, and five of them held 50 items each: 250 of the 280 targeted items.
   - Every field was tested by exactly 80 items, the minimum.
   - The planner's prompt had asked it to spread the targeted items over many constructions.
2. **The models write segment pairs with a slash.** Both annotators wrote locations such as "4/8", which the sheet format rejects. Each such row was asked again alone and then answered validly, so nothing was lost. The cost was extra requests: annotator B needed 9 requests for 2 batches.
3. **The load on gpt-oss is higher than estimated.**
   - 7 of the 12 rows would go to adjudication (58%), against the 25% assumed.
   - gpt-oss returned about 3.3 times the expected output tokens, because its reasoning counts as output on Groq.
4. **The quote check worked.** It caught 7 real model errors:
   - a missing quote;
   - a quote showing another segment;
   - "multiple" given as the quote for a count of 7;
   - a value copied in place of a quote.

The developer saw only what the scripts print: the pilot plan's subtype names, categories, sizes and targets. They did not see its descriptions, any item or any label.

**Changes.**

1. **Plan structure.** A plan now needs at least 12 targeted subtypes, each with at most 30 items (`challenge_b_generation.validate_plan`, and the same rule in the planner's prompt). These bounds only enforce what the prompt already asked. They name no phrasing. Everything else is unchanged:
   - 60 clean, 60 negative and 280 targeted items;
   - at least 10 items per subtype;
   - at least 80 targeted items per field.

   The planner writes a new plan from scratch.
2. **Location notation.** In the silver set, a location made only of segment numbers 1–8 joined by "/" or "," is read with commas: "4/8" becomes "4,8", and "1/3,8" becomes "1,3,8" (`silver_set.normalize_location`). Nothing else changes:
   - Values such as "4a/4b", "4/8 or 5" and "4/9" are left as written, so the value check still rejects them.
   - Quotes are never changed, and the quote check is unchanged.
   - Challenge-B labels are JSON lists and are not affected.
3. **First reads of Challenge-B items.** Qwen now reads three quarters of the items first and gpt-oss one quarter (two thirds and one third before). The second verifier reads an item only when the first one disagrees. So gpt-oss now reads a quarter of the items, plus the disagreements among Qwen's items. This is a change in who reads first, and it saves little. The load on gpt-oss is mostly silver adjudication, and this change does not touch it.
4. **Revised estimate (`roles estimate`).**
   - It now uses the 58% adjudication share (rounded to 60%) and the 3.3× output factor from the pilot.
   - gpt-oss needs about 370,000 tokens against Groq's 190,000-a-day client cap, so the full run takes about two days. Every step stops cleanly at a cap and resumes from its checkpoint.
5. **Re-freeze.** Both set-ups are re-frozen with `--amend 6`. Each new record keeps the old one under `previous`.

**Pilot data.**

- **Challenge-B.** The pilot plan, its 20 items, their verdicts and their cached model answers are moved out of the working folder to `data/processed/nlp/challenge/challenge_b/pilot_amendment5/` (untracked; nobody reads them). None of them can enter the final 400:
  - the re-freeze refuses while they are still in place;
  - the new run starts with an empty cache.

  Their hashes and counts, with no text, are kept in `results/nlp/phase8/challenge_b_pilot_amendment5.json`.
- **Silver set.** The 12 pilot rows of each sheet stay. Their prompts and models are unchanged, and their quote checks were run again under the new code, with the same result.

**Unchanged.** The 400 items and their split, the acceptance rules (case consistency and blind agreement), the label rules, the candidates, and the decision rule. No candidate output is used anywhere.

**Timing.** Made on 27 November 2026, after the pilot and before the full run. No Challenge-B item is frozen, and no candidate read Challenge-B or Test. The candidates were re-frozen after this amendment, because the plan changed (`candidates_freeze.json`, `amendment` = 6).

### Amendment 7 (27 November 2026): adjudication requests under Groq's per-request limit (tooling only)

**Reason.** In the full run, 12 of the 21 silver adjudication batches failed with error 413. Groq counts a request's input plus its `max_tokens` against 8,000 tokens per minute, and a batch of 5 reports with `max_tokens` 6,000 asked for up to 8,272. No answer was lost: the failed batches were left for the next run. The 9 batches that went through (43 rows resolved, 1 unresolved) are kept.

**Change.** In `scripts/nlp/silver_set.py`:

- The adjudicator gets 4 reports per request and `max_tokens` 4,000.
- If a batch is still rejected with 413, each of its reports is asked alone.

Nothing else changes: the model, the prompts, the rules, the quote check, the other roles and settings, and Challenge-B. Only the silver set-up is re-frozen (`--amend 7`), and so are the candidates, because the plan changed.

**Timing.** Made on 27 November 2026, during the full run, before the silver standard was finalized. No candidate read Challenge-B or Test.

### Amendment 8 (28 November 2026): Challenge-B acceptance on the fields each item is scored on

**Status: post hoc.** This amendment was made after the blind reads of the full run were seen: their counts and their field-by-field agreement. It was made before any item was selected or frozen. No candidate has been run, and no candidate result exists.

**Reason.** The full run generated 600 candidates, and 586 of them were consistent with their cases. Every one was read blind. Under the Amendment 5 rule (all four labels must agree), 359 were accepted and 227 rejected, and 8 subtypes fell short of their size. Three examples:

| Subtype | Accepted |
|---|---|
| `count_in_words` | 1 of 30 |
| `segments_roman_numerals` | 0 of 29 |
| `diameter_cm_range` | 0 of 30 |

Almost every rejection was on a field the subtype does not test: segments, attenuation or diameter on a count subtype, and so on. The second verifier rescued only 9 of 236. The generator labels the fields an item does not test less reliably. §5 never scores those fields: a targeted item is scored on its `targets`, a clean item on all four fields, and a negative item on count. The Amendment 5 rule therefore dropped items for labels that are never used. Generating more items would not help: the same subtypes fail the same way.

**Change.**

- **Acceptance.** A candidate is accepted when a blind read agrees with the generator on every field the item is scored on (`challenge_b_generation.tested_fields` and `decide`):
  - for a clean item, that is still all four fields;
  - for a negative item, it is still count;
  - for a targeted item, it is now its targets only.

  The other conditions are unchanged:
  - the case-consistency check, on every stated label;
  - the verifier families;
  - the order of the two reads;
  - the selection by fixed seed;
  - the near-duplicate rule.
- **Existing verdicts.** They are re-decided from the reads already stored. Nothing is read again, and the reads are not edited. The freeze record keeps the hashes of the plan, the candidates, the batches and the reads (`--keep-work`), and the generation record counts how many verdicts changed and how many the Amendment 5 rule had accepted.
- **Untargeted labels.** In a targeted item, the labels of the fields it does not test stay as the generator wrote them. The item's `notes` say so: they are not verified and must not be scored. §5 already scores only the targets.

**Effect, counted before selection.** Under the new rule, 582 of the 586 consistent candidates are accepted, and every subtype reaches its size.

On the tested fields, the blind verifiers agree with the generator almost every time. The targeted items are therefore unambiguous to the LLM readers. Whether they are hard for the candidates is unknown until Phase 8, which is by design. This is stated now, before any candidate reads Challenge-B.

**Timing.** Made on 28 November 2026, before selection, before the Challenge-B freeze, and before any candidate read Challenge-B or Test. The candidates were re-frozen after this amendment, because the plan changed (`candidates_freeze.json`, `amendment` = 8).

**Correction before the items freeze (28 November 2026).** The pre-freeze audit found that the 20 targeted items testing all four fields were also marked as having unverified fields. They have none. The notes rule was corrected, the set-up was re-frozen under this amendment, and the selection was run again. The selection is deterministic: same seed, candidates and reads, so the same 400 items with the same labels. Only those 20 notes changed, and the items hash with them.

### Amendment 9 (28 November 2026): Challenge-B coverage written again, by Qwen, with a stated basis

**Status: post hoc.** This amendment was made after the first coverage run was seen (its counts only). It was made after the items freeze (`results/nlp/phase8/challenge_b_freeze.json`, items hash `c9f79c14…`) and before the coverage freeze. No candidate has been run.

**Reason.** Gemini 3.5 Flash-Lite marked 396 of the 400 items `new` and 4 `count/only_one`.

- The taxonomy has a `segment/roman` family, yet all 29 items of `segments_roman_numerals` were marked `new` or `count/only_one`.
- The taxonomy says "if unsure, `new`", and the model appears to have used `new` by default instead of comparing the families.
- Coverage is descriptive (§5) and never decides anything. Frozen like this, though, it would make the `new` vs Train-aug comparison meaningless.

**Change.**

- **Model.** Coverage is written by Qwen3.8-27B (Alibaba, Groq) instead of Gemini Flash-Lite. Qwen also verifies items, but it does not decide coverage there. It sees the taxonomy and one batch of items, as Gemini did.
- **Prompt.** For each item the model now does three things:
  - it compares the families that carry a tested field;
  - it gives a family id only when the item uses that construction;
  - it gives `new` only after that comparison, with a basis: `no_family`, or `unsure`, which the taxonomy counts as `new`.

  Each answer carries a one-sentence reason. The taxonomy and its rules are unchanged.
- **What is kept.**
  - The basis and reasons stay in the working folder, which is untracked.
  - The generation record (`coverage_run`) keeps the counts by value, by basis, and by subtype × family.
  - The coverage file keeps the format the validator requires (family id or `new`).
- **Batches.** Ten items per request. A batch that Groq rejects as too large (413) is split in half until it fits.
- **The first run.** Gemini's coverage file and answers are moved out of the working folder to `data/processed/nlp/challenge/challenge_b/coverage_gemini_amendment5/`. Their hashes and counts are in `results/nlp/phase8/challenge_b_coverage_gemini.json`.
- **Re-freeze.** Only the Challenge-B set-up is re-frozen (`--amend 9 --keep-work`). After the items freeze this is allowed only before the coverage freeze. The selection record is carried over unchanged. The items, their labels, the plan, the candidates and the reads are not touched.
- **The silver set is final.** `silver_standard.jsonl` exists, and `finalize` refuses to overwrite it. Its freeze record keeps the roles-file hash from Amendment 7. The roles file now differs from it only in `cb_coverage` and one note, and no silver step runs again.

**Cost.** Each request carries the taxonomy (about 3,300 tokens). Forty requests therefore need about 250,000 tokens, against Qwen's 190,000-a-day client cap, so the run may finish on the next day. It stops cleanly at the cap and resumes from its saved answers.

**Timing.** Made on 28 November 2026, after the items freeze and before the coverage freeze. No candidate read Challenge-B or Test. The candidates were re-frozen after this amendment, because the plan changed (`candidates_freeze.json`, `amendment` = 9).

**Correction during the coverage run (28 November 2026).** The first 90 items took about 175,000 tokens instead of about 60,000. Qwen often wrote the basis of a `new` answer as `new` (21 answers), or wrote `no_family` as the value (6 answers). Each such answer was asked again alone, with the whole taxonomy. Both mix-ups are now read without changing their meaning:

- `no_family` or `unsure` given as the value becomes `new` with that basis.
- `new` given as the basis becomes basis `unspecified`.

The taxonomy counts every kind of `new` the same, so the coverage value is unaffected. Only the descriptive basis is unspecified. A family id with a wrong basis is still rejected. The prompt is unchanged, so the 90 answers already saved stand. The set-up was re-frozen under this amendment.

**Second correction during the coverage run (29 November 2026, tooling only).** The run stopped with a rate-limit error after 120 more items (210 of 400 done). This was Groq's per-minute limit, not the daily cap: a coverage request is about 5,600 tokens with the taxonomy, so two requests a minute exceed 8,000 tokens per minute. The coverage role is now paced at one request a minute (`annotation_roles.json`, `cb_coverage.limits.rpm` = 1). Nothing else changes, and the saved answers stand. The set-up was re-frozen under this amendment.

**Result and what the coverage measures (30 November 2026, recorded before the coverage freeze).** Qwen marked all 400 items:

| Coverage | Items |
|---|---|
| A Train-aug family | 44, spread over 17 families |
| `new`, basis `no_family` | 330 |
| `new`, basis `unspecified` | 22 |
| `new`, basis `unsure` | 4 |

The counts by subtype are in `challenge_b_generation.json` (`coverage_run`).

- **What it measures.** The prompt asks the model to mark the first tested field that a family describes, and every targeted subtype lists `count` first in its `targets`. In practice, therefore, the coverage of a targeted item says whether the wording of its first tested field with a family, mostly the count, matches a Train-aug template. It does not describe the field the subtype is named after. For example, the 20 `segments_roman_numerals` items have no `segment/roman` mark (17 `new`, 2 count families and 1 order family).
- **How it is reported.** It is reported under that definition only.
- **Its limits.** The `new` vs Train-aug comparison (§5, descriptive) rests on 44 family items and mostly reflects count wording, so it is weak. It is reported with that caveat, and no conclusion about the named field of a subtype is drawn from it.
- **Effect on the decision.** None: coverage never enters the decision rule.

