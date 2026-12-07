# Amendment 10 (draft): the Phase 9 record says why a count is what it is

**Status:** approved by Zeyad on 7 December 2026 and merged to `main` the same day (pull request #13), **before team review**. The team has not reviewed it yet; any change it asks for goes in a new pull request. **Step A is implemented** (pipeline 1.1.0, record schema 1.1; pipeline 1.2.0 takes liver-only input, section 4.1); step B waits for the held-out result.
**Follows:** Amendments 1–9 of `docs/nlp/phase8_analysis_plan.md`. If approved, it is appended there as Amendment 10.
**Branch:** `feat/nlp-parser-v1-3`. Parser v1.3 and the candidates are frozen (`results/nlp/parser_v1_3/freeze.json`, refrozen on 7 December 2026 for liver-only input: the liver is the parser's only organ, and every sentence it reads is the liver's).

> **Every NLP number in this project is on CT reports; the project will work on liver ultrasound reports.** All 9,262 reports in the NLP data (`master_records.jsonl`, AbdomenAtlas) are CT: 7,743 use CT wording (HU, attenuation), and none uses ultrasound wording (hypoechoic, hyperechoic, echogenic, ultrasound). P1, C3 and both parsers have never seen an ultrasound report. No ultrasound report is available yet, so nothing here says how the system does on one. The attenuation field has no direct ultrasound meaning (echogenicity is the nearest), which is a decision for the team.

## 1. Why

The Phase 9 record (`schemas/pipeline_schema.py`) gives a count and a list of review flags. It does not say how the count was obtained. Several cases look the same to a reader:

- a count the report states;
- a count C3 guessed;
- no count because the report says "multiple" lesions;
- no count because the liver is not described at all.

The parser work after Phase 8 produces this information: `count_reason`, `borrowed_fields`, OCR repairs and a liver-description signal. None of it reaches the record yet.

This amendment adds that information to the record. It changes no frozen Phase 8 file and no Phase 8 result.

## 2. Two separate steps: schema now, candidate later

| Step | What changes | When |
|---|---|---|
| **A. Schema** | The new record fields, filled from the systems that run today: P1, parser v1.2 and hybrid H with C3. No system's output changes. | After this amendment is approved. |
| **B. Candidate** | H3+Z safe (parser v1.3, H3, the zero rule) replaces H for the count. | Only after it passes the registered held-out evaluation. |

Step A lets the review interface be built on the final record shape now. Every rule below says what it means in step A and in step B.

## 3. `count_reason`: a closed list

The reason is added to the count's `FieldResult`, as `reason`. Every count, including an empty one, has exactly one reason.

| Value | Meaning (one only) | Count | Step A (H) | Step B (H3+Z safe) |
|---|---|---|---|---|
| `explicit` | The parser read the count from the text: a number, listed lesions, or a stated absence of liver lesions (0). | value | yes | yes |
| `zero_rule` | The parser found no lesion statement, the liver is described, and P1 says no lesion: count 0. | 0 | never | yes |
| `unquantified` | The report states lesions without a number ("multiple", "several"). | empty | never (H asks C3; see `c3_fallback`) | yes |
| `liver_not_described` | The parser found no lesion statement, and the liver is not described. "Not mentioned" is not "not there". | empty | never | yes |
| `not_mentioned_p1_present` | The parser found no lesion statement, the liver is described, and P1 says lesion. C3 is not asked. | empty | never | yes |
| `c3_fallback` | The parser gave no count and C3's count is used. | value | yes | yes, except in the four cases above |
| `unresolved` | No system gave a count, or P1 was not available when the zero rule needed it. | empty | yes | yes |

Rules:

- `zero_rule` is the only way a count of 0 can come from a report without a negative statement. It needs all three conditions together.
- `unquantified` never enters the zero rule. The parser sets it only after it finds a lesion statement. A test checks this.
- In step A, H's existing flag `unquantified_count_from_c3` still marks a C3 count on an unquantified report. The reason is `c3_fallback`.
- Not adopted from the earlier draft: a split of `explicit` into "stated number" and "counted lesions". Neither parser v1.2 nor v1.3 reports that difference, and adding it would change the frozen v1.3.
- `missing_or_unclear` keeps its current form and values.

## 4. One signal for "the liver is described"

The system receives **liver-only text**: the other organs are removed before the text reaches the parser and C3. Parser v1.3 knows only the liver (rule M7), and every sentence it reads is read as the liver's, even one that never says "liver".

So there is one signal, from one source:

- **`liver_described` = the liver-only text is not empty.**
  - Step A: the input text that P1, parser v1.2 and C3 read is not empty (pipeline 1.2.0).
  - Step B: the same text, which parser v1.3 now reads too. Parser v1.3 no longer runs on the full report.
- **`empty_liver_text` stays,** meaning "the liver-only input text is empty". With one source, it fires exactly when `liver_described` is false.
- **`liver_signal_disagreement` is dropped.** It compared the filter with parser v1.3 on the full report, and that second signal no longer exists. The code stays in the schema's list but is never raised.

### 4.1 Where the liver-only text comes from: decided 7 December 2026, option 1

The system works on liver ultrasound reports only, and the text arrives liver-only. **Pipeline 1.2.0 does not run the liver-text filter;** P1, parser v1.2 and C3 read the input as given. On Validation (liver-only text made by the filter, standing in for the upstream step) the pipeline check still passes, with the same 220 P1 positives and 20 of 1,389 reports flagged.

The two options compared:

1. **From upstream.** The text arrives liver-only, and the pipeline does not apply the liver-text filter.
2. **From the frozen liver-text filter** (`liver_text.py`), applied to a full report. This is what the development scripts now do, and what the pipeline does today.

Measured on development data with option 2 (the filter, then parser v1.3):

| Set | Full report (before) | Liver-only text from the filter |
|---|---|---|
| Train-aug, count | 0.766 | 0.754 |
| Train-aug, zeros by the rule (H3+Z safe) | 3,486 right, 0 wrong | 3,465 right, **91 wrong** |
| Train-aug, `liver_not_described` | — | 95 |
| Validation, Challenge-A count | 1.000 | 1.000 |
| Presence challenge, parser errors | 1 of 494 | 0 of 496 |

The losses are the filter's, not the parser's:

- **91 wrong zeros:** 89 are `non_lesion/node` reports. The filter drops the liver lesion sentence that follows a lymph-node sentence, so the parser sees no lesion and P1 says none. Parser v1.3 on the full report is right on all 91.
- **95 `liver_not_described`:** OCR copies where "liver" is damaged ("lievr", "1iver"). The filter finds no liver text.
- **Liver-only text that never says "liver"** ("A 2.0 cm lesion is seen in segment 4."): the filter returns an empty text. Parser v1.3 reads it correctly, but C3 and the pipeline would see nothing.
- **A sentence about the liver and another organ** ("The liver and kidneys are unremarkable, except for three kidney lesions"): the filter keeps it, and the liver-only parser reads three lesions as the liver's.

**The real configuration, filter then parser v1.3, measured for other-organ text** (development sets read through the filter; aggregates only):

| Set | Items whose liver text still names another organ | Count errors among them |
|---|---|---|
| Train-aug | 4,784 | 8 |
| Validation | 500 | 0 |
| Challenge-A | 380 | 0 |
| Presence challenge (scored) | 154 | 0 presence errors |

- The 8 Train-aug errors are 4 real Train reports, each in both Train files. In each, the liver is normal and kidney (with pancreas or spleen) lesions are named in a sentence the filter keeps whole ("The liver and kidneys are unremarkable, except for three kidney lesions"). The liver-only parser counts them as the liver's (1 to 5 lesions; expected 0). Parser v1.3 with the v1.2 organ list was right on 4 and gave no count on the other 4.
- "Mass at the hepatic flexure of the colon": the filter drops the sentence (it names the colon), so nothing reaches the parser. A bare "Hepatic flexure: 2.5 cm mass." after a liver sentence is kept and read as a liver mass. This form was not seen in the data.
- The sentence behind the 8 errors is common in abdominal ultrasound reports. If the reports that arrive are abdominal, not liver-only, this error will repeat. **Check it on the first real ultrasound reports.**
- An organ list followed by a lesion with no organ ("The spleen, liver and pancreas are normal. A 2.0 cm lesion is present.") is kept, and the lesion is read as the liver's.

With option 1, none of these four arises, but the upstream step must remove the other organs reliably. With option 2, the frozen filter's limits stay, and the zero rule must not be adopted on its results.

The development sets are full CT reports, so the measurements above still go through the filter. They therefore include its losses, which real liver-only input does not have. One limit stays with option 1 until step B: frozen parser v1.2 needs the word "liver" to read a lesion, so on liver-only text without it the count is C3's. Parser v1.3 reads such text (M7).

## 5. Provenance fields

### 5.1 `borrowed_fields`

- Parser v1.3's list of fields whose value came from another lesion (rule M4). The value stays in the record. Scoring counts it as unanswered.
- A statement about every lesion ("all are hypoattenuating") is not borrowing. Parser v1.3 already handles this, and a test covers it.
- **`null` means "not computed"; `[]` means "computed, nothing borrowed".**
  - In step A it is `null`: parser v1.2 does not compute it.
  - Today it can only ever concern segments, attenuation or diameter, and those are `not_ready` in the record. It becomes visible when those fields are routed.

### 5.2 `repairs`

A list of the OCR repairs parser v1.3 made:

```json
{"original": "segmcnt", "replacement": "segment", "start": 112, "end": 119}
```

- `start` and `end` are offsets into the input text, so `text[start:end] == original`.
- Evidence spans keep quoting the input as written, never the repaired text.
- Only repairs that were made are listed. Words that were considered and left alone are not.
- `null` in step A (parser v1.2 repairs nothing). `[]` in step B when nothing was repaired.
- The parser already produces this (`ParsedLiverReport.repairs`, in the frozen v1.3).

### 5.3 Flag `value_from_repaired_word`

- Fires when an evidence span of a routed field overlaps a repair, meaning the repaired word decided the value. For example, "hyp0attenuating" read as hypoattenuating.
- The flag's detail names the field and the original word.
- The overlap is computed in the pipeline from the offsets in 5.2. No parser change is needed.
- A repair that decided nothing gets the info flag `ocr_repaired` instead (section 6).

## 6. Flag severity

Each flag gets a `severity`: `critical`, `review` or `info`.

| Flag | Severity | Step |
|---|---|---|
| `presence_count_conflict` | critical | A, B |
| `empty_liver_text` | critical | A, B |
| `liver_not_described` | critical | B |
| `count_abstained` | review | A, B |
| `unquantified_count_from_c3` | review | A |
| `truncated_input` | review | A, B |
| `value_from_repaired_word` | review | B |
| `borrowed_value` | review | when segments, attenuation or diameter are routed |
| `ocr_repaired` | info | B |

- `liver_not_described` and `empty_liver_text` rank above `truncated_input`. A report with no liver description cannot support any count. A truncated input still let C3 read 512 tokens.
- An empty count with reason `unquantified` or `not_mentioned_p1_present` still raises `count_abstained`, as it does today. The reason says why.
- **Note for the review interface:** `c3_fallback` is a reason, not a flag, so it does not set `needs_review`. On Validation, 740 of 1,389 counts are C3's and carry no flag. The interface must sort and filter by `count_reason` as well as by flags; otherwise counts that came from C3 never reach a reviewer. But all 740 Validation C3 counts are 0 (reports with no lesion mention), and all 740 are right. Showing every `c3_fallback` would put more than half the reports in review. **The interface should show C3 counts above 0 first.** Once H3+Z safe is adopted (step B), most of these zeros become `zero_rule`.

## 7. `needs_review` keeps its meaning and its values

- Definition: `needs_review` is true when at least one flag has severity `review` or `critical`.
- All five existing flags are `review` or `critical`, so in step A **every record gets the same `needs_review` as before**. A test checks this on all 1,389 Validation reports.
- Only `info` flags can be present without setting it.
- In step A the pipeline raises only the five existing flags. None of the new flags (`liver_not_described`, `value_from_repaired_word`, `borrowed_value`, `ocr_repaired`, `liver_signal_disagreement`) can fire, because the systems that would raise them are not routed. So `needs_review` cannot change on any input, OCR copies included, and no separate OCR check is needed. Checked on all 1,389 Validation reports, with C3 on the GPU and on the CPU: 20 flagged, the same as pipeline 1.0.

## 8. Versions and compatibility

- `PIPELINE_VERSION` goes from 1.0.0 to 1.1.0, and `ComponentVersions` gets `record_schema: "1.1"`.
- Every new field has a default (`reason`, `liver_described`, `borrowed_fields`, `repairs`: `null`; `severity`: `review`). So a 1.0 record still loads with the 1.1 model. `reason` defaults to `null`, not `unresolved`: a 1.0 record never said why, and `unresolved` would claim it did.
- A missing field never reads as a verified value.
- Nothing is renamed or removed. `liver_lesions`, `fields`, `evidence_spans`, `missing_or_unclear`, `review_flags` and `needs_review` keep their meaning.
- Frozen Phase 8 files do not change. `check_frozen()` must still pass.

## 9. Tests required before merging step A (done: `tests/test_pipeline.py`; test 4 also by `scripts/nlp/pipeline_check.py`, 20 of 1,389 either way)

1. Reason `explicit`: a stated number, listed lesions, a stated absence.
2. Reason `c3_fallback`: parser v1.2 gives no count. An unquantified report keeps `unquantified_count_from_c3`.
3. Reason `unresolved`: neither system gives a count.
4. `needs_review` is unchanged on all Validation records (step A against the current pipeline output).
5. `liver_described` equals `bool(liver_text)` in step A.
6. `borrowed_fields` and `repairs` are `null` in step A.
7. A 1.0 record loads with the 1.1 model.
8. End-to-end serialization of a record with every new field set.

Before step B, also test:

9. Each H3+Z safe reason: no liver, P1 absent, P1 present, P1 unavailable.
10. `unquantified` never becomes 0.
11. A borrowed segment stays in the record and is listed; a group statement is not listed.
12. Repairs are listed with offsets, and the evidence is unchanged.
13. `value_from_repaired_word` fires only when evidence overlaps a repair.
14. Liver-only text that never says "liver" is read (parser v1.3, M7).

## 10. Evidence so far (development data only)

From `results/nlp/candidates_v2/zero_rule_dev.md`, every report read as liver-only text from the frozen filter (section 4.1). P1 was fit on Train + Validation, and every set below is built from those reports, so **every number involving P1 is optimistic**.

| Set | H3 | H3+Z safe |
|---|---|---|
| Validation count (1,343 scored) | 1.000 | 1.000 (737 zeros by the rule, 0 wrong) |
| Train-aug, zeros by the rule | n/a (no C3 predictions on Train) | 3,465 right, 91 wrong (all from the filter; section 4.1) |
| Challenge-A count | 1.000 | 1.000 (no report reaches the rule) |
| Presence challenge `liver_removed` (150) | not measured (no C3 predictions) | 0 wrong zeros, 150 left empty |

- Without the "liver described" condition, the rule gave 146 wrong zeros on `liver_removed`.
- The 10 wrong zeros first seen in Train-aug came from parser gaps: liver lobes, OCR-damaged lesion words, and "rn" read for "m". They were fixed in parser v1.3, which is now frozen.
- None of this is held-out evidence.

## 11. Not decided here

These five decisions are for the team and the physician, and must be made before the registered plan and the held-out set:

1. Definition of the largest lesion: longest diameter or volume.
2. For ultrasound: attenuation, echogenicity, or neither (and, for CT, which contrast phase the attenuation label refers to).
3. The metric and the coverage floor.
4. The control size: 189 items if no error is allowed, 280 if one is.
5. Where the first real ultrasound reports come from, and whether they are liver-only or full abdominal reports (section 4.1).

## 12. What this amendment does not allow

- Editing frozen Phase 8 files, or frozen parser v1.3 without a new freeze.
- Replacing H with H3+Z safe before the held-out result.
- A count of 0 outside the `zero_rule` conditions.
- Treating a borrowed value as verified.
- Quoting repaired text as evidence.
