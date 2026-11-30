# Phase 8 report: the single final evaluation of extraction and presence

Phase 8 ran once on 30 November 2026, as registered in `docs/nlp/phase8_analysis_plan.md` (Amendments 1–9). One script (`scripts/nlp/transformers/extraction/phase8_run.py`) ran every frozen candidate on Challenge-B, Test and the silver set's Test half, scored them, and applied the decision rules. It produced the numbers below. Nothing was tuned, re-run or selected afterwards. The full tables, with every seed and every Wilson interval, are in `results/nlp/phase8/phase8_results.{md,json}`.

**What these numbers are.** No person read any report or any Challenge-B item (Amendment 5):

- Challenge-B was written by an LLM and checked by blind LLM readers from other model families.
- The silver set was annotated and adjudicated by LLMs.
- Test targets come from the source labels, kept only where the text states them.

Every accuracy here is agreement with these references. None of it is clinical accuracy.

## Verdicts: the per-field routing for Phase 9

| Field | System for Phase 9 | Rule (plan §6, §8) |
|---|---|---|
| count | **C5, hybrid H** (parser v1.2, then ClinicalBERT where the parser is empty) | eligible, highest E1, beats C2 in every seed with McNemar p < 0.05 |
| segments | **not ready** | no candidate passes the control (E2 ≥ 0.98) |
| attenuation | **not ready** | no candidate passes the control |
| diameter_cm | **not ready** | no candidate passes the control |
| presence | **P1, TF-IDF + LR** (unchanged) | P2 does not beat P1 with p < 0.05 in every seed |

"Not ready" is the outcome the plan registered for a field where C2 itself is not eligible. It does not mean the parser is unusable on real reports: on Test, every candidate scores at least 0.976 on these fields (E3, below). It means the fields failed the registered control on Challenge-B. The reason is in its own section below.

## The run

- **Freezes checked before the run.**
  - Candidates: `candidates_freeze.json`, amendment 9, unchanged.
  - Challenge-B: items hash `c9f79c14…`, coverage hash `217a1005…`.
  - Silver standard: `44bee587…`.

  Then `results/nlp/phase8/run_started.json` was written, which closed the candidate list. It records the script's hash (`7217f011…`) and the commit (`274245f`).
- **Dry run first.** The script was first run on development data only: Validation stood in for Test and for Challenge-B, and the silver set's Validation half for E4. Two checks passed:
  - The frozen C3 and P2 models reproduced all 1,389 stored Validation predictions in every seed.
  - The E3 code gave exactly the Validation numbers of `validation_rescored.md`.
- **Runtime.** The real run took 54 seconds on one GPU. It did not stop on an error, so it was never resumed.
- **Readings of the plan fixed in the script before the run.**
  - **Scored fields (§5, Amendment 8):** a targeted item is scored on its targets, a clean item on all four fields, and a negative item on count.
  - **Liver-only text:** every extraction candidate reads it, Challenge-B included. For the 400 items the filter changed no text.
  - **Presence inputs:** the presence models read what they were trained on. For a Test study, that is the full report.
  - **Ties:** a tie for the best E1 score is resolved by checking each tied candidate against the replacement conditions.

| Set | Items | Reference |
|---|---|---|
| E1, Challenge-B targeted | 280 (count 280, segments 100, attenuation 120, diameter 100) | generator labels, confirmed blind |
| E2, Challenge-B control | 60 clean (all four fields) + 60 negative (count) | same |
| E3, Test lesion-positive | 221 studies. Verifiable fields: count 183, segments 208, attenuation 220, diameter 220 | source labels found in the text |
| E4, silver set Test half | 116 resolved studies (72 lesion-positive) | LLM annotators + adjudicator |
| Presence | Challenge-B 400, Test 1,390, silver Test half 116 | negative category / source `has_lesion` / silver |

## Extraction results

Cells give the accuracy. C1 and C2 have one run each, with Wilson 95% intervals. For C3 and C5, the three values are seeds 13 / 42 / 87.

### E1: Challenge-B targeted items (the primary metric)

| Field | C1 parser v1.1 | C2 parser v1.2 | C3 ClinicalBERT | C5 hybrid H |
|---|---|---|---|---|
| count | 0.971 [0.945, 0.985] | 0.971 [0.945, 0.985] | 0.907 / 0.843 / 0.846 | **1.000 / 1.000 / 1.000** |
| segments | 0.670 [0.573, 0.754] | 0.880 [0.802, 0.930] | 0.73 / 0.79 / 0.72 | 0.89 / 0.90 / 0.89 |
| attenuation | 0.808 [0.729, 0.869] | 0.900 [0.833, 0.942] | 0.783 / 0.800 / 0.742 | 0.908 / 0.917 / 0.900 |
| diameter_cm | 0.780 [0.689, 0.850] | 0.870 [0.790, 0.922] | 0.59 / 0.39 / 0.54 | 0.89 / 0.88 / 0.88 |

### E2: the control (each seed must reach ≥ 0.98)

| Field | n | C1 | C2 | C3 | C5 |
|---|---|---|---|---|---|
| count | 120 | 0.992 | 0.992 | 0.692 / 0.942 / 0.875 | 0.992 / 0.992 / 0.992 |
| segments | 60 | 0.833 | 0.850 | 0.833 / 0.833 / 0.800 | 0.850 / 0.850 / 0.850 |
| attenuation | 60 | 0.900 | 0.917 | 0.800 / 0.783 / 0.800 | 0.950 / 0.950 / 0.950 |
| diameter_cm | 60 | 0.833 | 0.850 | 0.717 / 0.600 / 0.717 | 0.850 / 0.850 / 0.850 |

### E3: Test, lesion-positive, verifiable fields (the clean-data guard: ≥ C1 − 0.01)

| Field | n (unverifiable) | C1 | C2 | C3 | C5 |
|---|---|---|---|---|---|
| count | 183 (38) | 0.995 | 0.995 | 0.984 / 0.984 / 0.984 | 1.000 / 1.000 / 1.000 |
| segments | 208 (13) | 0.976 | 0.976 | 0.976 / 0.976 / 0.981 | 0.990 / 0.990 / 0.990 |
| attenuation | 220 (1) | 0.982 | 0.982 | 1.000 / 1.000 / 1.000 | 1.000 / 1.000 / 1.000 |
| diameter_cm | 220 (1) | 0.991 | 0.991 | 1.000 / 1.000 / 1.000 | 0.995 / 0.995 / 0.995 |

Only C3's count fails this guard (0.984 < 0.985). Every other candidate passes it on every field.

### E4: silver set, Test half (descriptive)

| Field | C1 | C2 | C3 (mean) | C5 (mean) |
|---|---|---|---|---|
| count | 0.655 | 0.655 | 0.862 | 0.862 |
| segments | 0.966 | 0.966 | 0.940 | 0.991 |
| attenuation | 0.991 | 0.991 | 1.000 | 1.000 |
| diameter_cm | 0.974 | 0.974 | 0.983 | 0.983 |

The parsers' low count accuracy on E4 comes mostly from lesion-free reports that never mention a lesion. The parser abstains on those, while the silver label says 0. On E3 these reports are excluded (lesion-positive only). E4 decides nothing.

## Count: why H wins

C2 left the count empty on 8 of the 280 targeted items. On all 8, H took C3's count, and C3 was right. That gives H 280 of 280 and C2 272 of 280 in every seed: 8 discordant items, all in H's favour, McNemar p = 0.008. H also passes the control (0.992, the same as C2) and the clean-data guard (1.000 on Test).

C3 alone is not eligible: it fails both guards.

- **Control.** It counts lesions in lesion-free negative items: negative-item count accuracy is 0.38 / 0.88 / 0.75.
- **Test.** It scores 0.984 against C1's 0.995.
- **Count wording.** It reads count wording poorly: 0.32 on `count_in_words` and 0.42 on `count_in_digits`.

H avoids all of this because it asks C3 only when the parser gives no value.

The plan's recorded weakness of H on unquantified counts (§9) was not tested: Challenge-B has no subtype with an unquantified count.

## Segments, attenuation and diameter: why no candidate passes the control

Every candidate is below 0.98 on the 60 clean items for these three fields. C2 and H score 0.850 on segments and diameter. Counted without reading any item text:

- **Every C2 and H error on the control is on an item with more than one lesion.** 47 of the 60 clean items have more than one lesion (count labels: 1 → 13, 2 → 5, 3 → 12, 4 → 30).
- **Segments and diameter:** C2 and H give a wrong value, not an empty one, on 9 clean items, and they are the same 9 items for both fields. The subtypes are `clean_multiple` (0.80) and `clean_simple` (0.90).
- **This matches the weakness the plan recorded before Challenge-B existed** (§9, Amendment 4, from Challenge-A `order/ascending`):
  - When the largest lesion is not described first, the parser reports the first lesion's segments and size.
  - H keeps the parser's value whenever there is one, so it never asks C3.
  - C3 handles order better on Challenge-A, but it is not eligible here either: segments 0.80–0.83 and diameter 0.60–0.72 on the clean items.
- **Attenuation:** C2 leaves the field empty on 5 clean items. H fills 2 of them correctly and still misses 3 (0.950).

The rule is applied as registered: the control is a fixed 0.98 for every candidate, and no candidate meets it. The weakness was written down in advance. That it would also fail the clean control items was not.

## Challenge-B by subtype (selected; every subtype is in the results file)

E1 targeted subtypes on their named field, 20 items each:

| Subtype | Field | C1 | C2 | C3 (mean) | H (mean) |
|---|---|---|---|---|---|
| `segments_word_names` | segments | 0.00 | 0.85 | 0.67 | 0.92 |
| `segments_roman_numerals` | segments | 0.75 | 0.85 | 0.85 | 0.85 |
| `segments_mixed` | segments | 0.85 | 0.85 | 0.78 | 0.85 |
| `attenuation_hyper_phrases` | attenuation | 0.60 | 0.80 | 0.83 | 1.00 |
| `attenuation_hypo_phrases` | attenuation | 0.75 | 0.85 | 0.95 | 1.00 |
| `attenuation_iso_phrases` | attenuation | 0.85 | 0.90 | 0.42 | 0.48 |
| `diameter_cm_millimetres` | diameter_cm | 0.55 | 0.75 | 0.32 | 0.75 |
| `diameter_cm_range` | diameter_cm | 0.85 | 0.85 | 0.33 | 0.92 |
| `full_combo` | segments / diameter_cm | 0.85 / 0.80 | 0.85 / 0.80 | 0.58 / 0.48 | 0.85 / 0.80 |

- **Parser v1.2's rules show where they were aimed.** For example, segment names written as words: v1.1 scores 0.00 and v1.2 scores 0.85. C2 is never below C1 on any subtype.
- **`attenuation_iso_phrases` is a question about the reference.**
  - In 10 of its 20 items the attenuation label is "unstated", and the blind reader agreed. Only 4 items carry an "iso" label.
  - On those 10, C2 gives no value and is scored correct. C3 reads "isoattenuating", and H takes it, so H is scored wrong.
  - Nobody read the texts, so it is unknown whether the label or C3 is right.
  - This is the only subtype where H is below C2, and it pulls H's E1 attenuation down. It does not change the verdict: attenuation is decided by the control.
- **Millimetre sizes are still hard.** H and C2 score 0.75 on `diameter_cm_millimetres`, and C3 0.32.

## Presence

| Set | n | P1 TF-IDF + LR | P2 ClinicalBERT (seeds 13 / 42 / 87) |
|---|---|---|---|
| Challenge-B, all items | 400 | 0.830 [0.790, 0.864] | 0.870 / 0.870 / 0.903 |
| Challenge-B, negative | 60 | 0.833 | 0.983 / 0.250 / 0.983 |
| Challenge-B, targeted | 280 | 0.796 | 0.818 / 0.975 / 0.864 |
| Challenge-B, clean | 60 | 0.983 | 1.000 / 1.000 / 1.000 |
| Test (source label) | 1,390 | 0.999 [0.996, 1.000] | 1.000 / 1.000 / 1.000 |
| Silver set, Test half | 116 | 0.991 | 1.000 / 1.000 / 1.000 |

P2 is higher than P1 on Challenge-B in every seed, and within 0.01 of it on Test. The McNemar test, however, gives p = 0.005 / **0.105** / < 0.001. Seed 42 calls 45 of the 60 lesion-free items positive. It gains on the targeted items but loses on the negative ones, so its gain over P1 is not significant. **P1 stays**, as registered.

Both models are near perfect on real Test reports and much weaker on the LLM-written Challenge-B text. P1 scores 0.83 there.

Parser v1.1 presence (reference only):

- **Challenge-B:** it answered every item and was right on all 400.
- **Test:** it abstains on 771 of 1,390 reports, the ones that never mention a lesion, and is right on every report it answers.

## Coverage: `new` vs Train-aug family (descriptive, weak)

On E1, items marked `new` and items marked with a Train-aug family score within a few points of each other for every candidate (H on count: 1.000 vs 1.000; on segments: 0.900 vs 0.846). There are only 13 family items for segments, 18 for attenuation and 12 for diameter. Coverage mostly reflects the count wording (Amendment 9 result note), so no conclusion is drawn.

## Predictions written before Challenge-B, against the results

| Recorded in advance | Observed |
|---|---|
| H loses count accuracy on unquantified counts (§9) | Not tested: Challenge-B has no such subtype. H's count is 1.000. |
| H keeps the first lesion's segments and size when the largest is not listed first (§9, Amendment 4) | Consistent with the 9 shared segment/diameter errors on multi-lesion clean items, which fail the control for every candidate. Challenge-B has no dedicated `order` subtype. |
| H misses counts given one lesion per sentence (Amendment 4) | Not visible: no targeted count subtype of this form, and H's count is 1.000. |
| Challenge-B may be easier than a human-written set (Amendment 5, Amendment 8) | E1 is far below Test (C2 segments 0.88 vs 0.98; diameter 0.87 vs 0.99). On these constructions the set was not easy for the candidates. |

## Limits

- **No human reference.** No person read any report or item. A field's accuracy is agreement with LLM-built labels. Where the reference itself may be wrong (`attenuation_iso_phrases`), the scoring cannot tell.
- **One writing model.** One model family (Gemini 3.5 Flash-Lite) wrote all 400 Challenge-B items. Its style may not match radiology reports: both presence models lose 10–17 points on Challenge-B but not on Test.
- **Clean-item failure has a likely cause, not a confirmed one.** The control failure is attributed by counts (multi-lesion items, the same items for segments and diameter) and by the weakness recorded in advance. No text was read to confirm it.
- **Descriptive results decide nothing.** E4 and coverage are descriptive.
- **Challenge-B is now seen.** It must not be used to develop or select a later system.

## What this means for Phase 9

The verdicts above are the registered routing:

| Field | Routing |
|---|---|
| count | hybrid H |
| presence | TF-IDF + LR |
| segments, attenuation, diameter_cm | no system is ready |

Any new system for the three fields that are not ready would be a new candidate. It would need its own registered plan and a new held-out set, because Challenge-B has now been read by every candidate.
