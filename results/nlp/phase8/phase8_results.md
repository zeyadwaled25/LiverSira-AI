# Phase 8 results

The single final evaluation registered in `docs/nlp/phase8_analysis_plan.md` (Amendments 1–9). Every reference here is built by code or by LLMs (Amendment 5): accuracy against these references is not clinical accuracy. No person read any report or Challenge-B item.

- Run finished 2026-11-30T19:00:40+00:00, commit `274245f`, script sha256 `7217f011a84e…`. Candidate freeze amendment 9.
- Challenge-B: 400 items (negative 60, targeted 280, clean 60). The liver-only filter changed the text of 0 items and emptied 0.
- E3: 221 lesion-positive Test studies. Presence: 1390 Test studies. E4: 116 silver Test rows (72 lesion-positive).

Cells: accuracy [Wilson 95% interval] for single-run candidates (C1, C2, P1); mean ± SD over seeds 13 / 42 / 87 for model-based candidates (C3, C5, P2). Per-seed values and intervals are in the JSON.

## Verdicts (§6, §8)

| Field | Verdict | Reason |
|---|---|---|
| count | **C5** | C5 has the highest E1 accuracy and beats C2 in every seed with McNemar p < 0.05 |
| segments | **not ready** | no candidate is eligible |
| attenuation | **not ready** | no candidate is eligible |
| diameter_cm | **not ready** | no candidate is eligible |
| presence | **P1** | P2 does not meet every condition; P1 stays |

## E1: Challenge-B targeted items (primary)

| Field | n | C1 parser v1.1 | C2 parser v1.2 | C3 first model (ClinicalBERT) | C5 hybrid H |
|---|---|---|---|---|---|
| count | 280 | 0.971 [0.945, 0.985] | 0.971 [0.945, 0.985] | 0.865 ± 0.036 | 1.000 ± 0.000 |
| segments | 100 | 0.670 [0.573, 0.754] | 0.880 [0.802, 0.930] | 0.747 ± 0.038 | 0.893 ± 0.006 |
| attenuation | 120 | 0.808 [0.729, 0.869] | 0.900 [0.833, 0.942] | 0.775 ± 0.030 | 0.908 ± 0.008 |
| diameter_cm | 100 | 0.780 [0.689, 0.850] | 0.870 [0.790, 0.922] | 0.507 ± 0.104 | 0.883 ± 0.006 |

## E2: Challenge-B clean and negative items (control, ≥ 0.98)

| Field | n | C1 parser v1.1 | C2 parser v1.2 | C3 first model (ClinicalBERT) | C5 hybrid H |
|---|---|---|---|---|---|
| count | 120 | 0.992 [0.954, 0.999] | 0.992 [0.954, 0.999] | 0.836 ± 0.129 | 0.992 ± 0.000 |
| segments | 60 | 0.833 [0.720, 0.907] | 0.850 [0.739, 0.919] | 0.822 ± 0.019 | 0.850 ± 0.000 |
| attenuation | 60 | 0.900 [0.799, 0.953] | 0.917 [0.819, 0.964] | 0.794 ± 0.010 | 0.950 ± 0.000 |
| diameter_cm | 60 | 0.833 [0.720, 0.907] | 0.850 [0.739, 0.919] | 0.678 ± 0.067 | 0.850 ± 0.000 |

## E3: Test, lesion-positive, verifiable fields

| Field | n | C1 parser v1.1 | C2 parser v1.2 | C3 first model (ClinicalBERT) | C5 hybrid H |
|---|---|---|---|---|---|
| count | 183 (unverifiable 38) | 0.995 [0.970, 0.999] | 0.995 [0.970, 0.999] | 0.984 ± 0.000 | 1.000 ± 0.000 |
| segments | 208 (unverifiable 13) | 0.976 [0.945, 0.990] | 0.976 [0.945, 0.990] | 0.978 ± 0.003 | 0.990 ± 0.000 |
| attenuation | 220 (unverifiable 1) | 0.982 [0.954, 0.993] | 0.982 [0.954, 0.993] | 1.000 ± 0.000 | 1.000 ± 0.000 |
| diameter_cm | 220 (unverifiable 1) | 0.991 [0.967, 0.998] | 0.991 [0.967, 0.998] | 1.000 ± 0.000 | 0.995 ± 0.000 |

## E4: silver set, Test half (descriptive)

| Field | n | C1 parser v1.1 | C2 parser v1.2 | C3 first model (ClinicalBERT) | C5 hybrid H |
|---|---|---|---|---|---|
| count | 116 | 0.655 [0.565, 0.735] | 0.655 [0.565, 0.735] | 0.862 ± 0.000 | 0.862 ± 0.000 |
| segments | 116 | 0.966 [0.915, 0.987] | 0.966 [0.915, 0.987] | 0.940 ± 0.000 | 0.991 ± 0.000 |
| attenuation | 116 | 0.991 [0.953, 0.998] | 0.991 [0.953, 0.998] | 1.000 ± 0.000 | 1.000 ± 0.000 |
| diameter_cm | 116 | 0.974 [0.927, 0.991] | 0.974 [0.927, 0.991] | 0.983 ± 0.000 | 0.983 ± 0.000 |

## Eligibility and paired tests

Eligible = control (E2 ≥ 0.98, every seed), clean data (E3 ≥ C1's E3 − 0.01, every seed), deployable. McNemar: exact, on the E1 items of the field, candidate vs C2, one p per seed.

| Field | Candidate | Control | Clean data | Deployable | Eligible | E1 mean | McNemar p vs C2 |
|---|---|---|---|---|---|---|---|
| count | C1 | yes | yes | yes | **yes** | 0.971 | 1 |
| count | C2 | yes | yes | yes | **yes** | 0.971 | — |
| count | C3 | no | no | yes | no | 0.865 | 0.00294, 4.04e-07, 6.87e-07 |
| count | C5 | yes | yes | yes | **yes** | 1.000 | 0.00781, 0.00781, 0.00781 |
| segments | C1 | no | yes | yes | no | 0.670 | 9.54e-07 |
| segments | C2 | no | yes | yes | no | 0.880 | — |
| segments | C3 | no | yes | yes | no | 0.747 | 0.0107, 0.122, 0.007 |
| segments | C5 | no | yes | yes | no | 0.893 | 1, 0.5, 1 |
| attenuation | C1 | no | yes | yes | no | 0.808 | 0.000977 |
| attenuation | C2 | no | yes | yes | no | 0.900 | — |
| attenuation | C3 | no | yes | yes | no | 0.775 | 0.0288, 0.0501, 0.00338 |
| attenuation | C5 | no | yes | yes | no | 0.908 | 1, 0.815, 1 |
| diameter_cm | C1 | no | yes | yes | no | 0.780 | 0.00391 |
| diameter_cm | C2 | no | yes | yes | no | 0.870 | — |
| diameter_cm | C3 | no | yes | yes | no | 0.507 | 8.36e-06, 3.5e-11, 5.42e-07 |
| diameter_cm | C5 | no | yes | yes | no | 0.883 | 0.5, 1, 1 |

## Presence (§8)

| Set | n | P1 TF-IDF + LR | P2 ClinicalBERT |
|---|---|---|---|
| Challenge-B (all items) | 400 | 0.830 [0.790, 0.864] | 0.881 ± 0.019 |
| Test (source label) | 1390 | 0.999 [0.996, 1.000] | 1.000 ± 0.000 |
| Silver set, Test half (descriptive) | 116 | 0.991 [0.953, 0.998] | 1.000 ± 0.000 |
| Challenge-B clean | 60 | 0.983 [0.911, 0.997] | 1.000 ± 0.000 |
| Challenge-B negative | 60 | 0.833 [0.720, 0.907] | 0.739 ± 0.423 |
| Challenge-B targeted | 280 | 0.796 [0.745, 0.839] | 0.886 ± 0.081 |

McNemar P2 vs P1 on Challenge-B, per seed: p = 0.00522, 0.105, 1.31e-07. Conditions: challenge_b_higher_every_seed yes, mcnemar_p_below_0_05_every_seed no, test_within_0_01_every_seed yes, deployable yes.

Parser v1.1 presence, for reference (it abstains on reports that never mention a lesion):

| Set | n | Abstained | Accuracy (abstention wrong) | Accuracy on answered |
|---|---|---|---|---|
| challenge_b | 400 | 0 | 1.000 | 1.000 |
| test | 1390 | 771 | 0.445 | 1.000 |
| silver_test_half | 116 | 24 | 0.793 | 1.000 |

## Challenge-B by category × subtype

| Category | Subtype | Field | n | C1 | C2 | C3 | C5 |
|---|---|---|---|---|---|---|---|
| clean | clean_multiple | count | 30 | 0.97 [0.83, 0.99] | 0.97 [0.83, 0.99] | 1.00 ± 0.00 | 0.97 ± 0.00 |
| clean | clean_multiple | segments | 30 | 0.77 [0.59, 0.88] | 0.80 [0.63, 0.90] | 0.74 ± 0.04 | 0.80 ± 0.00 |
| clean | clean_multiple | attenuation | 30 | 0.83 [0.66, 0.93] | 0.87 [0.70, 0.95] | 0.74 ± 0.02 | 0.93 ± 0.00 |
| clean | clean_multiple | diameter_cm | 30 | 0.77 [0.59, 0.88] | 0.80 [0.63, 0.90] | 0.49 ± 0.13 | 0.80 ± 0.00 |
| clean | clean_simple | count | 30 | 1.00 [0.89, 1.00] | 1.00 [0.89, 1.00] | 1.00 ± 0.00 | 1.00 ± 0.00 |
| clean | clean_simple | segments | 30 | 0.90 [0.74, 0.97] | 0.90 [0.74, 0.97] | 0.90 ± 0.00 | 0.90 ± 0.00 |
| clean | clean_simple | attenuation | 30 | 0.97 [0.83, 0.99] | 0.97 [0.83, 0.99] | 0.84 ± 0.02 | 0.97 ± 0.00 |
| clean | clean_simple | diameter_cm | 30 | 0.90 [0.74, 0.97] | 0.90 [0.74, 0.97] | 0.87 ± 0.00 | 0.90 ± 0.00 |
| negative | negative_phrase | count | 30 | 1.00 [0.89, 1.00] | 1.00 [0.89, 1.00] | 0.54 ± 0.27 | 1.00 ± 0.00 |
| negative | negative_unremarkable | count | 30 | 1.00 [0.89, 1.00] | 1.00 [0.89, 1.00] | 0.80 ± 0.26 | 1.00 ± 0.00 |
| targeted | attenuation_hyper_phrases | count | 20 | 1.00 [0.84, 1.00] | 1.00 [0.84, 1.00] | 1.00 ± 0.00 | 1.00 ± 0.00 |
| targeted | attenuation_hyper_phrases | attenuation | 20 | 0.60 [0.39, 0.78] | 0.80 [0.58, 0.92] | 0.83 ± 0.03 | 1.00 ± 0.00 |
| targeted | attenuation_hypo_phrases | count | 20 | 1.00 [0.84, 1.00] | 1.00 [0.84, 1.00] | 1.00 ± 0.00 | 1.00 ± 0.00 |
| targeted | attenuation_hypo_phrases | attenuation | 20 | 0.75 [0.53, 0.89] | 0.85 [0.64, 0.95] | 0.95 ± 0.00 | 1.00 ± 0.00 |
| targeted | attenuation_iso_phrases | count | 20 | 0.90 [0.70, 0.97] | 0.90 [0.70, 0.97] | 0.93 ± 0.08 | 1.00 ± 0.00 |
| targeted | attenuation_iso_phrases | attenuation | 20 | 0.85 [0.64, 0.95] | 0.90 [0.70, 0.97] | 0.42 ± 0.08 | 0.48 ± 0.06 |
| targeted | attenuation_with_diameter | count | 20 | 1.00 [0.84, 1.00] | 1.00 [0.84, 1.00] | 0.98 ± 0.03 | 1.00 ± 0.00 |
| targeted | attenuation_with_diameter | attenuation | 20 | 0.90 [0.70, 0.97] | 1.00 [0.84, 1.00] | 0.87 ± 0.08 | 1.00 ± 0.00 |
| targeted | attenuation_with_diameter | diameter_cm | 20 | 0.85 [0.64, 0.95] | 0.95 [0.76, 0.99] | 0.70 ± 0.13 | 0.95 ± 0.00 |
| targeted | count_in_digits | count | 20 | 1.00 [0.84, 1.00] | 1.00 [0.84, 1.00] | 0.42 ± 0.06 | 1.00 ± 0.00 |
| targeted | count_in_words | count | 20 | 1.00 [0.84, 1.00] | 1.00 [0.84, 1.00] | 0.32 ± 0.08 | 1.00 ± 0.00 |
| targeted | diameter_cm_digits | count | 20 | 0.80 [0.58, 0.92] | 0.80 [0.58, 0.92] | 0.98 ± 0.03 | 1.00 ± 0.00 |
| targeted | diameter_cm_digits | diameter_cm | 20 | 0.85 [0.64, 0.95] | 1.00 [0.84, 1.00] | 0.70 ± 0.20 | 1.00 ± 0.00 |
| targeted | diameter_cm_millimetres | count | 20 | 0.95 [0.76, 0.99] | 0.95 [0.76, 0.99] | 1.00 ± 0.00 | 1.00 ± 0.00 |
| targeted | diameter_cm_millimetres | diameter_cm | 20 | 0.55 [0.34, 0.74] | 0.75 [0.53, 0.89] | 0.32 ± 0.08 | 0.75 ± 0.00 |
| targeted | diameter_cm_range | count | 20 | 0.95 [0.76, 0.99] | 0.95 [0.76, 0.99] | 1.00 ± 0.00 | 1.00 ± 0.00 |
| targeted | diameter_cm_range | diameter_cm | 20 | 0.85 [0.64, 0.95] | 0.85 [0.64, 0.95] | 0.33 ± 0.13 | 0.92 ± 0.03 |
| targeted | full_combo | count | 20 | 1.00 [0.84, 1.00] | 1.00 [0.84, 1.00] | 0.85 ± 0.13 | 1.00 ± 0.00 |
| targeted | full_combo | segments | 20 | 0.85 [0.64, 0.95] | 0.85 [0.64, 0.95] | 0.58 ± 0.06 | 0.85 ± 0.00 |
| targeted | full_combo | attenuation | 20 | 0.85 [0.64, 0.95] | 0.85 [0.64, 0.95] | 0.77 ± 0.08 | 0.97 ± 0.03 |
| targeted | full_combo | diameter_cm | 20 | 0.80 [0.58, 0.92] | 0.80 [0.58, 0.92] | 0.48 ± 0.03 | 0.80 ± 0.00 |
| targeted | segments_mixed | count | 20 | 1.00 [0.84, 1.00] | 1.00 [0.84, 1.00] | 0.90 ± 0.05 | 1.00 ± 0.00 |
| targeted | segments_mixed | segments | 20 | 0.85 [0.64, 0.95] | 0.85 [0.64, 0.95] | 0.78 ± 0.06 | 0.85 ± 0.00 |
| targeted | segments_roman_numerals | count | 20 | 1.00 [0.84, 1.00] | 1.00 [0.84, 1.00] | 0.87 ± 0.03 | 1.00 ± 0.00 |
| targeted | segments_roman_numerals | segments | 20 | 0.75 [0.53, 0.89] | 0.85 [0.64, 0.95] | 0.85 ± 0.05 | 0.85 ± 0.00 |
| targeted | segments_with_attenuation | count | 20 | 1.00 [0.84, 1.00] | 1.00 [0.84, 1.00] | 0.92 ± 0.08 | 1.00 ± 0.00 |
| targeted | segments_with_attenuation | segments | 20 | 0.90 [0.70, 0.97] | 1.00 [0.84, 1.00] | 0.85 ± 0.05 | 1.00 ± 0.00 |
| targeted | segments_with_attenuation | attenuation | 20 | 0.90 [0.70, 0.97] | 1.00 [0.84, 1.00] | 0.82 ± 0.03 | 1.00 ± 0.00 |
| targeted | segments_word_names | count | 20 | 1.00 [0.84, 1.00] | 1.00 [0.84, 1.00] | 0.95 ± 0.05 | 1.00 ± 0.00 |
| targeted | segments_word_names | segments | 20 | 0.00 [0.00, 0.16] | 0.85 [0.64, 0.95] | 0.67 ± 0.06 | 0.92 ± 0.03 |

## Coverage: `new` vs Train-aug family (E1, descriptive)

Coverage mostly reflects the wording of an item's count (Amendment 9, result note), so this comparison is weak and says nothing about the field a subtype is named after.

| Field | Group | n | C1 | C2 | C3 | C5 |
|---|---|---|---|---|---|---|
| count | new | 243 | 0.975 [0.947, 0.989] | 0.975 [0.947, 0.989] | 0.860 ± 0.036 | 1.000 ± 0.000 |
| count | family | 37 | 0.946 [0.823, 0.985] | 0.946 [0.823, 0.985] | 0.901 ± 0.041 | 1.000 ± 0.000 |
| segments | new | 87 | 0.690 [0.586, 0.777] | 0.885 [0.801, 0.936] | 0.759 ± 0.050 | 0.900 ± 0.007 |
| segments | family | 13 | 0.538 [0.291, 0.768] | 0.846 [0.578, 0.957] | 0.667 ± 0.044 | 0.846 ± 0.000 |
| attenuation | new | 102 | 0.824 [0.738, 0.885] | 0.902 [0.829, 0.946] | 0.794 ± 0.035 | 0.912 ± 0.010 |
| attenuation | family | 18 | 0.722 [0.491, 0.875] | 0.889 [0.672, 0.969] | 0.667 ± 0.000 | 0.889 ± 0.000 |
| diameter_cm | new | 88 | 0.773 [0.675, 0.848] | 0.852 [0.763, 0.912] | 0.511 ± 0.101 | 0.867 ± 0.007 |
| diameter_cm | family | 12 | 0.833 [0.552, 0.953] | 1.000 [0.758, 1.000] | 0.472 ± 0.127 | 1.000 ± 0.000 |

Per coverage value (every family id and `new`, all scored Challenge-B items) and abstention counts per run are in the JSON.

## Abstention (E1, items where a value is stated but the candidate gives none)

| Field | C1 | C2 | C3 | C5 |
|---|---|---|---|---|
| count | 8 of 280 | 8 of 280 | 0/0/0 of 280 | 0/0/0 of 280 |
| segments | 24 of 100 | 3 of 100 | 0/0/0 of 100 | 0/0/0 of 100 |
| attenuation | 21 of 120 | 12 of 120 | 0/0/0 of 120 | 0/0/0 of 120 |
| diameter_cm | 10 of 100 | 3 of 100 | 0/0/6 of 100 | 0/0/1 of 100 |

## Limits

- No person read any report or Challenge-B item. Challenge-B was written by one model family (Gemini Flash-Lite) and kept only where a blind reader from another family agreed on the tested fields; the silver set is LLM-annotated and LLM-adjudicated (Amendment 5).
- E4 and the coverage comparison are descriptive and decide nothing.
