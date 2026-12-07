# Post-Phase-8 candidates: development check

Written by `scripts/nlp/transformers/extraction/candidates_v2_dev.py`. Development data only; Challenge-B and Test not read. Not a registered evaluation.

Each cell: accuracy (Phase 8 rule) · accuracy on answered / coverage (a borrowed value is unanswered).

## Extraction, validation (1389 items)

| System | lesion_count | location_segments | derived_max_diameter_cm | attenuation |
|---|---|---|---|---|
| H v1.2 | 1.000 · 1.000 / 1.000 | 0.999 · 0.999 / 1.000 | 1.000 · 1.000 / 1.000 | 0.998 · 0.998 / 1.000 |
| H v1.3 | 1.000 · 1.000 / 1.000 | 0.999 · 0.999 / 1.000 | 1.000 · 1.000 / 1.000 | 0.998 · 0.998 / 1.000 |
| H3 v1.3 | 1.000 · 1.000 / 1.000 | 0.999 · 0.999 / 1.000 | 1.000 · 1.000 / 1.000 | 0.998 · 0.998 / 1.000 |

## Extraction, challenge_a_v1 (200 items)

| System | lesion_count | location_segments | derived_max_diameter_cm | attenuation |
|---|---|---|---|---|
| H v1.2 | 1.000 · 1.000 / 1.000 | 1.000 · 1.000 / 1.000 | 1.000 · 1.000 / 1.000 | 1.000 · 1.000 / 1.000 |
| H v1.3 | 1.000 · 1.000 / 1.000 | 1.000 · 1.000 / 1.000 | 1.000 · 1.000 / 1.000 | 1.000 · 1.000 / 1.000 |
| H3 v1.3 | 1.000 · 1.000 / 1.000 | 1.000 · 1.000 / 1.000 | 1.000 · 1.000 / 1.000 | 1.000 · 1.000 / 1.000 |

## Extraction, challenge_a_v2 (1600 items)

| System | lesion_count | location_segments | derived_max_diameter_cm | attenuation |
|---|---|---|---|---|
| H v1.2 | 0.982 · 0.982 / 1.000 | 0.973 · 0.973 / 1.000 | 0.969 · 0.969 / 1.000 | 0.988 · 0.988 / 1.000 |
| H v1.3 | 1.000 · 1.000 / 1.000 | 0.993 · 0.993 / 1.000 | 0.993 · 0.993 / 1.000 | 1.000 · 1.000 / 1.000 |
| H3 v1.3 | 1.000 · 1.000 / 1.000 | 0.993 · 0.993 / 1.000 | 0.993 · 0.993 / 1.000 | 1.000 · 1.000 / 1.000 |

## Extraction, challenge_a_v3 (900 items)

| System | lesion_count | location_segments | derived_max_diameter_cm | attenuation |
|---|---|---|---|---|
| H v1.2 | 0.762 · 0.766 / 0.994 | 0.932 · 0.932 / 1.000 | 0.923 · 0.923 / 1.000 | 1.000 · 1.000 / 1.000 |
| H v1.3 | 0.967 · 0.967 / 1.000 | 1.000 · 1.000 / 1.000 | 1.000 · 1.000 / 1.000 | 1.000 · 1.000 / 1.000 |
| H3 v1.3 | 1.000 · 1.000 / 1.000 | 1.000 · 1.000 / 1.000 | 1.000 · 1.000 / 1.000 | 1.000 · 1.000 / 1.000 |

`count/unquantified`:

- H v1.2: lesion_count 20/50 (wrong 30), location_segments 50/50 (wrong 0), derived_max_diameter_cm 50/50 (wrong 0), attenuation 50/50 (wrong 0)
- H v1.3: lesion_count 20/50 (wrong 30), location_segments 50/50 (wrong 0), derived_max_diameter_cm 50/50 (wrong 0), attenuation 50/50 (wrong 0)
- H3 v1.3: lesion_count 50/50 (wrong 0), location_segments 50/50 (wrong 0), derived_max_diameter_cm 50/50 (wrong 0), attenuation 50/50 (wrong 0)

`order/ascending`:

- H v1.2: lesion_count 67/67 (wrong 0), location_segments 6/67 (wrong 61), derived_max_diameter_cm 0/67 (wrong 67), attenuation 67/67 (wrong 0)
- H v1.3: lesion_count 67/67 (wrong 0), location_segments 67/67 (wrong 0), derived_max_diameter_cm 67/67 (wrong 0), attenuation 67/67 (wrong 0)
- H3 v1.3: lesion_count 67/67 (wrong 0), location_segments 67/67 (wrong 0), derived_max_diameter_cm 67/67 (wrong 0), attenuation 67/67 (wrong 0)

## Presence, Challenge-A (900 scored items)

| System | Group | correct | wrong | unanswered |
|---|---|---|---|---|
| P1 | all | 851 | 49 | 0 |
| P1 | liver_last | 150 | 0 | 0 |
| P1 | liver_removed | 150 | 0 | 0 |
| P1 | negation | 101 | 49 | 0 |
| P1 | ocr_noise | 150 | 0 | 0 |
| P1 | other_organ_lesion | 150 | 0 | 0 |
| P1 | paraphrase | 150 | 0 | 0 |
| parser v1.3 (answered only) | all | 496 | 0 | 404 |
| parser v1.3 (answered only) | liver_last | 96 | 0 | 54 |
| parser v1.3 (answered only) | liver_removed | 0 | 0 | 150 |
| parser v1.3 (answered only) | negation | 150 | 0 | 0 |
| parser v1.3 (answered only) | ocr_noise | 101 | 0 | 49 |
| parser v1.3 (answered only) | other_organ_lesion | 13 | 0 | 137 |
| parser v1.3 (answered only) | paraphrase | 136 | 0 | 14 |
| parser-first | all | 900 | 0 | 0 |
| parser-first | liver_last | 150 | 0 | 0 |
| parser-first | liver_removed | 150 | 0 | 0 |
| parser-first | negation | 150 | 0 | 0 |
| parser-first | ocr_noise | 150 | 0 | 0 |
| parser-first | other_organ_lesion | 150 | 0 | 0 |
| parser-first | paraphrase | 150 | 0 | 0 |

## Descriptive (Train and Validation reports)

- train_over_512_tokens: 2
- train_reports: 6482
- val_over_512_tokens: 2
- val_reports: 1389

Filter drops that name a segment and a lesion (first 5):

