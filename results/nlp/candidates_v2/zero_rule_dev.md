# Count zero rule: development check

Written by `scripts/nlp/transformers/extraction/zero_rule_dev.py`. Development data only; Challenge-B and Test not read. P1 was fit on Train + Validation, so every P1 number here is favoured.

Accuracy counts an empty count as not correct (Phase 8 rule). Zero rule: counts the rule set to 0.

## validation (1343 items)

| Candidate | accuracy | coverage | accuracy on answered | zero rule: right / wrong | empty (reason) |
|---|---|---|---|---|---|
| H3 | 1.000 | 1.000 | 1.000 | 0 / 0 | - |
| H3+Z+C3 | 1.000 | 1.000 | 1.000 | 737 / 0 | - |
| H3+Z | 1.000 | 1.000 | 1.000 | 737 / 0 | - |
| H3+Z safe | 1.000 | 1.000 | 1.000 | 737 / 0 | - |

## challenge_a_v1 (200 items)

| Candidate | accuracy | coverage | accuracy on answered | zero rule: right / wrong | empty (reason) |
|---|---|---|---|---|---|
| H3 | 1.000 | 1.000 | 1.000 | 0 / 0 | - |
| H3+Z+C3 | 1.000 | 1.000 | 1.000 | 0 / 0 | - |
| H3+Z | 1.000 | 1.000 | 1.000 | 0 / 0 | - |
| H3+Z safe | 1.000 | 1.000 | 1.000 | 0 / 0 | - |

## challenge_a_v2 (1600 items)

| Candidate | accuracy | coverage | accuracy on answered | zero rule: right / wrong | empty (reason) |
|---|---|---|---|---|---|
| H3 | 1.000 | 1.000 | 1.000 | 0 / 0 | unquantified 40 |
| H3+Z+C3 | 1.000 | 1.000 | 1.000 | 0 / 0 | unquantified 40 |
| H3+Z | 1.000 | 1.000 | 1.000 | 0 / 0 | unquantified 40 |
| H3+Z safe | 1.000 | 1.000 | 1.000 | 0 / 0 | unquantified 40 |

## challenge_a_v3 (900 items)

| Candidate | accuracy | coverage | accuracy on answered | zero rule: right / wrong | empty (reason) |
|---|---|---|---|---|---|
| H3 | 1.000 | 1.000 | 1.000 | 0 / 0 | unquantified 50 |
| H3+Z+C3 | 1.000 | 1.000 | 1.000 | 0 / 0 | unquantified 50 |
| H3+Z | 1.000 | 1.000 | 1.000 | 0 / 0 | unquantified 50 |
| H3+Z safe | 1.000 | 1.000 | 1.000 | 0 / 0 | unquantified 50 |

## train_aug (14976 items)

| Candidate | accuracy | coverage | accuracy on answered | zero rule: right / wrong | empty (reason) |
|---|---|---|---|---|---|
| H3+Z | 0.986 | 0.999 | 0.987 | 3465 / 186 | not_mentioned 2, unquantified 218 |
| H3+Z safe | 0.986 | 0.993 | 0.994 | 3465 / 91 | liver_not_described 95, not_mentioned 2, unquantified 218 |

## Challenge-A presence items read as not_mentioned

liver_removed: the base report had a liver lesion, so the right answer is unknown (empty).

| Candidate | Subtype | items | zero, right | zero, wrong | empty | empty, right (unknown) |
|---|---|---|---|---|---|---|
| H3+Z safe | liver_last | 54 | 54 | 0 | 0 | 0 |
| H3+Z safe | liver_removed | 150 | 0 | 0 | 0 | 150 |
| H3+Z safe | ocr_noise | 49 | 44 | 0 | 5 | 0 |
| H3+Z safe | other_organ_lesion | 137 | 137 | 0 | 0 | 0 |
| H3+Z safe | paraphrase | 14 | 14 | 0 | 0 | 0 |
| H3+Z | liver_last | 54 | 54 | 0 | 0 | 0 |
| H3+Z | liver_removed | 150 | 0 | 150 | 0 | 0 |
| H3+Z | ocr_noise | 49 | 49 | 0 | 0 | 0 |
| H3+Z | other_organ_lesion | 137 | 137 | 0 | 0 | 0 |
| H3+Z | paraphrase | 14 | 14 | 0 | 0 | 0 |
