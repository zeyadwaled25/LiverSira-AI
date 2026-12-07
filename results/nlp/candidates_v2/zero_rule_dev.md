# Count zero rule: development check

Written by `scripts/nlp/transformers/extraction/zero_rule_dev.py`. Development data only; Challenge-B and Test not read. P1 was fit on Train + Validation, so every P1 number here is favoured.

Accuracy counts an empty count as not correct (Phase 8 rule). Zero rule: counts the rule set to 0.

## validation (1343 items)

| Candidate | accuracy | coverage | accuracy on answered | zero rule: right / wrong | empty (reason) |
|---|---|---|---|---|---|
| H3 | 1.000 | 1.000 | 1.000 | 0 / 0 | - |
| H3+Z+C3 | 1.000 | 1.000 | 1.000 | 740 / 0 | - |
| H3+Z | 1.000 | 1.000 | 1.000 | 740 / 0 | - |
| H3+Z safe | 1.000 | 1.000 | 1.000 | 740 / 0 | - |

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
| H3+Z | 0.999 | 0.999 | 1.000 | 3486 / 0 | not_mentioned 3, unquantified 216 |
| H3+Z safe | 0.999 | 0.999 | 1.000 | 3486 / 0 | not_mentioned 3, unquantified 216 |

## Challenge-A presence items read as not_mentioned

liver_removed: the base report had a liver lesion, so the right answer is unknown (empty).

| Candidate | Subtype | items | zero, right | zero, wrong | empty | empty, right (unknown) |
|---|---|---|---|---|---|---|
| H3+Z safe | liver_last | 53 | 53 | 0 | 0 | 0 |
| H3+Z safe | liver_removed | 150 | 0 | 0 | 0 | 150 |
| H3+Z safe | ocr_noise | 48 | 48 | 0 | 0 | 0 |
| H3+Z safe | other_organ_lesion | 139 | 139 | 0 | 0 | 0 |
| H3+Z safe | paraphrase | 14 | 14 | 0 | 0 | 0 |
| H3+Z | liver_last | 53 | 53 | 0 | 0 | 0 |
| H3+Z | liver_removed | 150 | 0 | 146 | 0 | 4 |
| H3+Z | ocr_noise | 48 | 48 | 0 | 0 | 0 |
| H3+Z | other_organ_lesion | 139 | 139 | 0 | 0 | 0 |
| H3+Z | paraphrase | 14 | 14 | 0 | 0 | 0 |
