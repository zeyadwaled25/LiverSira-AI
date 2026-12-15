# Data card: the NLP data (AbdomenAtlas 3.0 Mini reports)

> **Every report is a CT report.** The project will work on liver ultrasound reports, and none is available yet.

## Source

| | |
|---|---|
| Dataset | AbdomenAtlas 3.0 Mini (`AbdomenAtlas3.0MiniWithMeta.csv`), from Bassi et al., "RadGPT: Constructing 3D Image-Text Tumor Datasets", ICCV 2025 |
| Licence | CC BY-NC-SA 4.0: non-commercial use, with attribution and under the same licence |
| Studies | 9,262 CT studies, one report each (`data/processed/nlp/master_records.jsonl`) |
| Modality | CT. 7,743 reports use CT wording (HU, attenuation); none uses ultrasound wording (hypoechoic, hyperechoic, echogenic, ultrasound) |
| Where it is | Not in Git. `data/README.md` gives the layout and how each derived file is made |

## How the reports and labels were made

- **Reports.** The dataset paper describes reports built from segmentation-derived measurements, not dictated by radiologists. The `radiologist_note` column is filled in 117 studies. The team has not checked how each report was written.
- **Text used.** `narrative_clean`, the cleaned narrative report. The pipeline's input is its liver-only part. During development, the frozen liver-text filter (`liver_text` v1.0.1) produced that part.
- **Labels.** They come from the dataset's per-organ findings (`organ_findings.liver`: lesion count, largest lesion, volumes), which come from the segmentation, not from the text. A label can therefore state something the report does not. Since Amendment 3, a field is scored only where the text states it ("verifiable fields").
- **Lesion-positive.** 1,470 studies have a liver lesion count above 0, and 7,792 have none.

## Splits

Frozen once (`data/processed/nlp/split_metadata.json`): study-level, 70 / 15 / 15, stratified on presence, `random_state` 42. One study was excluded before the split (no narrative report).

| Split | Studies | Lesion-positive | Use |
|---|---|---|---|
| Train | 6,482 | 1,029 | development |
| Validation | 1,389 | 220 | development; P1's final model was also fit on it |
| Test | 1,390 | 221 | **closed**: used three times (frozen LR, parser v1.1, the Phase 8 run) |

## Derived sets

| Set | Size | Made by | Status |
|---|---|---|---|
| Train-aug | Train reports with generated variants | a generator separate from the evaluation sets; 4-gram overlap check found none | development only |
| Challenge-A (presence; extraction v1–v3) | targeted synthetic items | written during development | seen: diagnosis only |
| Challenge-B | 400 items (280 targeted, 60 clean, 60 negative) | written by an LLM from labels set first, checked by blind LLM readers of other families (Amendment 5) | **seen** in Phase 8: not for developing or selecting a later system |
| Silver set | 233 of 234 gold-set studies resolved | two LLM annotators and an LLM adjudicator | reference only, not a gold standard |
| Human gold set | 234-study sample | `scripts/nlp/gold_set.py`, [guidelines](gold_set_annotation_guidelines.md) | **not filled**: no annotator or clinician yet |

## Known problems

- **CT, not ultrasound.** P1, C3 and both parsers have never read an ultrasound report. The attenuation field has no direct ultrasound meaning (echogenicity is the nearest), which is a decision for the team.
- **Labels from segmentation.** See above; only verifiable fields are scored.
- **Generated reports.** The wording is more uniform than real reports. Both presence models lose 10–17 points on the LLM-written Challenge-B compared with Test.
- **No patient identifier.** Only study ids, age and sex exist, so patient-level leakage between splits cannot be checked.
- **No human reference.** Every reference is a source label or an LLM-built set.
- **No held-out set is left.** Test is closed, and Challenge-B has been read by every candidate. Any new system needs a new held-out set.

## Privacy and licence in this repository

- The dataset is not in Git.
- Result files under `results/nlp/`, `tests/fixtures/` and notebook outputs contain short verbatim excerpts and study ids (`BDMAP_…`). These stay under CC BY-NC-SA 4.0 (README, "Licence and data notice").
- The 20 Phase 10 test reports (`tests/fixtures/pipeline_reports.jsonl`) are synthetic, written for the test.
- Monitoring outputs hold aggregates only. The review queue holds ids and values, not text.
- The API keeps no report text.
