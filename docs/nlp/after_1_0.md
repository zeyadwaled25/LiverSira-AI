# After release 1.0: what it does not include, and what each item needs

Release 1.0.0 closes the NLP roadmap (Phases 1–10) on CT development data. The items below are not in it. Each one says what it waits for.

## Can start now, on development data

### 1. The three fields that are not ready (segments, attenuation, diameter_cm)

- **In 1.0:** `not_ready`, no value. No Phase 8 candidate passed the control (≥ 0.98). Every C2 and H control error was on a report with more than one lesion, mostly where the largest lesion is not described first.
- **Already built:** parser v1.3. Rules M1–M8 are for reports with more than one lesion, M9 for OCR damage, M10–M13 for attenuation. It was frozen on 7 December 2026 (`results/nlp/parser_v1_3/freeze.json`), together with the H3+Z safe candidate (Amendment 10, step B). Its numbers so far are on development data only.
- **Next, in order:**
  1. The team and the physician take the five decisions of [Amendment 10, section 11](amendment_10_record_schema.md#11-not-decided-here): largest lesion by diameter or volume; attenuation, echogenicity or neither for ultrasound; the metric and coverage floor; the control size; and the source of the first real reports.
  2. A registered plan for the new candidate.
  3. A new held-out set. Test is closed and Challenge-B is seen, so it must come from new reports.
  4. One evaluation. Only if it passes does the field get routed, in a major release (`release_procedure.md`).
- **Data for development:** the CT data here (Train, Validation, Train-aug, Challenge-A). The plan relayed in chat also named "PARROT" and generated ultrasound reports. **Neither is in this repository.** Before using either, record its source, licence and how its labels were made. Generated reports can serve development, never the held-out evaluation.

### 2. The review interface

- **In 1.0:** flags with a severity, `needs_review`, and a review queue (`scripts/nlp/monitor.py --queue`): critical, then review, then unflagged C3 counts above 0.
- **Next:** a screen that shows a queued report with its record and evidence, and stores the reviewer's decision. That decision is human-reference data, so its form should follow the [gold-set guidelines](gold_set_annotation_guidelines.md).

## Waits for real reports

### 3. Real liver ultrasound reports

- Every number so far is on CT. When the first real reports arrive:
  1. Run the pipeline and `monitor.py` on them, and compare with the Validation baseline (expect more `presence_count_conflict`: see the [model card](model_card.md)).
  2. Check whether they are liver-only or full abdominal reports. A sentence such as "The liver and kidneys are unremarkable, except for three kidney lesions" breaks the liver-only assumption (Amendment 10, section 4.1).

### 4. The human gold set

- The workflow is ready: `scripts/nlp/gold_set.py`, the guidelines, and the 234-study sample. Two team annotators will do it on real reports. It replaces "no human reference", the first limit of every result here.

### 5. The final evaluation of the three fields

- This is item 1, step 4. It needs a held-out set of real reports kept apart from all development.

### 6. PDF ingestion, OCR and end-to-end evaluation

- Real reports may arrive as PDFs or scans. Every number starts from clean text. End-to-end evaluation needs its own plan and held-out PDFs.

## Outside the reports

The CV model (SMC-LUD, `docs/cv/model_card.md`) and the NLP pipeline do not share an interface yet. Joining them, or adding another system, is a new piece of work with its own plan.
