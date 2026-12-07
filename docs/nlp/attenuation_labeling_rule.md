# Attenuation labeling rule (proposal, needs team approval)

Status: proposed on 2026-12-07. Nothing is relabeled until the team approves this rule and two people have reviewed the items below.

## 1. What the field means

`attenuation` is the attenuation of the **largest liver lesion** relative to the surrounding liver, **as the report text states it**. It takes one of three values (`hypoattenuating`, `isoattenuating`, `hyperattenuating`) or is empty ("unstated").

The label is read from the text alone. HU numbers, the image and structured source data are not used to fill it.

## 2. Phrases and their labels

| Label | The text says (any of) |
|---|---|
| hypoattenuating | hypoattenuating, hypodense, hypo-attenuating; low attenuation / low density ("a low-attenuation lesion", "of low density"); of lower attenuation / density than the liver; less dense than, darker than the liver |
| hyperattenuating | hyperattenuating, hyperdense; high attenuation / density; of higher attenuation / density than the liver; denser / more dense / brighter than the liver |
| isoattenuating | isoattenuating, isodense; equal / similar / same attenuation or density as the liver; attenuation similar to the liver; as dense as the liver; indistinguishable in density; "its attenuation matches the liver" |

## 3. Left empty ("unstated")

- No attenuation word for the lesion at all, even if the report is otherwise complete.
- Enhancement words only ("arterially enhancing", "washout", "rim enhancement"). Enhancement is not attenuation.
- Texture or content words only: heterogeneous, mixed, cystic, solid, fat-containing, calcified.
- Inference words: subtle, inconspicuous, barely visible, ill-defined. "Hard to see" does not mean iso.
- Another modality: isoechoic, hypoechoic (ultrasound), T1/T2 signal (MRI).
- Attenuation of the organ, not of a lesion: "the liver shows normal attenuation", "diffusely low attenuation (steatosis)".
- Mixed descriptors that cannot be tied to the largest lesion ("lesions of varying attenuation", "some hypo-, some hyperattenuating").

## 4. Several lesions

1. If the largest lesion has its own attenuation word, use it.
2. If a group statement covers every lesion ("all are hypoattenuating"), use it.
3. "All but one are hypoattenuating; the one in segment 3 is hyperattenuating": the largest gets the group value unless it is the exception.
4. If the only attenuation word belongs to a smaller lesion, the field is empty. It is not borrowed. Parser v1.3 marks borrowed values in `borrowed_fields` (rule M4) so that scoring can count them as unanswered.

## 5. Text against source label

On real reports the label comes from the source's structured data. Where the text clearly states the largest lesion's attenuation and the label differs, the **text wins** for this NLP task. The item is listed for review, and the label is changed only after review.

Train-aug has 13 such real reports, plus 6 OCR copies of them. In 10 of the 13, the label is hyperattenuating while the text calls the largest lesion hypoattenuating, often in the IMPRESSION ("Multiple large hypoattenuating liver masses, the largest ..."). This pattern suggests the source field may describe something other than the largest lesion's attenuation as written. This should be checked with the dataset's documentation before any relabeling.

## 6. Review sheets

The sheets are written by `scripts/nlp/attenuation_review_sheets.py` to `data/processed/nlp/review/`. That folder is git-ignored, so report text stays local.

| Sheet | Rows | What it holds |
|---|---|---|
| `attenuation_iso_challenge_b.csv` | 10 | Challenge-B `attenuation_iso_phrases` items labeled "unstated" (Phase 8 report: C3 reads iso on them, and the scoring cannot tell which is right) |
| `attenuation_conflicts_train.csv` | 19 | Train-aug real reports, and OCR copies of them, where parser v1.3's reading differs from the label |

How to review:

1. Two people fill `phrase_in_text` and `label_by_rule` independently, using sections 2–4 only.
2. They compare their answers and resolve disagreements together. `decision` is one of: keep label / relabel / drop item (no clear reading).
3. Record agreement before resolution (count of rows where both gave the same label).

Challenge-B stays out of development. The script copies those 10 items for reading. It runs no parser or model on them, and no parser rule was written from them. A review decision can change the **reference label** of these items. It must not change the parser. Any relabeling is recorded as an amendment before the next registered evaluation.

## 7. What parser v1.3 reads (development data only)

Rule M10 adds "low-/high-attenuation", "of lower/higher attenuation than" and "attenuation similar to". Rule M11 covers a lesion that names a segment after an organ list. Rule M12 covers "the liver is unremarkable ... however, a lesion". The OCR repair (M9) now also fixes damaged "liver" and "density".

Attenuation accuracy, parser v1.2 → v1.3:

| Set | v1.2 | v1.3 | Broken by v1.3 |
|---|---|---|---|
| Train-aug | 0.958 | 0.995 | 1 (BDMAP_00002349 OCR copy: a section 5 conflict) |
| Challenge-A | 0.933 | 0.999 | 0 |

The rules were written while looking at Challenge-A, so these numbers are not independent evidence. A new held-out set is needed.
