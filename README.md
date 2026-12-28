<div align="center">

<img src="docs/media/hero.svg" alt="LiverSira AI: radiology reports to structured liver-lesion features, and liver ultrasound HCC vs Hemangioma" width="100%">

<br>

![Python](https://img.shields.io/badge/python-3.12%2B-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.15-EE4C2C?logo=pytorch&logoColor=white)
![Transformers](https://img.shields.io/badge/%F0%9F%A4%97%20Transformers-5.22-FFD21E)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.9-F7931E?logo=scikitlearn&logoColor=white)
![Pydantic](https://img.shields.io/badge/pydantic-2.14-E92063?logo=pydantic&logoColor=white)
![Tests](https://img.shields.io/badge/tests-pytest-0A9EDC?logo=pytest&logoColor=white)
[![Code licence: MIT](https://img.shields.io/badge/code-MIT-2ea44f)](LICENSE)
[![Data: CC BY-NC-SA 4.0](https://img.shields.io/badge/data%20excerpts-CC%20BY--NC--SA%204.0-lightgrey)](#licence-and-data-notice)

**[Overview](#overview)** ·
**[How it works](#how-it-works)** ·
**[Status](#status)** ·
**[Key results](#key-results)** ·
**[Setup](#setup)** ·
**[NLP](#nlp-workflow)** ·
**[CV](#cv-workflow)** ·
**[Results](#results)** ·
**[Licence](#licence-and-data-notice)**

</div>

---

## Overview

LiverSira AI is a graduation project with two separate pipelines:

| | Pipeline | Input | Output |
|---|---|---|---|
| 🧾 | **NLP** | Liver-only radiology report text (AbdomenAtlas 3.0 Mini, CT) | One validated `PipelineRecord` per report: lesion presence and count, why the count is what it is, evidence spans, review flags, and the version of every component that ran |
| 🩻 | **CV** | One liver ultrasound B-mode image (SMC-LUD) | P(HCC) vs Hemangioma from a frozen, calibrated 3-seed ResNet-18 ensemble, tested once, plus an audit of the shortcuts it can use |

The NLP side compares a rule-based parser (v1.0 → v1.1 → v1.2), a classical
learned presence model (TF-IDF + logistic regression), transformer models
(BERT, BioBERT, ClinicalBERT) for presence and for field extraction, a hybrid
of parser and model, and API LLMs as references. Every candidate was frozen
and hashed, then evaluated once in **Phase 8**, which routed each field to one
system. The **Phase 9 pipeline** runs that routing on report text.

The CV side trains on SMC-LUD with a patient-level split, audits what the
model can see besides the lesion, then freezes a calibrated ensemble and
evaluates it once on Test.

> [!IMPORTANT]
> Every score in this repository is measured against **source-derived
> labels**, **LLM-built references** or labels set by construction, not a
> clinical gold standard.
> Nothing here is clinical validation, and nothing here justifies autonomous
> clinical use.
>
> **Every NLP number is on CT reports**, while the project will work on liver
> ultrasound reports; no ultrasound report has been tested yet. **The CV model
> relies partly on the image frame**, not only the lesion, and has not been
> tested on external data ([model card](docs/cv/model_card.md)).

## How it works

### NLP: one report in, one record out

<p align="center">
  <img src="docs/media/report_to_json.svg" alt="Animation on a synthetic report: other organs are removed upstream, P1 sets presence, parser v1.2 finds the count with its reason and evidence span, and the three fields that are not ready get no value" width="100%">
</p>

The Phase 9 pipeline (`liversira_ai.nlp.pipeline`, version 1.2) runs, for each
field, the frozen system that Phase 8 chose for it, and passes its values
through unchanged:

<p align="center">
  <img src="docs/media/phase9_routing.svg" alt="Animated diagram of the Phase 9 routing: liver-only text to P1 for presence and to parser v1.2 for the count, with C3 as fallback; segments, attenuation and diameter not ready; all into one PipelineRecord with schema 1.1" width="100%">
</p>

| Field | System | What runs |
|---|---|---|
| presence | **P1** | the frozen TF-IDF + LR model on the input text |
| count | **C5, hybrid H** | parser v1.2; where it finds no count, C3 (ClinicalBERT, seed 42) |
| segments, attenuation, diameter | **not ready** | nothing: no candidate passed the Phase 8 control, so the record gives no value |

- **Liver-only input.** The text arrives with the other organs already removed
  (upstream, by the frozen `liver_text` filter), so a lesion in another organ
  is never counted as a liver lesion.
- **The record says why** (schema 1.1, [Amendment 10](docs/nlp/amendment_10_record_schema.md)):
  the count has a `reason` (`explicit`, `c3_fallback`, `unresolved`, ...),
  and `liver_described` says whether any liver text was given.
- **Evidence:** when the parser supplies the count, its verbatim spans are
  returned with offsets into the input text.
- **Review flags** carry a severity (`critical` or `review`) and set
  `needs_review`, for example when P1 and the count disagree. The two are never
  reconciled by a new rule.
- **Frozen at load:** the pipeline refuses to run if any routed file differs
  from its hash in the Phase 8 freeze.
- **Next candidate:** parser v1.3 with H3 and a zero rule is frozen
  (`results/nlp/parser_v1_3/freeze.json`). It replaces H only after it passes
  its own registered held-out evaluation.

```powershell
python -m scripts.nlp.run_pipeline --text "The liver shows two hypoattenuating lesions ..."
python -m scripts.nlp.run_pipeline --input reports.jsonl --output records.jsonl
```

```python
from liversira_ai.nlp.pipeline import Pipeline

record = Pipeline.load().run_one(text, report_id="study-1")
```

Or over HTTP, on this machine only (install with `.[api]`; docs at `/docs`):

```powershell
python -m scripts.nlp.serve        # POST /records {"id", "text"} -> record; GET /versions
```

The API calls no LLM or outside service and keeps no report text. It will not
start if any frozen file differs from the Phase 8 freeze or the release 1.0.0
freeze ([model card](docs/nlp/model_card.md), [data card](docs/nlp/data_card.md),
[release procedure](docs/nlp/release_procedure.md)).

The NLP model files are gitignored, so the pipeline needs a local copy of
them, and the base ClinicalBERT checkpoint in the local Hugging Face cache
(or `--allow-download`). The report in the animation is synthetic. Design,
decisions and limits: [`docs/nlp/phase9_pipeline.md`](docs/nlp/phase9_pipeline.md).

### CV: one image in, one decision out

<p align="center">
  <img src="docs/media/cv_inference.svg" alt="Animated diagram of CV inference: trim black borders, reject colored frames, resize to 224 by 224, three ResNet-18 seeds, temperature-scaled mean P(HCC) against the 0.362 threshold, with the model card's limits below" width="100%">
</p>

`liversira_ai.cv.inference` runs the frozen model (`models/cv/square_layer4_rrc`,
called C2 in the CV notebooks), following the
[model card](docs/cv/model_card.md):

1. Load the image (EXIF orientation, RGB) and trim the near-black borders
   (preprocessing v1).
2. **Reject** frames with more than 0.5% strongly colored pixels (Doppler,
   CEUS): no class is given.
3. Resize to 224 × 224 (stretched, no crop or padding).
4. Each of the 3 ResNet-18 seeds gives a margin, logit(HCC) − logit(Hemangioma).
   P(HCC) is the mean of `sigmoid(margin / T)` with T = 0.901.
5. **HCC when P(HCC) ≥ 0.362**, the image threshold set on Validation for
   HCC sensitivity ≥ 95%.

```powershell
git lfs pull                                    # the three checkpoints are stored with Git LFS
python scripts/cv/predict.py image.png          # JSON: status, p_hcc, decision, notes
python scripts/cv/export_torchscript.py         # N x 3 x 224 x 224 -> calibrated P(HCC)
```

```python
from liversira_ai.cv.inference import predict

result = predict("image.png")   # {"status": "ok", "decision": "HCC", "p_hcc": ..., ...}
```

The loader checks every checkpoint against its hash in `calibration.json`.
Grad-CAM exists for auditing only and is not shown to users: its mass is not
on the lesion. The value in the animation is illustrative.

**Where is the lesion?** The user does not have to know. `liversira_ai.cv.lesion_location`
answers in this order: the box a doctor drew, the measuring marks on the image,
or three detector runs that agree; otherwise it says "not sure". The detector's
box stays hidden from users until it passes one check on images that were never
used ([details](docs/cv/lesion_location.md)).

```powershell
python scripts/cv/locate_lesion.py image.png --save boxed.png    # needs the cv extra
```

### The whole project

<p align="center">
  <img src="docs/media/pipeline_flow.svg" alt="Animated diagram of the NLP and CV pipelines: NLP from raw reports to frozen candidates, Phase 8 and Phase 9; CV from SMC-LUD to the shortcut audit, the 3-seed model and its single Test run" width="100%">
</p>

NLP candidates and their Phase 8 verdicts:

| Id | Frozen candidate | Phase 8 verdict |
|---|---|---|
| C1 | Parser v1.1 (`parser_v1_1`) | not routed |
| C2 | Parser v1.2, 14 rules each justified by a Train-aug item (`parser_v1_2`) | not routed; runs inside C5 |
| C3 | ClinicalBERT extraction model, seeds 13 / 42 / 87 (`extraction_model`) | not eligible alone; count fallback inside C5 |
| C5 | Hybrid H = C2, with C3 filling empty fields (`hybrid`) | **count** |
| P1 | Presence: frozen TF-IDF + LR (`learned_presence`) | **presence** |
| P2 | Presence: ClinicalBERT, seeds 13 / 42 / 87 | did not beat P1 in every seed |
| R1, R2 | Phase 7 API LLMs (Nemotron 3.5 Lightning, Gemini 3.5 Flash-Lite) | references only, not deployable |

C4 (per-lesion model) and C6 (hybrid H2) were retired by Amendment 3 of the
[Phase 8 analysis plan](docs/nlp/phase8_analysis_plan.md); their results stay
in the repository.

## Status

```mermaid
flowchart LR
    subgraph NLP
        A[Data prep<br/>and audit] --> B[Parsers<br/>v1.0–v1.2]
        B --> C[LR and<br/>transformers]
        C --> D[Phase 7<br/>API LLMs]
        D --> E{{Phase 8<br/>single run}}
        E --> F[Phase 9<br/>pipeline 1.2]
        F --> R[Phase 10<br/>release 1.0]
        R --> G[Parser v1.3<br/>held-out test]
        R --> H[PDF, OCR,<br/>review UI]
    end
    subgraph CV
        J[Patient split,<br/>preprocessing v1] --> K[Shortcut<br/>audit]
        K --> L[3-seed model,<br/>calibrated]
        L --> M{{Test<br/>once}}
        M --> P[Lesion boxes<br/>and detector]
        P --> Q[Lesion box<br/>on new images]
        P --> S[Lesion signal,<br/>same scanner]
        M --> N[External<br/>data]
    end
    classDef done fill:#0f766e,stroke:#5eead4,color:#fff
    classDef wait fill:#78350f,stroke:#fbbf24,color:#fff
    class A,B,C,D,E,F,R,J,K,L,M,P done
    class G,H,N,Q,S wait
```

Done, with committed results:

- ✅ **NLP data and candidates:** cleaned and audited reports, frozen
  study-level splits, parsers v1.0–v1.2, the TF-IDF + LR presence model,
  BERT / BioBERT / ClinicalBERT models, the liver-only text filter, hybrid H,
  and Phase 7 API LLMs as references
  ([6.2 status](docs/nlp/phase6_2_status.md), [Phase 7](docs/nlp/phase7_report.md)).
- ✅ **Held-out references built by LLMs, without people:** Challenge-B
  (400 items) and the silver set (233 of 234 gold-set studies), both frozen
  (Phase 8 Amendments 5–9).
- ✅ **Phase 8** ran once on 30 November 2026
  ([report](docs/nlp/phase8_report.md)): presence stays P1, count goes to
  hybrid H, and segments, attenuation and diameter are **not ready**.
- ✅ **Phase 9 pipeline 1.2**: liver-only text in, one record (schema 1.1) out,
  running the Phase 8 routing on the frozen files. It reproduces the stored
  predictions on all 1,389 Validation studies, on GPU and CPU
  ([design](docs/nlp/phase9_pipeline.md)).
- ✅ **Phase 10, NLP release 1.0.0:** a real-model test on 20 fixed reports,
  a local API, a monitoring script with a review queue and a Validation
  baseline, a release freeze (`results/nlp/release/nlp_1.0.0.json`), and the
  [model card](docs/nlp/model_card.md), [data card](docs/nlp/data_card.md) and
  [release procedure](docs/nlp/release_procedure.md).
- ✅ **Parser v1.3 and its candidates frozen** for a future held-out test
  (Amendment 10, step B).
- ✅ **CV classifier:** patient-level split, preprocessing v1, baseline, shortcut
  audit, then a frozen, calibrated 3-seed model with **one Test run**
  (1 December 2026), single-image inference, TorchScript export and a
  [model card](docs/cv/model_card.md).
- ✅ **CV lesion location:** 2,344 lesion boxes read from the radiologists'
  marks, a detector trained in four versions, and one function that gives the
  app a box or says "not sure" ([details](docs/cv/lesion_location.md)).
- ✅ **CI:** `pytest` runs on every push and pull request
  (`.github/workflows/tests.yml`).

Waiting or not built:

- ⏳ No human or clinical reference: the human gold-set scripts are ready, but
  no annotator or clinician has filled them.
- ⏳ No ultrasound report has been tested: every NLP number is on CT reports.
- ⏳ Parser v1.3 (H3 + zero rule) waits for its registered held-out
  evaluation. Segments, attenuation and diameter stay without a value until a
  new candidate passes one.
- ⏳ After release 1.0 ([list](docs/nlp/after_1_0.md)): PDF ingestion, OCR,
  end-to-end PDF evaluation and a review interface on top of the review queue.
- ⏳ The CV model has not been tested on external data, and it failed the
  aspect-swap gate on Test (see [Key results](#key-results)).
- ⏳ Two CV checks are written, with their rules fixed, and wait to be run:
  whether the lesion has its own signal between patients of the same kind of
  scanner (`scripts/cv/same_scanner_test.py`), and whether the detector's box
  may be shown (`scripts/cv/evaluate_lesion_location.py`).
- ❌ There is no user interface in this repository, and the CV model and the
  NLP API do not share an interface.

## Key results

None of these numbers is clinical accuracy. For the NLP numbers, no person
read any report or item: the references are source labels or LLM-built sets.
The CV numbers use the SMC-LUD dataset labels.

**NLP, Phase 8, the single final run** ([report](docs/nlp/phase8_report.md)):

| Field → system | Challenge-B targeted (E1) | Challenge-B control (E2, needs ≥ 0.98) | Test (E3) | Verdict |
|---|---|---|---|---|
| count → hybrid H | **1.000** (280 items) | 0.992 | 1.000 | routed to H |
| segments, best (H) | 0.89–0.90 | 0.850 | 0.990 | not ready |
| attenuation, best (H) | 0.900–0.917 | 0.950 | 1.000 | not ready |
| diameter, best (H) | 0.88–0.89 | 0.850 | 0.995 | not ready |

| Presence | Test (1,390) | Challenge-B (400) | Verdict |
|---|---|---|---|
| P1 TF-IDF + LR | 0.999 [0.996, 1.000] | 0.830 [0.790, 0.864] | stays |
| P2 ClinicalBERT (seeds) | 1.000 | 0.870 / 0.870 / 0.903 | not significant in every seed |

Ranges are over the three C3 seeds. Both presence models are near perfect on
real reports and weaker on the LLM-written Challenge-B text.

**Earlier single-use Test runs** (parser v1.1 and the frozen LR, run once and
never re-run): parser v1.1 presence selective F1 1.000 at 0.445 coverage;
frozen LR presence F1 0.998 at full coverage
([`parser_v1_1/test_evaluation.md`](results/nlp/parser_v1_1/test_evaluation.md),
[`final_test/learned_presence_test_report.md`](results/nlp/final_test/learned_presence_test_report.md)).

**CV, the frozen model's single Test run** (257 images, 74 patients;
[model card](docs/cv/model_card.md), [`test_results.json`](results/cv/test_results.json)):

| Metric | Test | Validation |
|---|---|---|
| HCC sensitivity, image level at 0.362 (primary) | **96.1%** (122/127) [90.8%, 100%] | 96.7% |
| Specificity, image level | **98.5%** (128/130) [96.9%, 100%] | 99.3% |
| Image AUC | 0.998 [0.995, 1.000] | — |
| Patient level, threshold 0.243 | 42/42 HCC, 32/32 Hemangioma | 83/84, 65/65 |
| Aspect swap: images whose class flips (gate < 10%) | **11.3%: fails** | 8.3% |
| Four 32 × 32 corners alone, patient AUC | **0.972** [0.938, 0.995] | 0.989 |

The scores are high, but the corners (no lesion in them) still carry the
class, and changing only the frame's shape flips 11.3% of Test images. Test
comes from the same source as Train, so these numbers do not show that the
model recognizes the lesion.

### CV conclusion

What each input reaches (patient-level AUC, development data only):

| Input | AUC | What it shows |
|---|---|---|
| Whole frame | 0.996 | Mostly a source fingerprint: a blank image of the same size reaches 1.000, the frame's corners alone 0.9996 |
| Lesion, images without marks | 0.842 | Ahead of ordinary tissue by 0.053 [0.015, 0.093]; the rule was fixed before the run |
| Ordinary tissue from the same images | 0.789 | High for a crop without a lesion: part of it is the scanner |
| The same two, patients of one kind of scanner | 0.814 and 0.722 | The lesion's lead grows to 0.092 [0.040, 0.147]; a second look, made after the results |

The mix of scanners differs between the classes: 47% of the measured HCC
patients and 89% of the measured Hemangioma patients were scanned on machines
with Philips- or Samsung-style marks. A model can learn the scanner instead of
the disease, and the frozen model leans on the frame (its corners alone reach
AUC 0.972 on Test). The lesion does seem to carry its own signal, but that has
to be confirmed on other patients before a new model is built on it
([notebook 4](notebooks/cv/04_lesion_signal.ipynb)). Showing how any model does
outside SMC-LUD needs other data, ideally both classes from the same devices.

**Finding the lesion** (151 Validation images without marks): one detector run
is right in 81% of the HCC and 68% of the Hemangioma images, below its limit of
70%, so its box is hidden. When a box is shown only if all three runs agree, it
is right in 89% and 82% of the cases, and 81% and 74% of the images get one.
That still needs one check on new images
([notebook 5](notebooks/cv/05_lesion_detector.ipynb)).

## Structure

```text
LiverSira AI/
├── src/liversira_ai/          # reusable package (installed in editable mode)
│   ├── common/                # paths, hashing and Git provenance helpers
│   ├── cv/                    # classifier, inference, shortcut probes, lesion boxes, detector, lesion location
│   │   └── data/              # split materialization, preprocessing v1, letterbox
│   └── nlp/                   # parsers, liver-only text, models, hybrid, Phase 9 pipeline, metrics
│       ├── data/              # raw CSV, audit, gold set, adjudication
│       └── schemas/           # Pydantic schemas (inference, pipeline record, gold standard, ...)
├── scripts/                   # complete workflows, run from the repository root
│   ├── cv/                    # split, train, audit, calibrate, predict, lesion boxes, detector, locate the lesion
│   └── nlp/                   # data preparation, run_pipeline, silver set, evaluation
│       ├── learned_presence/  # classical presence model experiments
│       ├── llm/               # Phase 7 API LLMs and the LLM annotator roles
│       └── transformers/
│           ├── presence/      # BERT / BioBERT / ClinicalBERT presence
│           └── extraction/    # 6.2 extraction, parsers v1.2/v1.3, Challenge-B, Phase 8 run
├── configs/cv/                # training configurations (YAML)
├── notebooks/
│   ├── cv/                    # five notebooks that show the results, and one that runs jobs on Colab
│   └── nlp/                   # exploration and visual inspection
├── tests/                     # pytest suite
├── results/                   # committed metrics, reports and predictions
├── docs/
│   ├── cv/                    # model card, lesion location, legacy letterbox configuration record
│   ├── media/                 # README animations (SVG)
│   └── nlp/                   # annotation guidelines, phase plans and reports
├── data/                      # datasets (gitignored; see data/README.md)
└── models/                    # weights (gitignored), except the frozen CV model (Git LFS)
```

Responsibilities:

- `.py` files in `src/` hold reusable code: preprocessing, parsing, metrics,
  schemas and shared helpers.
- `scripts/` holds entry points that run a complete workflow and import from
  `src/`.
- `.ipynb` notebooks are for exploration, visual checks and results; they
  import from `src/` and show their output inline. The CV notebooks only read
  saved results, so they run without data or a GPU
  ([notebooks/cv/README.md](notebooks/cv/README.md)).

## Setup

Requires Python 3.12+. Dependencies are declared once, in `pyproject.toml`.
From the repository root:

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -e ".[dev,cv]"  # cv: lesion boxes, detector and CV notebooks; add ,llm for Phase 7
Copy-Item .env.example .env
```

Or with [uv](https://docs.astral.sh/uv/), which installs the exact versions
pinned in `uv.lock`, so every team member gets the same environment:

```powershell
uv sync --extra dev --extra cv    # cv: lesion boxes, detector and CV notebooks; add --extra llm for Phase 7
uv run pytest
uv run ruff check .          # lint; also runs in CI
```

After changing a dependency in `pyproject.toml`, run `uv lock` and commit
`uv.lock` with it; CI fails when the two disagree.

- The editable install makes `liversira_ai` importable everywhere. Run every
  script from the repository root.
- `.env` sets `PYTHONDONTWRITEBYTECODE=1`; VS Code applies it automatically.
- **GPU:** the default install is CPU-only PyTorch. For CUDA, reinstall the
  same pinned versions from the CUDA 13.2 index:

  ```powershell
  .venv\Scripts\python.exe -m pip install --force-reinstall --no-deps torch==2.15.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cu132
  ```

- **Colab:** [`run_on_colab.ipynb`](notebooks/cv/run_on_colab.ipynb) runs the
  long CV jobs. It takes the code from GitHub and the data from
  `MyDrive/LiverSira AI/Training/data`, so nothing has to be uploaded again.
  The NLP notebooks run from `MyDrive/LiverSira AI/Training/` (with `data/`,
  `src/`, `notebooks/`); there, re-upload `src/` whenever it changes.
- **LLM keys** are read from the environment variables named in
  `scripts/nlp/llm/config.json` and are never stored.
- **CV model:** the frozen checkpoints are stored with Git LFS; run
  `git lfs pull` before `scripts/cv/predict.py`.
- **Lesion detector:** its three weight files are too large for Git. Copy them
  from Drive ([data/README.md](data/README.md#weights-of-the-lesion-detector)).

## Data

Datasets are not in Git. Place the AbdomenAtlas CSV and PDF reports under
`data/raw/nlp/` and the original SMC-LUD dataset under
`data/raw/cv/SMC-LUD/`. [data/README.md](data/README.md) describes the
expected layout and how each generated file is produced.

## NLP workflow

The workflow rests on one idea: **develop on Train and Validation, freeze,
then evaluate once.** No number from a held-out set is ever used to change a
system.

1. **Prepare once.** Clean the reports, audit them against their source
   labels and freeze study-level Train / Validation / Test splits
   (`scripts/nlp/prepare_dataset.py`).
2. **Read only the liver.** Every extraction candidate reads the liver-only
   text, so a lesion in another organ cannot be mistaken for a liver lesion.
3. **Build several candidates, side by side.** A deterministic parser that
   cites its evidence, a classical TF-IDF + LR model, fine-tuned transformers,
   and a hybrid that keeps the parser's answer and lets the model fill only
   what the parser leaves empty. API LLMs are measured as references.
4. **Stress-test with Challenge Sets.** Synthetic items target known hard
   phrasings (ordering, counting, negation, non-lesion sizes). Sets that were
   seen during development are used for diagnosis only.
5. **Freeze, then evaluate once.** Code, weights, configs and the analysis
   plan are hashed before the final run. Each Test evaluation runs once and
   is never re-run, and changes after a result are recorded as dated
   amendments.
6. **Build the held-out references without people** (Phase 8 Amendment 5).
   Two LLMs annotate the gold-set sample with code-checked quotes and a third
   adjudicates (`scripts/nlp/silver_set.py`). Challenge-B is written
   label-first: code samples each case, one model writes the item, and models
   of other families read it blind
   (`scripts/nlp/transformers/extraction/generate_challenge_b.py`). Nobody on
   the team reads the items. These are LLM-built references, not a clinical
   gold standard; the human workflow (`scripts/nlp/gold_set.py`) stays
   available.

Scripts live in `scripts/nlp/`; those that import each other run as modules
(`python -m scripts.nlp.…`). Each script's docstring explains how to run it,
and [`results/nlp/README.md`](results/nlp/README.md) maps every report to the
script that wrote it. The plans and decisions are in `docs/nlp/`.

## CV workflow

The CV side rests on three ideas: **split by patient, never by image**;
**check what the model can see besides the lesion** before trusting a score;
and **freeze, then evaluate once**.

| Step | What happens | Code | Results |
|---|---|---|---|
| 1. Split | Images are copied into Train, Validation and Test by patient, and every file is checked against its checksum | `materialize_cv_split.py` | [notebook 1](notebooks/cv/01_data_and_shortcuts.ipynb) |
| 2. Preprocess | EXIF rotation, trim black borders, resize to 224 × 224 | `cv/data/preprocessing.py` | notebook 1 |
| 3. Look for shortcuts | What tells the classes apart without the lesion? | `shortcut_probes.py` | notebook 1 |
| 4. Train and select | Five setups; the shape of the frame may change fewer than 10% of the decisions; only `square_layer4_rrc` (C2) passes | `train.py`, `audit.py` | [notebook 2](notebooks/cv/02_classifier.ipynb) |
| 5. Calibrate, freeze, test once | Temperature and thresholds from Validation, then one Test run | `calibrate.py`, `evaluate_test.py` | notebook 2 |
| 6. Find the lesion's place | Boxes from the radiologists' marks, and the same views without marks | `build_lesion_boxes.py` | [notebook 3](notebooks/cv/03_lesion_boxes.ipynb) |
| 7. Is the lesion used? | The lesion against ordinary tissue, and between patients of one kind of scanner | `same_scanner_test.py` | [notebook 4](notebooks/cv/04_lesion_signal.ipynb) |
| 8. Detect it | A detector, and the one answer the app gets | `train_lesion_detector.py`, `evaluate_lesion_location.py` | [notebook 5](notebooks/cv/05_lesion_detector.ipynb) |

Scripts are in `scripts/cv/`; each docstring says how to run it and what it
needs. [`results/cv/README.md`](results/cv/README.md) lists every result file.

```powershell
python scripts/cv/train.py configs/cv/square_layer4_rrc.yaml      # Train and Validation only
python scripts/cv/audit.py models/cv/square_layer4_rrc            # shortcut probes, aspect swap, Grad-CAM
python scripts/cv/calibrate.py models/cv/square_layer4_rrc        # T and thresholds on Validation
python scripts/cv/evaluate_lesion_location.py                     # the app's lesion box, on Validation
```

The earlier letterbox pipeline (kept in `letterbox.py` for reference) padded
every Hemangioma image with black bars and no HCC image, because only the HCC
images are square, so its historical numbers are not evidence of lesion
recognition. [`results/cv/preprocessing_report.md`](results/cv/preprocessing_report.md)
describes that legacy pipeline.

## Tests

```powershell
pytest
```

CI runs the suite on Python 3.12 and 3.14 with the CPU build of PyTorch. Tests that
need `data/` or model weights skip themselves when those files are absent.

## Results

`results/` holds the metrics, reports, predictions and manifests of the
experiments above, kept exactly as produced.
[`results/nlp/README.md`](results/nlp/README.md) says which NLP report to read
first, and [`results/cv/README.md`](results/cv/README.md) says what every CV
file holds. Two things to know:

- Some result files name script paths from before a reorganisation.
- Recorded SHA-256 values were computed on a Windows checkout (CRLF line
  endings), so verify them on Windows or after converting line endings.

## Licence and data notice

The source code in this repository is released under the MIT License (see
`LICENSE`).

The MIT License does not cover data. Some files under `results/nlp/`,
`tests/fixtures/` and the saved outputs of `notebooks/nlp/` contain text
excerpts and study identifiers (`BDMAP_…`) from the radiology reports of
AbdomenAtlas 3.0 (Bassi et al., "RadGPT: Constructing 3D Image-Text Tumor
Datasets", ICCV 2025), distributed as AbdomenAtlas 3.0 Mini under the Creative
Commons Attribution-NonCommercial-ShareAlike 4.0 International licence
(CC BY-NC-SA 4.0). Those excerpts, and any file that reproduces them, remain
under CC BY-NC-SA 4.0: they may be shared and adapted for non-commercial
purposes only, with attribution to the AbdomenAtlas authors, and under the
same licence. Complete reports are not distributed, but result files contain
many verbatim excerpts of the liver-related sentences.

This repository does not include the SMC-LUD dataset, and no ultrasound
images are tracked in the current tree. Older commits in the public history
still contain some (a preprocessing contact sheet and image outputs saved in
earlier versions of two CV notebooks, the old 04 and 07); the history has not
been rewritten.
Obtain the dataset from its Figshare record and follow its terms.

The animations in `docs/media/` are drawings; they contain no dataset text or
images.
