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
        M --> N[External<br/>data]
    end
    classDef done fill:#0f766e,stroke:#5eead4,color:#fff
    classDef wait fill:#78350f,stroke:#fbbf24,color:#fff
    class A,B,C,D,E,F,R,J,K,L,M done
    class G,H,N wait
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
- ✅ **CV:** patient-level split, preprocessing v1, baseline, shortcut audit,
  caliper and lesion-vs-tissue studies, then a frozen, calibrated 3-seed
  model with **one Test run** (1 December 2026), single-image inference,
  TorchScript export and a [model card](docs/cv/model_card.md).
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
| Four 32 × 32 corners alone, patient AUC | **0.973** [0.938, 0.995] | 0.989 |

The scores are high, but the corners (no lesion in them) still carry the
class, and changing only the frame's shape flips 11.3% of Test images. Test
comes from the same source as Train, so these numbers do not show that the
model recognizes the lesion.

### CV conclusion

What each input reaches (patient-level AUC, development data only):

| Input | AUC | What it shows |
|---|---|---|
| Whole frame | 0.996 (linear probe, Validation) | Mostly a source fingerprint: a blank image of the same size, or the frame's corners alone, reach 1.000 and 0.9996 |
| Lesion region (inside the calipers) | about 0.89 (trained, Train 5-fold CV) | |
| Ordinary tissue from the same frames, no lesion | about 0.90 (trained, Train 5-fold CV) | As good as the lesion |

Tissue that never shows the lesion separates HCC from Hemangioma as well as
the lesion does. That signal may be real liver disease or an acquisition
fingerprint, and SMC-LUD cannot tell them apart. **SMC-LUD alone therefore
cannot show that a model learns the lesion.** The frozen model's Test run
confirms it: its corners alone still reach AUC 0.973. Showing lesion learning
needs other data, ideally both classes from the same devices.

## Structure

```text
LiverSira AI/
├── src/liversira_ai/          # reusable package (installed in editable mode)
│   ├── common/                # paths, hashing and Git provenance helpers
│   ├── cv/                    # training, calibration, inference, shortcut probes, calipers, Grad-CAM
│   │   └── data/              # split materialization, preprocessing v1, letterbox
│   └── nlp/                   # parsers, liver-only text, models, hybrid, Phase 9 pipeline, metrics
│       ├── data/              # raw CSV, audit, gold set, adjudication
│       └── schemas/           # Pydantic schemas (inference, pipeline record, gold standard, ...)
├── scripts/                   # complete workflows, run from the repository root
│   ├── cv/                    # split, train, audit, calibrate, predict, TorchScript export
│   └── nlp/                   # data preparation, run_pipeline, silver set, evaluation
│       ├── learned_presence/  # classical presence model experiments
│       ├── llm/               # Phase 7 API LLMs and the LLM annotator roles
│       └── transformers/
│           ├── presence/      # BERT / BioBERT / ClinicalBERT presence
│           └── extraction/    # 6.2 extraction, parsers v1.2/v1.3, Challenge-B, Phase 8 run
├── configs/cv/                # training configurations (YAML)
├── notebooks/                 # exploration and visual inspection (CV 04–10)
│   ├── cv/
│   └── nlp/
├── tests/                     # pytest suite
├── results/                   # committed metrics, reports and predictions
├── docs/
│   ├── cv/                    # model card, legacy letterbox configuration record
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
- `.ipynb` notebooks are for exploration, visual checks and experiments; they
  import from `src/` and show their output inline.

## Setup

Requires Python 3.12+. Dependencies are declared once, in `pyproject.toml`.
From the repository root:

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -e ".[dev]"     # add ,llm for the Phase 7 scripts
Copy-Item .env.example .env
```

Or with [uv](https://docs.astral.sh/uv/), which installs the exact versions
pinned in `uv.lock`, so every team member gets the same environment:

```powershell
uv sync --extra dev          # add --extra llm for the Phase 7 scripts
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

- **Colab:** notebooks run from `MyDrive/LiverSira AI/Training/` (with
  `data/`, `src/`, `notebooks/`). Re-upload `src/` whenever it changes.
- **LLM keys** are read from the environment variables named in
  `scripts/nlp/llm/config.json` and are never stored.
- **CV model:** the frozen checkpoints are stored with Git LFS; run
  `git lfs pull` before `scripts/cv/predict.py`.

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

1. **Patient-level split.** `patient_level_manifest.csv` is the source of
   truth. `scripts/cv/materialize_cv_split.py` copies the images into the
   split and checks every file against its checksum; the originals are never
   moved or modified.
2. **Preprocessing v1** (`liversira_ai.cv.data.preprocessing`): load, apply
   EXIF orientation and trim solid black borders. Then either keep the native
   aspect (short side 224, the baseline) or stretch to 224 × 224 (the frozen
   model).
3. **Baseline** ([notebook 05](notebooks/cv/05_baseline_training.ipynb)):
   frozen ImageNet ResNet-18 with a trained head; patient-level Validation
   accuracy 0.933 (139/149).
4. **Shortcut audit** ([06](notebooks/cv/06_shortcut_probes.ipynb),
   [07](notebooks/cv/07_caliper_feasibility.ipynb),
   [08](notebooks/cv/08_lesion_vs_tissue.ipynb)): the frame's shape and its
   corners separate the classes on their own, caliper marks are a new cue,
   and tissue without the lesion works as well as the lesion. Details below.
5. **Train, select, calibrate** ([notebook 09](notebooks/cv/09_full_image_training.ipynb)):
   configurations in `configs/cv/` train on Train, with the epoch count chosen
   by 5-fold patient-grouped CV. Of the five configurations audited, only
   `square_layer4_rrc` (3 seeds, square 224 input, RandomResizedCrop) passed
   the mandatory aspect-swap gate (< 10% of Validation images flip). The
   temperature and thresholds are then fitted on Validation, and the model is
   frozen.
6. **Test, once** ([notebook 10](notebooks/cv/10_test_evaluation.ipynb)): the
   notebook checks the frozen hashes before opening Test. Nothing was changed
   after the run.

```powershell
python scripts/cv/train.py configs/cv/square_layer4_rrc.yaml      # Train and Validation only
python scripts/cv/audit.py models/cv/square_layer4_rrc            # shortcut probes, aspect swap, Grad-CAM
python scripts/cv/calibrate.py models/cv/square_layer4_rrc        # T and thresholds on Validation
```

<details>
<summary><b>Shortcut audit in detail</b> (notebooks 06 and 07)</summary>

In the probes (`liversira_ai.cv.shortcut_probes`), the backbone is frozen at
ImageNet weights, so its features are cached once per input variant and each probe
is a logistic head. Patient-level Validation AUC:

| Variant | AUC [95% CI] | Train 5-fold CV AUC |
|---|---|---|
| native | 0.996 [0.988, 1.000] | 0.999 |
| shape_only (blank image, native H×W) | 1.000 | 0.999 |
| fixed_shape (224×224 windows) | 0.964 [0.934, 0.986] | 0.964 |
| jpeg_q50 (one JPEG re-encode) | 0.991 [0.974, 1.000] | 0.998 |
| letterbox | 1.000 | 0.999 |
| rect_224x278 (one shape; HCC cropped instead) | 0.9995 [0.998, 1.000] | 0.992 |
| reflect_square (whole frame, reflection-padded) | 1.000 | 0.9995 |
| corners (four 32×32 corner patches) | 0.9996 [0.998, 1.000] | 0.998 |
| near-black top corners only (no tissue) | 0.880 [0.811, 0.937] | — |

- **Shape alone** classifies every Validation patient.
- **The `fixed_shape` drop comes from cropping, not from removing shape.**
  `fixed_shape` is the only variant that drops (paired ΔAUC 0.032
  [0.010, 0.060]). `rect_224x278` also gives every input one shape but
  crops HCC instead of Hemangioma, and it does not drop.
- **Regions with no anatomy still separate the classes:** corner patches
  give AUC 0.9996, and near-black background alone gives 0.880. That is an
  acquisition or export fingerprint.
- **Black corners differ in their raw values.** 99.8% of Hemangioma black
  corners are perfectly flat (a single value, 0 or 1). About 10% of HCC
  black corners carry noise or marks up to about 8 of 255.
- **The dataset has no device or date field.** Every HCC image is 512×512
  (JPG or PNG); every Hemangioma image is JPG in one of 16 other sizes.
  The two classes were also confirmed differently: HCC by pathology,
  Hemangioma by imaging (as described in a
  [preprint that uses SMC-LUD](https://www.researchsquare.com/article/rs-10755856)).
  So cases were likely selected through different routes.
- **No preprocessing tested here removes the class signal**, so
  Validation scores on SMC-LUD alone cannot show that a model recognizes
  the lesion. This needs external data with both classes from the same
  devices, or must be stated as a limit of the study.
- One JPEG re-encode changes nothing measurable (ΔAUC 0.004
  [−0.002, 0.016]), but it cannot erase the original compression either.

**Known shortcuts that remain in preprocessing v1:**

| Shortcut | Evidence (patient-level Validation AUC) | Removed by preprocessing? |
|---|---|---|
| Frame shape (HCC square, Hemangioma not) | blank image of the same size: 1.000 | No; one-shape variants keep the signal |
| Frame content outside the anatomy (corners, framing) | four 32×32 corners: 0.9996 | No |
| Small marks in black background (HCC only) | near-black top corners: 0.880 | No; a black clamp gave 0.858 and was rejected |
| File format (HCC 57% PNG in Train, Hemangioma all JPG) and JPEG tables | one re-encode: ΔAUC 0.004 [−0.002, 0.016] | Not measurable with this test |
| Diagnosis route (HCC pathology, Hemangioma imaging) | dataset description | No; needs other data |

**Caliper feasibility** ([notebook 07](notebooks/cv/07_caliper_feasibility.ipynb),
`liversira_ai.cv.calipers`). Could the radiologists' caliper marks give
lesion crops without the frame shortcuts? No model is trained. The marks
are detected with one rule for both classes; the detector matches the
true box (IoU ≥ 0.5) in 94% of Hemangioma frames that have a clean twin.
The gate **fails**:
- Patches around the repainted marks still separate the classes
  (AUC 0.987), so the marks and their removal are a new class cue.
- On the same frames, lesion crops separate the classes no better than
  tissue crops from elsewhere in the frame (ΔAUC 0.007 [−0.13, 0.148]).
- No frame of the 269 patients outside the split is a near-duplicate of
  a Train, Validation or Test frame; they stay unused.

</details>

<details>
<summary><b>Lesion vs tissue in detail</b> (notebook 08)</summary>

Crops come from inside the lesion, where no mark reaches (1 of 192
Hemangioma twin frames has mark pixels in its crop). Two models are
trained with the same recipe (layer4 + head, augmentation, 3 seeds) on
the same frames: one on lesion crops, one on same-size tissue crops from
elsewhere in the frame. Patient-level AUC:

| | Lesion | Tissue | Lesion − tissue [95% CI] |
|---|---|---|---|
| Validation (85 patients, epoch chosen on Validation) | 0.956 | 0.893 | 0.063 [0.002, 0.143] |
| Train 5-fold CV (301 patients, fixed epochs) | 0.891 | 0.906 | −0.014 [−0.052, 0.022] |

Tissue that never shows the lesion reaches about 0.90, and the larger,
cleaner CV estimate shows no lesion advantage. SMC-LUD cannot show that a
classifier uses the lesion.

</details>

The earlier letterbox pipeline (kept in `letterbox.py` for reference) padded
every Hemangioma image with black bars and no HCC image, because only the HCC
images are square, so its historical numbers are not evidence of lesion
recognition. [`results/cv/preprocessing_report.md`](results/cv/preprocessing_report.md)
describes that legacy pipeline.

## Tests

```powershell
pytest
```

CI runs the suite on Python 3.14 with the CPU build of PyTorch. Tests that
need `data/` or model weights skip themselves when those files are absent.

## Results

`results/` holds the metrics, reports, predictions and manifests of the
experiments above, kept exactly as produced.
[`results/nlp/README.md`](results/nlp/README.md) says which report to read
first. Two things to know:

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
earlier versions of notebooks 04 and 07); the history has not been rewritten.
Obtain the dataset from its Figshare record and follow its terms.

The animations in `docs/media/` are drawings; they contain no dataset text or
images.
