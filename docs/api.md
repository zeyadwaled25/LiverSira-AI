# Web API and web app

A FastAPI backend (`src/liversira_ai/api`) and a React web app (`frontend/`). Users sign up,
run the two frozen models, see each result explained, and find it again in their history.

**Research prototype, not for clinical use.** Every result carries the model card's caveats.

## Run locally

```bash
pip install -e ".[dev,api]"                 # or: uv sync --extra dev --extra api
git lfs pull                                 # the image model's checkpoints
uvicorn liversira_ai.api.main:app --reload   # http://127.0.0.1:8000/docs

cd frontend && npm install && npm run dev    # http://localhost:5173 (forwards /api to :8000)
```

Each model loads the first time it is used. If its files are missing, its endpoint answers
**503** with the reason and everything else keeps working: the image model needs `git lfs pull`,
the report pipeline needs its gitignored model files and the ClinicalBERT base checkpoint
(see the NLP section of the README).

## Settings (environment variables)

| Variable | Default | |
|---|---|---|
| `LIVERSIRA_ENV` | `development` | `production` requires a JWT secret of 32+ characters |
| `LIVERSIRA_DATABASE_URL` | `sqlite:///./liversira.db` | PostgreSQL: `postgresql://user:pass@host/db` (install the `postgres` extra) |
| `LIVERSIRA_JWT_SECRET` | random per start | Without it, sign-ins end when the server restarts |
| `LIVERSIRA_TOKEN_MINUTES` | `720` | Token lifetime |
| `LIVERSIRA_CORS_ORIGINS` | `http://localhost:5173,…` | Comma-separated origins of the web app |
| `LIVERSIRA_MAX_UPLOAD_MB` | `10` | Largest image upload |
| `LIVERSIRA_MAX_REPORT_CHARS` | `20000` | Longest report text |
| `LIVERSIRA_NLP_DEVICE` | auto | `cpu` or `cuda` for ClinicalBERT |

The web app reads `VITE_API_URL` at build time when the API is on another origin.
Tables are created at start-up (`create_all`); there are no migrations yet.

## Endpoints

Interactive docs at `/docs` (use **Authorize** to sign in). All `/api/predictions` routes need
`Authorization: Bearer <token>`, and each user sees only their own predictions.

| Method | Path | |
|---|---|---|
| POST | `/api/auth/register` | `{email, full_name, password}` → token. Password: 8+ characters with a letter and a digit. 409 if the e-mail exists |
| POST | `/api/auth/login` | `{email, password}` → token. 401 on a wrong e-mail or password (same answer for both) |
| POST | `/api/auth/token` | The same sign-in as a form, for `/docs` |
| GET | `/api/auth/me` | The signed-in user |
| GET | `/api/models` | The two models and whether each is loaded or unavailable |
| POST | `/api/predictions/image` | Multipart `file` (PNG, JPEG or BMP) and optional `patient_label`. 413 too large, 415 not an image, 503 model missing |
| POST | `/api/predictions/report` | `{text, patient_label?}`. The liver sentences are kept first (frozen `liver_text` filter), then pipeline 1.2 runs |
| GET | `/api/predictions` | History, newest first: `kind`, `q` (label search), `limit`, `offset` |
| GET | `/api/predictions/{id}` | One result with the model's full output |
| DELETE | `/api/predictions/{id}` | Delete one result |
| GET | `/api/health` | Liveness |

## What is explained, and what is not

- **Image:** the calibrated P(HCC), the 0.362 threshold, a plain-language reading, and the
  caveats (two classes only, reliance on the image frame, no external test). Images with many
  colored pixels (Doppler, CEUS) are rejected without a class.
- **Report:** presence (P1 score, not calibrated), count with its reason, the parser's evidence
  highlighted in the original report, review flags, and the fields that are not ready.
- **No Grad-CAM:** its mass falls on the edges of the ultrasound fan, not on the lesion
  ([model card](cv/model_card.md)), so it would suggest an explanation the model does not have.

## Stored data

`users` (e-mail, name, bcrypt hash) and `predictions` (kind, label, summary, score, review
flag, the model output as JSON, the report text or the image's file name and SHA-256).
Uploaded images are not stored. Ask users to use case labels, not patient names.

## Tests

```bash
pytest tests/test_api.py          # fake models: auth, validation, history, errors
cd frontend && npm test           # result components
```
