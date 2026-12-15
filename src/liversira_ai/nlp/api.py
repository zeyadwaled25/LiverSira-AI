"""Local HTTP API for the NLP pipeline (release 1.0).

    python -m scripts.nlp.serve          # http://127.0.0.1:8000, interactive docs at /docs

- ``POST /records`` with ``{"id": "study-1", "text": "<liver-only report text>"}`` returns one
  ``PipelineRecord`` (record schema 1.1), exactly what ``Pipeline.run_one`` gives.
- ``GET /versions`` returns the release, the version of every component, and whether any frozen
  file differs from the Phase 8 freeze or the release freeze (``release.check_release``).

Everything runs on this machine: no LLM or outside service is called. The report text lives in
memory for the request only. Nothing here writes, logs or keeps it; the server's access log has
the method and path, not the body.
"""

from __future__ import annotations

import threading

from fastapi import FastAPI
from pydantic import BaseModel, ConfigDict, Field

from liversira_ai.nlp.pipeline import Pipeline
from liversira_ai.nlp.release import RELEASE, check_release
from liversira_ai.nlp.schemas.pipeline_schema import ComponentVersions, PipelineRecord

MAX_TEXT_CHARS = 100_000  # a liver section is a few thousand characters; C3 reads 512 tokens


class ReportIn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str = Field(default="report", min_length=1, max_length=200)
    text: str = Field(..., max_length=MAX_TEXT_CHARS, description="Liver-only report text (plain text)")


class VersionsOut(BaseModel):
    release: str
    versions: ComponentVersions
    frozen: bool = Field(..., description="True when no frozen file differs from its freeze")
    problems: list[str]


def create_app(pipeline: Pipeline) -> FastAPI:
    app = FastAPI(title="LiverSira NLP", version=RELEASE,
                  description="Liver-only report text in, one PipelineRecord out. Not for clinical use.")
    lock = threading.Lock()  # one report at a time: one copy of each model, shared by every request

    @app.post("/records", response_model=PipelineRecord)
    def records(report: ReportIn) -> PipelineRecord:
        with lock:
            return pipeline.run_one(report.text, report.id)

    @app.get("/versions", response_model=VersionsOut)
    def versions() -> VersionsOut:
        problems = check_release()
        return VersionsOut(release=RELEASE, versions=pipeline.versions(), frozen=not problems, problems=problems)

    return app
