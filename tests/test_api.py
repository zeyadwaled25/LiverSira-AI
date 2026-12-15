"""Phase 10: the local API (stub models) and the release check."""

import json

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from liversira_ai.common.paths import ROOT  # noqa: E402
from liversira_ai.nlp.api import MAX_TEXT_CHARS, create_app  # noqa: E402
from liversira_ai.nlp.release import RELEASE, RELEASE_FILES, RELEASE_MANIFEST, check_release  # noqa: E402
from liversira_ai.nlp.schemas.pipeline_schema import PipelineRecord  # noqa: E402
from test_pipeline import QUANTIFIED, make  # noqa: E402


@pytest.fixture
def client():
    pipeline, _ = make()
    return TestClient(create_app(pipeline)), pipeline


def test_records_returns_what_the_pipeline_gives(client):
    api, pipeline = client
    response = api.post("/records", json={"id": "study-1", "text": QUANTIFIED})
    assert response.status_code == 200
    record = PipelineRecord.model_validate(response.json())
    assert record == pipeline.run_one(QUANTIFIED, "study-1")


@pytest.mark.parametrize("body", [
    {"id": "x"},                                  # no text
    {"text": "liver", "extra": 1},                # unknown field
    {"id": "", "text": "liver"},                  # empty id
    {"text": "a" * (MAX_TEXT_CHARS + 1)},         # too long
])
def test_records_rejects_bad_input(client, body):
    assert client[0].post("/records", json=body).status_code == 422


def test_versions_reports_the_release_and_the_check(client):
    body = client[0].get("/versions").json()
    assert body["release"] == RELEASE
    assert body["versions"]["record_schema"] == "1.1"
    assert body["frozen"] is (not body["problems"])


def test_release_check_fails_on_a_changed_file(tmp_path):
    manifest = {"release": RELEASE, "sha256": {name: "0" * 64 for name in RELEASE_FILES}}
    (tmp_path / RELEASE_MANIFEST).parent.mkdir(parents=True)
    (tmp_path / RELEASE_MANIFEST).write_text(json.dumps(manifest), encoding="utf-8")
    for name in RELEASE_FILES:
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text('{"sha256": {}, "verdicts": {}}', encoding="utf-8")  # read by check_frozen
    problems = check_release(tmp_path)
    assert all(f"{name}: changed since the release {RELEASE} freeze" in problems for name in RELEASE_FILES)


def test_committed_release_files_match_the_release_freeze():
    if not (ROOT / RELEASE_MANIFEST).exists():
        pytest.skip(f"release {RELEASE} is not frozen yet")
    # The model files are gitignored (missing in CI); every file that is here must match.
    assert [p for p in check_release() if not p.endswith(": missing")] == []
