"""The web API with fake models: auth, validation, predictions and history."""

import io

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("sqlalchemy")

from fastapi.testclient import TestClient  # noqa: E402
from PIL import Image  # noqa: E402

from liversira_ai.api.config import Settings, load_settings  # noqa: E402
from liversira_ai.api.db import normalize_url  # noqa: E402
from liversira_ai.api.explain import explain_image  # noqa: E402
from liversira_ai.api.main import create_app  # noqa: E402
from liversira_ai.api.security import create_token, read_token  # noqa: E402
from liversira_ai.api.services import ModelUnavailable, image_response, report_response  # noqa: E402
from liversira_ai.nlp.liver_text import extract_liver_text  # noqa: E402

PASSWORD = "secret123"
SECRET = "test-secret-" + "0" * 32


class FakeModels:
    def __init__(self, p_hcc=0.8, available=True):
        self.p_hcc = p_hcc
        self.available = available
        self.images = []

    def predict_image(self, image):
        if not self.available:
            raise ModelUnavailable("seed0.pt is a Git LFS pointer")
        self.images.append(image.size)
        return image_response({"status": "ok", "decision": "HCC" if self.p_hcc >= 0.362 else "Hemangioma",
                               "p_hcc": self.p_hcc, "threshold": 0.362, "colored_fraction": 0.0,
                               "warning": None, "note": "note"})

    def analyze_report(self, text):
        if not self.available:
            raise ModelUnavailable("NLP files missing")
        liver = extract_liver_text(text)
        start = liver.text.lower().find("two")
        record = {
            "liver_lesions": {"has_lesion": True, "lesion_count": 2, "largest_lesion": None},
            "fields": [{"field": "presence", "status": "extracted", "value": True, "score": 0.9, "source": "P1"},
                       {"field": "count", "status": "extracted", "value": "2", "reason": "explicit",
                        "source": "parser_v1_2"}],
            "evidence_spans": [{"target_field": "liver_lesions.lesion_count", "text": "two",
                                "start": start, "end": start + 3}] if start >= 0 else [],
            "review_flags": [], "needs_review": False, "versions": {"pipeline": "1.2.0"},
            "liver_described": bool(liver.text),
        }
        return report_response(text, liver, record)

    def info(self):
        return [{"name": "fake", "task": "t", "input": "i", "loaded": True, "available": self.available,
                 "detail": None}]


def make_client(models=None, **overrides):
    settings = Settings(database_url="sqlite://", jwt_secret=SECRET, max_upload_mb=0.5, **overrides)
    return TestClient(create_app(settings, models or FakeModels()))


@pytest.fixture
def client():
    return make_client()


def signup(client, email="dana@example.com", name="Dana"):
    r = client.post("/api/auth/register", json={"email": email, "full_name": name, "password": PASSWORD})
    assert r.status_code == 201, r.text
    return {"Authorization": f"Bearer {r.json()['access_token']}"}


def png(size=(64, 48), color=(90, 90, 90), fmt="PNG"):
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, format=fmt)
    return buf.getvalue()


# ── auth ──────────────────────────────────────────────────────

def test_register_login_and_me(client):
    headers = signup(client, email="Dana@Example.com")
    assert client.get("/api/auth/me", headers=headers).json()["email"] == "dana@example.com"
    r = client.post("/api/auth/login", json={"email": "DANA@example.com", "password": PASSWORD})
    assert r.status_code == 200
    assert r.json()["token_type"] == "bearer" and r.json()["user"]["full_name"] == "Dana"
    form = client.post("/api/auth/token", data={"username": "dana@example.com", "password": PASSWORD})
    assert form.status_code == 200


def test_duplicate_email_is_409(client):
    signup(client)
    r = client.post("/api/auth/register", json={"email": "DANA@example.com", "full_name": "D", "password": PASSWORD})
    assert r.status_code == 409


@pytest.mark.parametrize("password", ["short1", "lettersonly", "12345678", "a1" * 40])
def test_weak_passwords_are_refused(client, password):
    r = client.post("/api/auth/register", json={"email": "x@example.com", "full_name": "X", "password": password})
    assert r.status_code == 422


def test_bad_email_and_extra_fields_are_refused(client):
    assert client.post("/api/auth/register", json={"email": "nope", "full_name": "X",
                                                   "password": PASSWORD}).status_code == 422
    assert client.post("/api/auth/register", json={"email": "a@example.com", "full_name": "X", "password": PASSWORD,
                                                   "is_admin": True}).status_code == 422


def test_wrong_password_and_unknown_user_look_the_same(client):
    signup(client)
    wrong = client.post("/api/auth/login", json={"email": "dana@example.com", "password": "wrong123"})
    unknown = client.post("/api/auth/login", json={"email": "who@example.com", "password": "wrong123"})
    assert wrong.status_code == unknown.status_code == 401
    assert wrong.json() == unknown.json()


@pytest.mark.parametrize("token", [None, "garbage", create_token(1, "other-" + SECRET, 5)[0], create_token(1, SECRET, -1)[0]])
def test_protected_routes_need_a_valid_token(client, token):
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    assert client.get("/api/predictions", headers=headers).status_code == 401
    assert client.get("/api/auth/me", headers=headers).status_code == 401


def test_token_round_trip():
    token, seconds = create_token(7, SECRET, 10)
    assert read_token(token, SECRET) == 7 and seconds == 600
    assert read_token(token, "other-" + SECRET) is None


def test_production_needs_a_secret():
    with pytest.raises(RuntimeError):
        load_settings({"LIVERSIRA_ENV": "production"})
    with pytest.raises(RuntimeError):
        load_settings({"LIVERSIRA_ENV": "production", "LIVERSIRA_JWT_SECRET": "short"})
    s = load_settings({"LIVERSIRA_JWT_SECRET": "k", "LIVERSIRA_CORS_ORIGINS": "https://a.app, https://b.app"})
    assert s.jwt_secret == "k" and s.cors_origins == ["https://a.app", "https://b.app"]


def test_postgres_urls_use_psycopg():
    assert normalize_url("postgres://u:p@h/db") == "postgresql+psycopg://u:p@h/db"
    assert normalize_url("sqlite:///x.db") == "sqlite:///x.db"


# ── image predictions ─────────────────────────────────────────

def test_image_prediction_is_saved(client):
    headers = signup(client)
    r = client.post("/api/predictions/image", headers=headers, files={"file": ("scan.png", png(), "image/png")},
                    data={"patient_label": "  Case 1 "})
    assert r.status_code == 201, r.text
    body = r.json()
    assert body["kind"] == "image" and body["patient_label"] == "Case 1" and body["input_name"] == "scan.png"
    assert body["result"]["decision"] == "HCC" and body["score"] == 0.8
    assert body["result"]["explanation"] and body["result"]["caveats"]
    assert "gradcam" not in body["result"]
    assert client.get(f"/api/predictions/{body['id']}", headers=headers).json()["summary"] == body["summary"]


def test_jpeg_is_accepted(client):
    headers = signup(client)
    r = client.post("/api/predictions/image", headers=headers, files={"file": ("a.jpg", png(fmt="JPEG"), "image/jpeg")})
    assert r.status_code == 201


def test_non_image_upload_is_415(client):
    headers = signup(client)
    r = client.post("/api/predictions/image", headers=headers, files={"file": ("a.png", b"not an image", "image/png")})
    assert r.status_code == 415
    gif = io.BytesIO()
    Image.new("RGB", (8, 8)).save(gif, format="GIF")
    r = client.post("/api/predictions/image", headers=headers, files={"file": ("a.gif", gif.getvalue(), "image/gif")})
    assert r.status_code == 415


def test_large_upload_is_413(client):
    headers = signup(client)
    r = client.post("/api/predictions/image", headers=headers,
                    files={"file": ("big.png", b"0" * (600 * 1024), "image/png")})
    assert r.status_code == 413


def test_missing_model_is_503_and_nothing_is_saved():
    client = make_client(FakeModels(available=False))
    headers = signup(client)
    r = client.post("/api/predictions/image", headers=headers, files={"file": ("a.png", png(), "image/png")})
    assert r.status_code == 503 and "LFS" in r.json()["detail"]
    r = client.post("/api/predictions/report", headers=headers, json={"text": "The liver is normal."})
    assert r.status_code == 503
    assert client.get("/api/predictions", headers=headers).json()["total"] == 0


def test_image_explanation_flags_close_calls():
    assert any("less certain" in line for line in explain_image({"status": "ok", "p_hcc": 0.40, "threshold": 0.362,
                                                                 "decision": "HCC"}))
    assert explain_image({"status": "rejected", "warning": "colored"}) == ["colored"]


# ── report predictions ────────────────────────────────────────

REPORT = "FINDINGS: The liver shows two hypoechoic lesions. The spleen is normal."


def test_report_prediction_maps_evidence_to_the_original(client):
    headers = signup(client)
    r = client.post("/api/predictions/report", headers=headers, json={"text": REPORT, "patient_label": "Case 2"})
    assert r.status_code == 201, r.text
    result = r.json()["result"]
    assert "spleen" not in result["liver_text"].lower()
    assert result["lesion_count"] == "2" and result["count_reason"] == "explicit"
    span = result["evidence_spans"][0]
    assert REPORT[span["original_start"]:span["original_end"]] == "two"
    assert r.json()["summary"] == "Lesion present, count 2"


@pytest.mark.parametrize("text", ["", "   "])
def test_blank_report_is_422(client, text):
    headers = signup(client)
    assert client.post("/api/predictions/report", headers=headers, json={"text": text}).status_code == 422


def test_long_report_is_422():
    client = make_client(max_report_chars=50)
    headers = signup(client)
    assert client.post("/api/predictions/report", headers=headers, json={"text": "x" * 51}).status_code == 422


# ── history ───────────────────────────────────────────────────

def test_history_is_private_paged_filtered_and_deletable(client):
    dana = signup(client)
    sam = signup(client, email="sam@example.com", name="Sam")
    for i in range(3):
        client.post("/api/predictions/report", headers=dana, json={"text": REPORT, "patient_label": f"Case {i}"})
    client.post("/api/predictions/image", headers=dana, files={"file": ("a.png", png(), "image/png")})
    page = client.get("/api/predictions?limit=2", headers=dana).json()
    assert page["total"] == 4 and len(page["items"]) == 2 and page["items"][0]["kind"] == "image"
    assert client.get("/api/predictions?kind=report", headers=dana).json()["total"] == 3
    assert client.get("/api/predictions?q=case 1", headers=dana).json()["total"] == 1

    first = page["items"][0]["id"]
    assert client.get("/api/predictions", headers=sam).json()["total"] == 0
    assert client.get(f"/api/predictions/{first}", headers=sam).status_code == 404
    assert client.delete(f"/api/predictions/{first}", headers=sam).status_code == 404
    assert client.delete(f"/api/predictions/{first}", headers=dana).status_code == 204
    assert client.get(f"/api/predictions/{first}", headers=dana).status_code == 404


def test_health_models_and_docs(client):
    assert client.get("/api/health").json() == {"status": "ok"}
    assert client.get("/api/models").json()[0]["available"] is True
    assert "/api/predictions/image" in client.get("/openapi.json").json()["paths"]
