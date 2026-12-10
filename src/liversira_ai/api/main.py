"""The FastAPI application.

    uvicorn liversira_ai.api.main:app --reload        # http://127.0.0.1:8000/docs
"""

import logging

from fastapi import FastAPI, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from liversira_ai.api.config import Settings, get_settings
from liversira_ai.api.db import Database
from liversira_ai.api.routers import auth, predictions
from liversira_ai.api.services import ModelService, Models

log = logging.getLogger(__name__)

DESCRIPTION = """
LiverSira AI: liver ultrasound image classification (HCC vs Hemangioma) and liver lesion
presence and count from report text, with accounts and a prediction history.

**Research prototype, not for clinical use.** Sign in with `POST /api/auth/login`, or the
Authorize button here, then send `Authorization: Bearer <token>`.
"""


def create_app(settings: Settings | None = None, models: Models | None = None) -> FastAPI:
    settings = settings or get_settings()
    app = FastAPI(title="LiverSira AI API", version="0.1.0", description=DESCRIPTION)
    app.state.settings = settings
    app.state.database = Database(settings.database_url)
    app.state.database.create_tables()
    app.state.models = models or ModelService(nlp_device=settings.nlp_device)

    app.add_middleware(CORSMiddleware, allow_origins=settings.cors_origins, allow_credentials=False,
                       allow_methods=["GET", "POST", "DELETE"], allow_headers=["Authorization", "Content-Type"])

    @app.exception_handler(Exception)
    async def unexpected(request: Request, exc: Exception) -> JSONResponse:
        log.exception("unhandled error on %s %s", request.method, request.url.path)
        return JSONResponse({"detail": "Internal server error"}, status_code=status.HTTP_500_INTERNAL_SERVER_ERROR)

    @app.get("/api/health", tags=["health"])
    def health() -> dict:
        return {"status": "ok"}

    app.include_router(auth.router)
    app.include_router(predictions.router)
    return app


def __getattr__(name: str):
    # ``uvicorn liversira_ai.api.main:app`` builds the app on first access, so importing this
    # module (in tests, for example) does not create a database file.
    if name == "app":
        global app
        app = create_app()
        return app
    raise AttributeError(name)
