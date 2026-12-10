"""Run the models and keep each result in the user's history."""

import hashlib
import io
import warnings
from typing import Annotated, Literal

from fastapi import APIRouter, File, Form, HTTPException, Query, Response, UploadFile, status
from PIL import Image, UnidentifiedImageError
from sqlalchemy import func, select

from liversira_ai.api.explain import percent
from liversira_ai.api.deps import DbDep, ModelsDep, SettingsDep, UserDep
from liversira_ai.api.models import Prediction
from liversira_ai.api.schemas import ModelInfo, PredictionOut, PredictionPage, ReportRequest
from liversira_ai.api.services import ModelUnavailable

router = APIRouter(prefix="/api", tags=["predictions"])

IMAGE_FORMATS = {"PNG", "JPEG", "BMP"}
MAX_PIXELS = 40_000_000


def _unavailable(exc: ModelUnavailable) -> HTTPException:
    return HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, f"The model is not available on this server: {exc}")


def _clean_label(label: str | None) -> str | None:
    label = (label or "").strip()
    if len(label) > 120:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, "patient_label is longer than 120 characters")
    return label or None


def read_image(data: bytes) -> Image.Image:
    """Open an upload as an image; 415 for anything that is not a PNG, JPEG or BMP, 413 for huge images."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            image = Image.open(io.BytesIO(data))
            if image.format not in IMAGE_FORMATS:
                raise HTTPException(status.HTTP_415_UNSUPPORTED_MEDIA_TYPE, "Upload a PNG, JPEG or BMP image")
            if image.width * image.height > MAX_PIXELS:
                raise HTTPException(status.HTTP_413_CONTENT_TOO_LARGE, "The image has too many pixels")
            image.load()
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError, Image.DecompressionBombWarning):
        raise HTTPException(status.HTTP_415_UNSUPPORTED_MEDIA_TYPE, "The file is not a readable PNG, JPEG or BMP image")
    return image


@router.get("/models", response_model=list[ModelInfo], tags=["models"])
def list_models(models: ModelsDep) -> list[dict]:
    """The two models, and whether each has loaded (they load on first use)."""
    return models.info()


@router.post("/predictions/image", response_model=PredictionOut, status_code=status.HTTP_201_CREATED,
             responses={413: {"description": "File too large"}, 415: {"description": "Not an image"},
                        503: {"description": "Model files missing on the server"}})
def predict_image(user: UserDep, db: DbDep, models: ModelsDep, settings: SettingsDep,
                  file: Annotated[UploadFile, File(description="Liver ultrasound B-mode image")],
                  patient_label: Annotated[str | None, Form(max_length=120)] = None) -> Prediction:
    """Classify one ultrasound image as HCC or Hemangioma and save the result."""
    limit = int(settings.max_upload_mb * 1024 * 1024)
    data = file.file.read(limit + 1)
    if len(data) > limit:
        raise HTTPException(status.HTTP_413_CONTENT_TOO_LARGE, f"The file is larger than {settings.max_upload_mb:g} MB")
    if not data:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, "The file is empty")
    image = read_image(data)
    try:
        result = models.predict_image(image)
    except ModelUnavailable as exc:
        raise _unavailable(exc)
    ok = result["status"] == "ok"
    row = Prediction(
        user_id=user.id, kind="image", patient_label=_clean_label(patient_label), status=result["status"],
        summary=(f"{result['decision']}, P(HCC) {percent(result['p_hcc'])}" if ok else "Not classified: colored frame"),
        score=result.get("p_hcc"), needs_review=not ok, input_name=(file.filename or "image")[:255],
        input_sha256=hashlib.sha256(data).hexdigest(), result=result,
    )
    db.add(row)
    db.commit()
    db.refresh(row)
    return row


@router.post("/predictions/report", response_model=PredictionOut, status_code=status.HTTP_201_CREATED,
             responses={503: {"description": "Model files missing on the server"}})
def analyze_report(body: ReportRequest, user: UserDep, db: DbDep, models: ModelsDep,
                   settings: SettingsDep) -> Prediction:
    """Read lesion presence and count from report text and save the result."""
    if len(body.text) > settings.max_report_chars:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT,
                            f"The report is longer than {settings.max_report_chars} characters")
    try:
        result = models.analyze_report(body.text)
    except ModelUnavailable as exc:
        raise _unavailable(exc)
    if result["has_lesion"]:
        count = result["lesion_count"]
        summary = f"Lesion present, count {count}" if count is not None else "Lesion present, count unknown"
    else:
        summary = "No liver lesion"
    row = Prediction(
        user_id=user.id, kind="report", patient_label=_clean_label(body.patient_label), status=result["status"],
        summary=summary, score=result.get("presence_score"), needs_review=bool(result["needs_review"]),
        input_text=body.text, result=result,
    )
    db.add(row)
    db.commit()
    db.refresh(row)
    return row


@router.get("/predictions", response_model=PredictionPage)
def list_predictions(user: UserDep, db: DbDep,
                     kind: Literal["image", "report"] | None = None,
                     q: Annotated[str | None, Query(max_length=120, description="Search the patient label")] = None,
                     limit: Annotated[int, Query(ge=1, le=100)] = 20,
                     offset: Annotated[int, Query(ge=0)] = 0) -> PredictionPage:
    """The signed-in user's predictions, newest first."""
    where = [Prediction.user_id == user.id]
    if kind:
        where.append(Prediction.kind == kind)
    if q:
        where.append(Prediction.patient_label.ilike(f"%{q}%"))
    total = db.scalar(select(func.count()).select_from(Prediction).where(*where))
    rows = db.scalars(select(Prediction).where(*where)
                      .order_by(Prediction.created_at.desc(), Prediction.id.desc()).limit(limit).offset(offset)).all()
    return PredictionPage(items=rows, total=total, limit=limit, offset=offset)


def _own(db, user, prediction_id: int) -> Prediction:
    row = db.get(Prediction, prediction_id)
    if row is None or row.user_id != user.id:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Prediction not found")
    return row


@router.get("/predictions/{prediction_id}", response_model=PredictionOut)
def get_prediction(prediction_id: int, user: UserDep, db: DbDep) -> Prediction:
    return _own(db, user, prediction_id)


@router.delete("/predictions/{prediction_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_prediction(prediction_id: int, user: UserDep, db: DbDep) -> Response:
    db.delete(_own(db, user, prediction_id))
    db.commit()
    return Response(status_code=status.HTTP_204_NO_CONTENT)
