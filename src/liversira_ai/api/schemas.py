"""Request and response bodies of the API."""

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, EmailStr, Field, field_validator

from liversira_ai.api.security import MAX_PASSWORD_BYTES


class RegisterRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    email: EmailStr
    full_name: str = Field(..., min_length=1, max_length=120)
    password: str = Field(..., min_length=8, description="At least 8 characters, with a letter and a digit")

    @field_validator("full_name")
    @classmethod
    def strip_name(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("full name is empty")
        return value

    @field_validator("password")
    @classmethod
    def strong_enough(cls, value: str) -> str:
        if len(value.encode("utf-8")) > MAX_PASSWORD_BYTES:
            raise ValueError(f"password is longer than {MAX_PASSWORD_BYTES} bytes")
        if not any(c.isalpha() for c in value) or not any(c.isdigit() for c in value):
            raise ValueError("password needs at least one letter and one digit")
        return value


class LoginRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    email: EmailStr
    password: str = Field(..., min_length=1)


class UserOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    email: str
    full_name: str
    created_at: datetime


class TokenOut(BaseModel):
    access_token: str
    token_type: Literal["bearer"] = "bearer"
    expires_in: int = Field(..., description="Seconds until the token expires")
    user: UserOut


class ReportRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    text: str = Field(..., min_length=1, description="The radiology report text (plain text)")
    patient_label: str | None = Field(default=None, max_length=120, description="Optional label, e.g. 'Case 12'")

    @field_validator("text")
    @classmethod
    def not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("report text is empty")
        return value


class PredictionSummary(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    kind: Literal["image", "report"]
    patient_label: str | None
    status: str
    summary: str
    score: float | None
    needs_review: bool
    input_name: str | None
    created_at: datetime


class PredictionOut(PredictionSummary):
    input_text: str | None
    result: dict[str, Any]


class PredictionPage(BaseModel):
    items: list[PredictionSummary]
    total: int
    limit: int
    offset: int


class ModelInfo(BaseModel):
    name: str
    task: str
    input: str
    loaded: bool
    available: bool
    detail: str | None = None


class ErrorOut(BaseModel):
    detail: Any
