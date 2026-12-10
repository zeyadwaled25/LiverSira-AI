"""FastAPI dependencies: settings, database session, models and the signed-in user."""

from collections.abc import Iterator
from typing import Annotated

from fastapi import Depends, HTTPException, Request, status
from fastapi.security import OAuth2PasswordBearer
from sqlalchemy.orm import Session

from liversira_ai.api.config import Settings
from liversira_ai.api.models import User
from liversira_ai.api.security import read_token
from liversira_ai.api.services import Models

oauth2 = OAuth2PasswordBearer(tokenUrl="/api/auth/token", auto_error=False)


def get_settings(request: Request) -> Settings:
    return request.app.state.settings


def get_db(request: Request) -> Iterator[Session]:
    yield from request.app.state.database.session()


def get_models(request: Request) -> Models:
    return request.app.state.models


SettingsDep = Annotated[Settings, Depends(get_settings)]
DbDep = Annotated[Session, Depends(get_db)]
ModelsDep = Annotated[Models, Depends(get_models)]


def current_user(db: DbDep, settings: SettingsDep, token: Annotated[str | None, Depends(oauth2)]) -> User:
    unauthorized = HTTPException(status.HTTP_401_UNAUTHORIZED, "Not signed in or the session has expired",
                                 headers={"WWW-Authenticate": "Bearer"})
    if not token:
        raise unauthorized
    user_id = read_token(token, settings.jwt_secret, settings.jwt_algorithm)
    user = db.get(User, user_id) if user_id is not None else None
    if user is None:
        raise unauthorized
    return user


UserDep = Annotated[User, Depends(current_user)]
