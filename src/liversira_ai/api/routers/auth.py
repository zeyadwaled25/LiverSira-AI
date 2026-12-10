"""Sign up, sign in and the current user."""

from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.security import OAuth2PasswordRequestForm
from sqlalchemy import func, select

from liversira_ai.api.deps import DbDep, SettingsDep, UserDep
from liversira_ai.api.models import User
from liversira_ai.api.schemas import LoginRequest, RegisterRequest, TokenOut, UserOut
from liversira_ai.api.security import create_token, hash_password, verify_password

router = APIRouter(prefix="/api/auth", tags=["auth"])

# Checked against when the e-mail is unknown, so both failures take the same time.
_DUMMY_HASH = hash_password("not-a-real-password-1")


def _token(user: User, settings) -> TokenOut:
    token, seconds = create_token(user.id, settings.jwt_secret, settings.token_minutes, settings.jwt_algorithm)
    return TokenOut(access_token=token, expires_in=seconds, user=UserOut.model_validate(user))


def _authenticate(db, email: str, password: str) -> User:
    user = db.scalar(select(User).where(func.lower(User.email) == email.lower()))
    ok = verify_password(password, user.password_hash if user else _DUMMY_HASH)
    if user is None or not ok:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Wrong e-mail or password")
    return user


@router.post("/register", response_model=TokenOut, status_code=status.HTTP_201_CREATED,
             responses={409: {"description": "E-mail already registered"}})
def register(body: RegisterRequest, db: DbDep, settings: SettingsDep) -> TokenOut:
    """Create an account and sign in."""
    email = body.email.lower()
    if db.scalar(select(User).where(func.lower(User.email) == email)):
        raise HTTPException(status.HTTP_409_CONFLICT, "An account with this e-mail already exists")
    user = User(email=email, full_name=body.full_name, password_hash=hash_password(body.password))
    db.add(user)
    db.commit()
    db.refresh(user)
    return _token(user, settings)


@router.post("/login", response_model=TokenOut, responses={401: {"description": "Wrong e-mail or password"}})
def login(body: LoginRequest, db: DbDep, settings: SettingsDep) -> TokenOut:
    """Sign in with e-mail and password (JSON). Send the token as ``Authorization: Bearer <token>``."""
    return _token(_authenticate(db, body.email, body.password), settings)


@router.post("/token", response_model=TokenOut, include_in_schema=True)
def token(form: Annotated[OAuth2PasswordRequestForm, Depends()], db: DbDep, settings: SettingsDep) -> TokenOut:
    """The same sign-in as a form (``username`` = e-mail), used by the Authorize button of /docs."""
    return _token(_authenticate(db, form.username, form.password), settings)


@router.get("/me", response_model=UserOut)
def me(user: UserDep) -> User:
    return user
