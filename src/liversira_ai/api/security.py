"""Password hashing (bcrypt) and access tokens (JWT, HS256)."""

from datetime import datetime, timedelta, timezone

import bcrypt
import jwt

# bcrypt reads at most 72 bytes; longer passwords are refused at sign-up rather than cut silently.
MAX_PASSWORD_BYTES = 72


def hash_password(password: str) -> str:
    return bcrypt.hashpw(password.encode("utf-8"), bcrypt.gensalt()).decode("ascii")


def verify_password(password: str, password_hash: str) -> bool:
    try:
        return bcrypt.checkpw(password.encode("utf-8"), password_hash.encode("ascii"))
    except ValueError:
        return False


def create_token(user_id: int, secret: str, minutes: int, algorithm: str = "HS256") -> tuple[str, int]:
    """A signed token for ``user_id`` and its lifetime in seconds."""
    now = datetime.now(timezone.utc)
    payload = {"sub": str(user_id), "iat": now, "exp": now + timedelta(minutes=minutes)}
    return jwt.encode(payload, secret, algorithm=algorithm), minutes * 60


def read_token(token: str, secret: str, algorithm: str = "HS256") -> int | None:
    """The user id in a valid, unexpired token, else None."""
    try:
        payload = jwt.decode(token, secret, algorithms=[algorithm], options={"require": ["sub", "exp"]})
        return int(payload["sub"])
    except (jwt.PyJWTError, ValueError, KeyError):
        return None
