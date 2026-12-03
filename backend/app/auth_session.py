"""Accounts and logins: the identity of the person behind a request.

* A password is saved only as a salted scrypt hash. The login token in the browser's cookie is random; only its SHA-256 is saved.
* Every /api/v1 request except register, login and 'who am I' needs a valid login (AuthMiddleware). Switched off only by APP_CONFIG.AUTH_REQUIRED = false
  (the tests; a deployment must keep it on).
* Everyone with an account may do everything: that is the product owner's decision. The identity is the email of the account, never a header the caller wrote.
"""
import contextvars
import hashlib
import hmac
import os
import re
import secrets
import time
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

from starlette.middleware.base import BaseHTTPMiddleware
from starlette.responses import JSONResponse

from app import appconfig
from app.db import repo

COOKIE = "ordyn_session"
MIN_PASSWORD = 12                          # the design: "Use at least 12 characters."
SESSION_HOURS = 12
REMEMBER_DAYS = 30
CACHE_SECONDS = 30                         # a login is looked up in the database at most this often; a logout ends it at once in this process
MAX_FAILURES, FAILURE_WINDOW = 5, 15 * 60  # five wrong passwords for one email in 15 minutes lock that email for the rest of the window
PUBLIC = ("/api/v1/auth/login", "/api/v1/auth/register", "/api/v1/auth/me", "/api/v1/auth/logout")      # logging out needs no login: with none it does nothing
EMAIL = re.compile(r"^[^\s@]+@[^\s@]+\.[^\s@]+$")


@dataclass(frozen=True)
class User:
    email: str
    name: str


current_user: contextvars.ContextVar = contextvars.ContextVar("current_user", default=None)
_cache: dict[str, tuple[User, float]] = {}
_failures: dict[str, list[float]] = {}


def auth_enabled() -> bool:
    return appconfig.get_flag("AUTH_REQUIRED", True)


def normal_email(email: str) -> str:
    return email.strip().lower()


def valid_email(email: str) -> bool:
    return bool(EMAIL.match(email)) and len(email) <= 254


def hash_password(password: str) -> str:
    salt = os.urandom(16)
    digest = hashlib.scrypt(password.encode("utf-8"), salt=salt, n=2 ** 14, r=8, p=1, dklen=32)
    return f"scrypt$14$8$1${salt.hex()}${digest.hex()}"


def verify_password(password: str, stored: str | None) -> bool:
    """Always spends the time of one hash, also for an unknown account, so that the answer time does not tell which emails have an account."""
    try:
        kind, log_n, r, p, salt, digest = (stored or "").split("$")
        if kind != "scrypt":
            raise ValueError
        want = hashlib.scrypt(password.encode("utf-8"), salt=bytes.fromhex(salt), n=2 ** int(log_n), r=int(r), p=int(p), dklen=len(digest) // 2)
        return hmac.compare_digest(want, bytes.fromhex(digest))
    except (ValueError, TypeError):
        hashlib.scrypt(password.encode("utf-8"), salt=b"\0" * 16, n=2 ** 14, r=8, p=1, dklen=32)
        return False


def new_token() -> str:
    return secrets.token_urlsafe(32)


def token_hash(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def locked(email: str) -> bool:
    now = time.time()
    recent = [t for t in _failures.get(email, []) if now - t < FAILURE_WINDOW]
    _failures[email] = recent
    return len(recent) >= MAX_FAILURES


def note_failure(email: str) -> None:
    _failures.setdefault(email, []).append(time.time())


def clear_failures(email: str) -> None:
    _failures.pop(email, None)


def expiry(remember: bool, now: datetime) -> datetime:
    return now + (timedelta(days=REMEMBER_DAYS) if remember else timedelta(hours=SESSION_HOURS))


def now_utc() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


async def user_of_token(token: str | None) -> User | None:
    if not token:
        return None
    h = token_hash(token)
    hit = _cache.get(h)
    if hit and time.time() - hit[1] < CACHE_SECONDS:
        return hit[0]
    row = (await repo.fetch_session(h, now_utc())).row
    if row is None:
        _cache.pop(h, None)
        return None
    user = User(str(row["EMAIL"]), str(row["FULL_NAME"]))
    _cache[h] = (user, time.time())
    return user


def forget(token: str | None) -> None:
    if token:
        _cache.pop(token_hash(token), None)


class AuthMiddleware(BaseHTTPMiddleware):
    """Refuses (401) every /api request that has no valid login, and puts the person behind the others into `current_user`. A call that the app makes
    to itself on behalf of a signed-in request (the Statistics page does) already has its user and passes."""

    async def dispatch(self, request, call_next):
        path = request.url.path
        if not path.startswith("/api/") or path in PUBLIC or not auth_enabled() or current_user.get() is not None:
            return await call_next(request)
        user = await user_of_token(request.cookies.get(COOKIE))
        if user is None:
            return JSONResponse({"code": "UNAUTHENTICATED", "detail": "Log in first."}, status_code=401)
        marker = current_user.set(user)
        try:
            return await call_next(request)
        finally:
            current_user.reset(marker)
