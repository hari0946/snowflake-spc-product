# Start of the file description: it explains how accounts and logins work.
"""Accounts and logins: the identity of the person behind a request.

* A password is saved only as a salted scrypt hash. The login token in the browser's cookie is random; only its SHA-256 is saved.
* Every /api/v1 request except register, login and 'who am I' needs a valid login (AuthMiddleware). Switched off only by APP_CONFIG.AUTH_REQUIRED = false
  (the tests; a deployment must keep it on).
* Everyone with an account may do everything: that is the product owner's decision. The identity is the email of the account, never a header the caller wrote.
"""
# Import contextvars, which keeps a value separate for each request that is running.
import contextvars
# Import hashlib, which makes one-way hashes of text.
import hashlib
# Import hmac, used to compare secret values safely.
import hmac
# Import os, used here to get random bytes from the operating system.
import os
# Import re, used for pattern matching on email addresses.
import re
# Import secrets, which makes safe random tokens.
import secrets
# Import time, used to read the current time.
import time
# Import dataclass, a shortcut for making simple data holder classes.
from dataclasses import dataclass
# Import the date and time types used for session expiry.
from datetime import datetime, timedelta, timezone

# Import the base class for middleware, code that runs on every request.
from starlette.middleware.base import BaseHTTPMiddleware
# Import JSONResponse, used to send the "log in first" answer.
from starlette.responses import JSONResponse

# Import the app settings.
from app import appconfig
# Import the database helper functions.
from app.db import repo

# The name of the cookie that holds the login token in the browser.
COOKIE = "ordyn_session"
# The shortest password allowed.
MIN_PASSWORD = 12                          # the design: "Use at least 12 characters."
# How many hours a normal login lasts.
SESSION_HOURS = 12
# How many days a "remember me" login lasts.
REMEMBER_DAYS = 30
# How many seconds a login lookup is kept in memory before asking the database again.
CACHE_SECONDS = 30                         # a login is looked up in the database at most this often; a logout ends it at once in this process
# Five wrong passwords within 15 minutes lock that email for the rest of the window.
MAX_FAILURES, FAILURE_WINDOW = 5, 15 * 60  # five wrong passwords for one email in 15 minutes lock that email for the rest of the window
# The paths that can be used without being logged in.
PUBLIC = ("/api/v1/auth/login", "/api/v1/auth/register", "/api/v1/auth/me", "/api/v1/auth/logout")      # logging out needs no login: with none it does nothing
# A pattern that checks an email looks like name@site.domain.
EMAIL = re.compile(r"^[^\s@]+@[^\s@]+\.[^\s@]+$")


# Mark the next class as a frozen data class, so its values cannot change after it is made.
@dataclass(frozen=True)
# Define the class that stands for a logged-in person.
class User:
    # The person's email address.
    email: str
    # The person's full name.
    name: str


# A per-request holder for the current user; it starts empty (None).
current_user: contextvars.ContextVar = contextvars.ContextVar("current_user", default=None)
# A memory cache that maps a token hash to the user and the time it was stored.
_cache: dict[str, tuple[User, float]] = {}
# A memory list of failed login times for each email.
_failures: dict[str, list[float]] = {}


# Define a function that says whether logins are required.
def auth_enabled() -> bool:
    # Read the AUTH_REQUIRED setting; it is on unless the settings turn it off.
    return appconfig.get_flag("AUTH_REQUIRED", True)


# Define a function that tidies an email.
def normal_email(email: str) -> str:
    # Remove spaces around the email and make it lower case.
    return email.strip().lower()


# Define a function that checks an email address.
def valid_email(email: str) -> bool:
    # The email is valid if it matches the pattern and is at most 254 characters long.
    return bool(EMAIL.match(email)) and len(email) <= 254


# Define a function that turns a password into a safe stored form.
def hash_password(password: str) -> str:
    # Make 16 random bytes, called the salt, so equal passwords get different hashes.
    salt = os.urandom(16)
    # Run the slow scrypt hash on the password and the salt.
    digest = hashlib.scrypt(password.encode("utf-8"), salt=salt, n=2 ** 14, r=8, p=1, dklen=32)
    # Return the stored text that holds the method, its settings, the salt and the hash.
    return f"scrypt$14$8$1${salt.hex()}${digest.hex()}"


# Define a function that checks a password against the stored hash.
def verify_password(password: str, stored: str | None) -> bool:
    # Description text: it always spends the same time, even for unknown accounts, so timing does not reveal which emails exist.
    """Always spends the time of one hash, also for an unknown account, so that the answer time does not tell which emails have an account."""
    # Start a block that catches broken stored values.
    try:
        # Split the stored text into its parts.
        kind, log_n, r, p, salt, digest = (stored or "").split("$")
        # If the hash method is not scrypt, do the next line.
        if kind != "scrypt":
            # Raise an error to jump to the error handling below.
            raise ValueError
        # Hash the typed password with the same settings and salt as the stored one.
        want = hashlib.scrypt(password.encode("utf-8"), salt=bytes.fromhex(salt), n=2 ** int(log_n), r=int(r), p=int(p), dklen=len(digest) // 2)
        # Compare the two hashes in a safe way and return the result.
        return hmac.compare_digest(want, bytes.fromhex(digest))
    # If the stored text was missing or broken, catch that error.
    except (ValueError, TypeError):
        # Do a dummy hash anyway so the time taken looks the same.
        hashlib.scrypt(password.encode("utf-8"), salt=b"\0" * 16, n=2 ** 14, r=8, p=1, dklen=32)
        # Return False because the password did not match.
        return False


# Define a function that makes a new login token.
def new_token() -> str:
    # Return a random token that is safe to put in a URL.
    return secrets.token_urlsafe(32)


# Define a function that hashes a token.
def token_hash(token: str) -> str:
    # Return the SHA-256 hash of the token as text; only this hash is saved in the database.
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


# Define a function that says whether an email is locked out.
def locked(email: str) -> bool:
    # Read the current time.
    now = time.time()
    # Keep only the failures that are still inside the 15 minute window.
    recent = [t for t in _failures.get(email, []) if now - t < FAILURE_WINDOW]
    # Save the shortened list back for this email.
    _failures[email] = recent
    # Return True if there are five or more recent failures.
    return len(recent) >= MAX_FAILURES


# Define a function that remembers a failed login.
def note_failure(email: str) -> None:
    # Add the current time to this email's list of failures.
    _failures.setdefault(email, []).append(time.time())


# Define a function that forgets the failures for an email.
def clear_failures(email: str) -> None:
    # Remove this email's failure list (nothing happens if it is not there).
    _failures.pop(email, None)


# Define a function that works out when a login ends.
def expiry(remember: bool, now: datetime) -> datetime:
    # Return the current time plus 30 days if remember is on, otherwise plus 12 hours.
    return now + (timedelta(days=REMEMBER_DAYS) if remember else timedelta(hours=SESSION_HOURS))


# Define a function that returns the current time in UTC.
def now_utc() -> datetime:
    # Get the time in UTC and remove the time zone so it fits the database.
    return datetime.now(timezone.utc).replace(tzinfo=None)


# Define a function that finds the user for a login token; it waits for the database.
async def user_of_token(token: str | None) -> User | None:
    # If there is no token, do the next line.
    if not token:
        # Return nothing, meaning nobody is logged in.
        return None
    # Hash the token to look it up safely.
    h = token_hash(token)
    # Look in the memory cache for this token.
    hit = _cache.get(h)
    # If it was found and is still fresh, do the next line.
    if hit and time.time() - hit[1] < CACHE_SECONDS:
        # Return the cached user.
        return hit[0]
    # Otherwise ask the database for the session row.
    row = (await repo.fetch_session(h, now_utc())).row
    # If the database has no such session, do the next line.
    if row is None:
        # Remove any old cached entry for it.
        _cache.pop(h, None)
        # Return nothing, meaning nobody is logged in.
        return None
    # Build a user object from the email and name in the database row.
    user = User(str(row["EMAIL"]), str(row["FULL_NAME"]))
    # Store the user in the cache with the current time.
    _cache[h] = (user, time.time())
    # Return the user.
    return user


# Define a function that forgets a token after logout.
def forget(token: str | None) -> None:
    # If there is a token, do the next line.
    if token:
        # Remove it from the cache so it stops working at once.
        _cache.pop(token_hash(token), None)


# Define the middleware class that checks every request for a login.
class AuthMiddleware(BaseHTTPMiddleware):
    # Description text: it answers 401 for requests with no valid login and stores the user for the others.
    """Refuses (401) every /api request that has no valid login, and puts the person behind the others into `current_user`. A call that the app makes
    to itself on behalf of a signed-in request (the Statistics page does) already has its user and passes."""

    # Define the method that runs for every request.
    async def dispatch(self, request, call_next):
        # Read the path of the request.
        path = request.url.path
        # If the path is not an API path, is public, logins are off, or a user is already set, do the next line.
        if not path.startswith("/api/") or path in PUBLIC or not auth_enabled() or current_user.get() is not None:
            # Let the request go on to the real route.
            return await call_next(request)
        # Look up the user from the login cookie.
        user = await user_of_token(request.cookies.get(COOKIE))
        # If nobody is found, do the next line.
        if user is None:
            # Answer 401 with the message "Log in first."
            return JSONResponse({"code": "UNAUTHENTICATED", "detail": "Log in first."}, status_code=401)
        # Store the user as the current user for this request and keep the marker to undo it.
        marker = current_user.set(user)
        # Start a block that always cleans up afterwards.
        try:
            # Let the request go on to the real route and return its answer.
            return await call_next(request)
        # Whatever happens, run the next line at the end.
        finally:
            # Clear the current user so it does not leak into another request.
            current_user.reset(marker)
