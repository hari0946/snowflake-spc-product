"""Create account, log in, log out, who am I. The only routes a person without a login may call."""
from fastapi import APIRouter, Request, Response

from app import auth_session as sess
from app.audit import Actor, audit
from app.db import repo
from app.errors import InvalidInput, PreconditionFailed, TooManyAttempts, Unauthenticated
from app.meta import build_meta
from app.models.accounts import AccountOut, LoginIn, LogoutOut, RegisterIn
from app.models.schemas import Envelope
from app.responses import ERROR_RESPONSES

router = APIRouter(prefix="/api/v1/auth", tags=["accounts"], responses=ERROR_RESPONSES)


def _set_cookie(request: Request, response: Response, token: str, remember: bool) -> None:
    secure = request.url.scheme == "https" or request.headers.get("x-forwarded-proto", "") == "https"
    response.set_cookie(sess.COOKIE, token, httponly=True, samesite="strict", secure=secure, path="/",
                        max_age=sess.REMEMBER_DAYS * 86400 if remember else None)          # no max-age: the browser forgets it when it closes


async def _open(request: Request, response: Response, email: str, remember: bool) -> None:
    token, now = sess.new_token(), sess.now_utc()
    await repo.create_session(sess.token_hash(token), email, now, sess.expiry(remember, now))
    _set_cookie(request, response, token, remember)


@router.post("/register", response_model=Envelope[AccountOut], status_code=201)
async def register(body: RegisterIn, request: Request, response: Response) -> Envelope[AccountOut]:
    """Create an account and log in. Everyone with an account may do everything (the owner's decision)."""
    email, name = sess.normal_email(body.email), body.name.strip()
    if not sess.valid_email(email):
        raise InvalidInput("Enter an email address like name@company.com.")
    if not name:
        raise InvalidInput("Enter your full name.")
    if len(body.password) < sess.MIN_PASSWORD:
        raise InvalidInput(f"Use at least {sess.MIN_PASSWORD} characters for the password.")
    made = await repo.create_account(email, name, sess.hash_password(body.password), sess.now_utc())
    if not made:
        raise PreconditionFailed("ACCOUNT_EXISTS", "An account with this email exists already. Log in instead.")
    await _open(request, response, email, body.remember)
    await audit(Actor(email, "account"), "ACCOUNT_CREATED", "ACCOUNT", email, {"name": name}, None)
    return Envelope(data=AccountOut(email=email, name=name), meta=build_meta("account"))


@router.post("/login", response_model=Envelope[AccountOut])
async def login(body: LoginIn, request: Request, response: Response) -> Envelope[AccountOut]:
    email = sess.normal_email(body.email)
    if sess.locked(email):
        raise TooManyAttempts("Too many wrong passwords for this email. Wait 15 minutes, then try again.")
    row = (await repo.fetch_account(email)).row
    if not sess.verify_password(body.password, None if row is None else row["PASSWORD_HASH"]):
        sess.note_failure(email)
        raise Unauthenticated("The email or the password is not right.")
    sess.clear_failures(email)
    await _open(request, response, email, body.remember)
    await audit(Actor(email, "account"), "LOGIN", "ACCOUNT", email, None, None)
    return Envelope(data=AccountOut(email=email, name=str(row["FULL_NAME"])), meta=build_meta("account"))


@router.get("/me", response_model=Envelope[AccountOut])
async def me(request: Request) -> Envelope[AccountOut]:
    """Who is logged in here. 401 when nobody is (the page then shows the log in screen)."""
    user = await sess.user_of_token(request.cookies.get(sess.COOKIE)) if sess.auth_enabled() else sess.User("login is off", "Login is switched off")
    if user is None:
        raise Unauthenticated("Log in first.")
    return Envelope(data=AccountOut(email=user.email, name=user.name), meta=build_meta("account"))


@router.post("/logout", response_model=Envelope[LogoutOut])
async def logout(request: Request, response: Response) -> Envelope[LogoutOut]:
    """End this login. Safe to call twice."""
    token = request.cookies.get(sess.COOKIE)
    user = await sess.user_of_token(token) if token else None
    if token:
        await repo.delete_session(sess.token_hash(token))
        sess.forget(token)
    response.delete_cookie(sess.COOKIE, path="/")
    if user is not None:
        await audit(Actor(user.email, "account"), "LOGOUT", "ACCOUNT", user.email, None, None)
    return Envelope(data=LogoutOut(logged_out=True), meta=build_meta("account"))
