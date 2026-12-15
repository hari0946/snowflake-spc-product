# A note at the top: these routes create an account, log in, log out and say who is logged in; they are the only routes open to people who are not logged in.
"""Create account, log in, log out, who am I. The only routes a person without a login may call."""
# Import the tools for routes, requests and responses.
from fastapi import APIRouter, Request, Response

# Import the login session helpers, under the name sess.
from app import auth_session as sess
# Import the helpers that record who did what in the audit trail.
from app.audit import Actor, audit
# Import the database helper functions.
from app.db import repo
# Import the errors that can be raised.
from app.errors import InvalidInput, PreconditionFailed, TooManyAttempts, Unauthenticated
# Import the helper that builds the meta information.
from app.meta import build_meta
# Import the shapes of the account requests and answers.
from app.models.accounts import AccountOut, LoginIn, LogoutOut, RegisterIn
# Import the answer wrapper.
from app.models.schemas import Envelope
# Import the list of error answers for the documentation.
from app.responses import ERROR_RESPONSES

# Create the router for the account addresses.
router = APIRouter(prefix="/api/v1/auth", tags=["accounts"], responses=ERROR_RESPONSES)


# Define the helper that sets the login cookie.
def _set_cookie(request: Request, response: Response, token: str, remember: bool) -> None:
    # Use a secure cookie when the page is served over https.
    secure = request.url.scheme == "https" or request.headers.get("x-forwarded-proto", "") == "https"
    # Set the cookie so scripts cannot read it and other sites cannot send it.
    response.set_cookie(sess.COOKIE, token, httponly=True, samesite="strict", secure=secure, path="/",
                        # Keep it for the chosen number of days, or only until the browser closes.
                        max_age=sess.REMEMBER_DAYS * 86400 if remember else None)          # no max-age: the browser forgets it when it closes


# Define the helper that opens a login session.
async def _open(request: Request, response: Response, email: str, remember: bool) -> None:
    # Make a new random token and read the current time.
    token, now = sess.new_token(), sess.now_utc()
    # Save the session in the database, with only a scrambled form of the token.
    await repo.create_session(sess.token_hash(token), email, now, sess.expiry(remember, now))
    # Send the token to the browser as a cookie.
    _set_cookie(request, response, token, remember)


# Make a POST route that creates an account and answers with status 201.
@router.post("/register", response_model=Envelope[AccountOut], status_code=201)
# Define the function that creates an account.
async def register(body: RegisterIn, request: Request, response: Response) -> Envelope[AccountOut]:
    # A description of what the route does.
    """Create an account and log in. Everyone with an account may do everything (the owner's decision)."""
    # Clean the email and the name.
    email, name = sess.normal_email(body.email), body.name.strip()
    # If the email is not valid, do the next line.
    if not sess.valid_email(email):
        # Raise an error asking for a proper email address.
        raise InvalidInput("Enter an email address like name@company.com.")
    # If the name is empty, do the next line.
    if not name:
        # Raise an error asking for the name.
        raise InvalidInput("Enter your full name.")
    # If the password is too short, do the next line.
    if len(body.password) < sess.MIN_PASSWORD:
        # Raise an error giving the shortest length.
        raise InvalidInput(f"Use at least {sess.MIN_PASSWORD} characters for the password.")
    # Save the account with a scrambled password.
    made = await repo.create_account(email, name, sess.hash_password(body.password), sess.now_utc())
    # If the account was not saved because it exists, do the next line.
    if not made:
        # Raise an error saying the account exists already.
        raise PreconditionFailed("ACCOUNT_EXISTS", "An account with this email exists already. Log in instead.")
    # Log the new account in.
    await _open(request, response, email, body.remember)
    # Write an audit trail entry for the new account.
    await audit(Actor(email, "account"), "ACCOUNT_CREATED", "ACCOUNT", email, {"name": name}, None)
    # Return the email and name.
    return Envelope(data=AccountOut(email=email, name=name), meta=build_meta("account"))


# Make a POST route that logs in.
@router.post("/login", response_model=Envelope[AccountOut])
# Define the function that logs in.
async def login(body: LoginIn, request: Request, response: Response) -> Envelope[AccountOut]:
    # Clean the email.
    email = sess.normal_email(body.email)
    # If this email has had too many wrong passwords, do the next line.
    if sess.locked(email):
        # Raise an error asking the person to wait 15 minutes.
        raise TooManyAttempts("Too many wrong passwords for this email. Wait 15 minutes, then try again.")
    # Look up the account in the database.
    row = (await repo.fetch_account(email)).row
    # If the password does not match, do the next lines.
    if not sess.verify_password(body.password, None if row is None else row["PASSWORD_HASH"]):
        # Remember the failed attempt.
        sess.note_failure(email)
        # Raise an error saying the email or password is not right.
        raise Unauthenticated("The email or the password is not right.")
    # Forget the failed attempts.
    sess.clear_failures(email)
    # Log the account in.
    await _open(request, response, email, body.remember)
    # Write an audit trail entry for the login.
    await audit(Actor(email, "account"), "LOGIN", "ACCOUNT", email, None, None)
    # Return the email and name.
    return Envelope(data=AccountOut(email=email, name=str(row["FULL_NAME"])), meta=build_meta("account"))


# Make a GET route that says who is logged in.
@router.get("/me", response_model=Envelope[AccountOut])
# Define the function that answers.
async def me(request: Request) -> Envelope[AccountOut]:
    # A description of what the route does.
    """Who is logged in here. 401 when nobody is (the page then shows the log in screen)."""
    # Find the user from the cookie, or a placeholder user when login is off.
    user = await sess.user_of_token(request.cookies.get(sess.COOKIE)) if sess.auth_enabled() else sess.User("login is off", "Login is switched off")
    # If nobody is logged in, do the next line.
    if user is None:
        # Raise an error asking the person to log in.
        raise Unauthenticated("Log in first.")
    # Return the email and name.
    return Envelope(data=AccountOut(email=user.email, name=user.name), meta=build_meta("account"))


# Make a POST route that logs out.
@router.post("/logout", response_model=Envelope[LogoutOut])
# Define the function that logs out.
async def logout(request: Request, response: Response) -> Envelope[LogoutOut]:
    # A description of what the route does.
    """End this login. Safe to call twice."""
    # Read the token from the cookie.
    token = request.cookies.get(sess.COOKIE)
    # Find the user of that token, if any.
    user = await sess.user_of_token(token) if token else None
    # If there is a token, do the next lines.
    if token:
        # Delete the session from the database.
        await repo.delete_session(sess.token_hash(token))
        # Forget the token in memory.
        sess.forget(token)
    # Remove the cookie from the browser.
    response.delete_cookie(sess.COOKIE, path="/")
    # If there was a user, do the next line.
    if user is not None:
        # Write an audit trail entry for the logout.
        await audit(Actor(user.email, "account"), "LOGOUT", "ACCOUNT", user.email, None, None)
    # Return that the person was logged out.
    return Envelope(data=LogoutOut(logged_out=True), meta=build_meta("account"))
