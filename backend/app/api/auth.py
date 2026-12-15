# A note at the top: this is a stand-in for real access control, based on two headers that can be faked, so it is not security.
"""Stand-in access control until real authentication (the identity Snowflake provides in SPCS) is defined.
The caller states who they are in two headers; they can be spoofed, so this is NOT security."""
# Import Header, which reads a value from the request headers.
from fastapi import Header

# Import the login session helper.
from app import auth_session
# Import the two errors for "not logged in" and "not allowed".
from app.errors import Forbidden, Unauthenticated

# The name of the quality engineer role.
QUALITY_ENGINEER = "quality_engineer"
# The role given to every person who has an account.
SIGNED_IN_ROLE = "quality_manager"                # everyone with an account may do everything: the owner's decision


# Define the function that finds out who is logged in.
def signed_in() -> str | None:
    # A description of what it returns.
    """The email of the account behind the request when login is on; the role headers below then count for nothing. None when login is off (the tests)."""
    # If logins are off, do the next line.
    if not auth_session.auth_enabled():
        # Return nothing.
        return None
    # Find the user of this request.
    user = auth_session.current_user.get()
    # If there is no user, do the next line.
    if user is None:
        # Raise an error asking the person to log in.
        raise Unauthenticated("Log in first.")
    # Return the email of the user.
    return user.email


# Define the rule that requires a quality engineer.
def require_quality_engineer(
    # The header that says who is acting.
    x_user: str | None = Header(default=None, description="who is acting (stored as EXCLUDED_BY)"),
    # The header that gives the role.
    x_role: str | None = Header(default=None, description="must be quality_engineer"),
# The rule returns the user name.
) -> str:
    # A description of the errors it can raise.
    """Returns the user name. Missing header -> 401 UNAUTHENTICATED; another role -> 403 FORBIDDEN."""
    # If a user is logged in, return that account.
    if (who := signed_in()) is not None:
        # Return it.
        return who
    # If a header is missing or empty, do the next line.
    if not x_user or not x_user.strip() or not x_role or not x_role.strip():
        # Raise an error saying the headers are needed.
        raise Unauthenticated("The X-User and X-Role headers are required")
    # If the role is not quality engineer, do the next line.
    if x_role.strip() != QUALITY_ENGINEER:
        # Raise an error saying the role is not allowed.
        raise Forbidden(f"Role {x_role.strip()!r} may not do this; the role {QUALITY_ENGINEER!r} is required")
    # Return the user name.
    return x_user.strip()


# The name of the operator role.
OPERATOR = "operator"
# The roles that may act as an operator or above.
ROLES_FROM_OPERATOR = (OPERATOR, QUALITY_ENGINEER)


# Define the rule that requires an operator or above.
def require_operator_or_above(x_user: str | None = Header(default=None), x_role: str | None = Header(default=None)) -> tuple[str, str]:
    # A description of what it returns.
    """(user, role) for a role operator or above (operator, quality_engineer). Missing header -> 401, another role -> 403."""
    # If a user is logged in, do the next line.
    if (who := signed_in()) is not None:
        # Return that account with its role.
        return who, SIGNED_IN_ROLE
    # If a header is missing or empty, do the next line.
    if not x_user or not x_user.strip() or not x_role or not x_role.strip():
        # Raise an error saying the headers are needed.
        raise Unauthenticated("The X-User and X-Role headers are required")
    # If the role is not in the allowed list, do the next line.
    if x_role.strip() not in ROLES_FROM_OPERATOR:
        # Raise an error saying the role is not allowed.
        raise Forbidden(f"Role {x_role.strip()!r} may not do this; one of {list(ROLES_FROM_OPERATOR)} is required")
    # Return the user name and the role.
    return x_user.strip(), x_role.strip()


# The name of the role that may override.
OVERRIDE_ROLE = "quality_manager"


# Define the rule that requires a quality engineer or a quality manager.
def require_qe_or_manager(x_user: str | None = Header(default=None), x_role: str | None = Header(default=None)) -> tuple[str, str]:
    # A description of what it returns.
    """(user, role) for quality_engineer or quality_manager (the role with override rights)."""
    # If a user is logged in, do the next line.
    if (who := signed_in()) is not None:
        # Return that account with its role.
        return who, SIGNED_IN_ROLE
    # If a header is missing or empty, do the next line.
    if not x_user or not x_user.strip() or not x_role or not x_role.strip():
        # Raise an error saying the headers are needed.
        raise Unauthenticated("The X-User and X-Role headers are required")
    # If the role is neither of the two, do the next line.
    if x_role.strip() not in (QUALITY_ENGINEER, OVERRIDE_ROLE):
        # Raise an error saying the role is not allowed.
        raise Forbidden(f"Role {x_role.strip()!r} may not do this; {QUALITY_ENGINEER!r} or {OVERRIDE_ROLE!r} is required")
    # Return the user name and the role.
    return x_user.strip(), x_role.strip()
