"""Stand-in access control until real authentication (the identity Snowflake provides in SPCS) is defined.
The caller states who they are in two headers; they can be spoofed, so this is NOT security."""
from fastapi import Header

from app import auth_session
from app.errors import Forbidden, Unauthenticated

QUALITY_ENGINEER = "quality_engineer"
SIGNED_IN_ROLE = "quality_manager"                # everyone with an account may do everything: the owner's decision


def signed_in() -> str | None:
    """The email of the account behind the request when login is on; the role headers below then count for nothing. None when login is off (the tests)."""
    if not auth_session.auth_enabled():
        return None
    user = auth_session.current_user.get()
    if user is None:
        raise Unauthenticated("Log in first.")
    return user.email


def require_quality_engineer(
    x_user: str | None = Header(default=None, description="who is acting (stored as EXCLUDED_BY)"),
    x_role: str | None = Header(default=None, description="must be quality_engineer"),
) -> str:
    """Returns the user name. Missing header -> 401 UNAUTHENTICATED; another role -> 403 FORBIDDEN."""
    if (who := signed_in()) is not None:
        return who
    if not x_user or not x_user.strip() or not x_role or not x_role.strip():
        raise Unauthenticated("The X-User and X-Role headers are required")
    if x_role.strip() != QUALITY_ENGINEER:
        raise Forbidden(f"Role {x_role.strip()!r} may not do this; the role {QUALITY_ENGINEER!r} is required")
    return x_user.strip()


OPERATOR = "operator"
ROLES_FROM_OPERATOR = (OPERATOR, QUALITY_ENGINEER)


def require_operator_or_above(x_user: str | None = Header(default=None), x_role: str | None = Header(default=None)) -> tuple[str, str]:
    """(user, role) for a role operator or above (operator, quality_engineer). Missing header -> 401, another role -> 403."""
    if (who := signed_in()) is not None:
        return who, SIGNED_IN_ROLE
    if not x_user or not x_user.strip() or not x_role or not x_role.strip():
        raise Unauthenticated("The X-User and X-Role headers are required")
    if x_role.strip() not in ROLES_FROM_OPERATOR:
        raise Forbidden(f"Role {x_role.strip()!r} may not do this; one of {list(ROLES_FROM_OPERATOR)} is required")
    return x_user.strip(), x_role.strip()


OVERRIDE_ROLE = "quality_manager"


def require_qe_or_manager(x_user: str | None = Header(default=None), x_role: str | None = Header(default=None)) -> tuple[str, str]:
    """(user, role) for quality_engineer or quality_manager (the role with override rights)."""
    if (who := signed_in()) is not None:
        return who, SIGNED_IN_ROLE
    if not x_user or not x_user.strip() or not x_role or not x_role.strip():
        raise Unauthenticated("The X-User and X-Role headers are required")
    if x_role.strip() not in (QUALITY_ENGINEER, OVERRIDE_ROLE):
        raise Forbidden(f"Role {x_role.strip()!r} may not do this; {QUALITY_ENGINEER!r} or {OVERRIDE_ROLE!r} is required")
    return x_user.strip(), x_role.strip()
