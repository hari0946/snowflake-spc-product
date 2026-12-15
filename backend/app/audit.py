# A note at the top of the file about the audit trail: every write route adds one row after it saved its data.
"""Audit trail: every write route appends one AUDIT_LOG row through repo.insert_audit() after its write succeeded.
The actor comes from the X-User / X-Role headers (the stand-in access control); routes that need no identity record 'anonymous'."""
# Import dataclass, a shortcut to make a simple class that holds data.
from dataclasses import dataclass
# Import Any, a type that means "any kind of value".
from typing import Any

# Import Header, which reads a value from the request headers.
from fastapi import Header

# Import the database helper functions.
from app.db import repo


# Make the next class a dataclass that cannot be changed after it is created.
@dataclass(frozen=True)
# Define Actor, the person doing an action.
class Actor:
    # The name of the person.
    name: str
    # The role of the person.
    role: str


# Define the function that finds out who is acting in the current request.
def get_actor(x_user: str | None = Header(default=None, description="who is acting (recorded in the audit log)"),
              # It reads the X-Role header too.
              x_role: str | None = Header(default=None)) -> Actor:
    # Import the login session helper here, only when needed.
    from app import auth_session
    # If logins are on and a user is logged in, use that account, never the headers.
    if auth_session.auth_enabled() and auth_session.current_user.get() is not None:        # the account behind the request, never a header
        # Return the logged-in account as the actor.
        return Actor(auth_session.current_user.get().email, "account")
    # Otherwise return the name and role from the headers, or "anonymous" and "none".
    return Actor((x_user or "").strip() or "anonymous", (x_role or "").strip() or "none")


# Define the function that writes one entry in the audit trail.
async def audit(actor: Actor, action: str, entity_type: str, entity_id: Any, details: dict[str, Any] | None = None, query_id: str | None = None) -> None:
    # Save the entry in the database with who, what, which object and the details.
    await repo.insert_audit(actor=actor.name, role=actor.role, action=action, entity_type=entity_type, entity_id=entity_id, details=details, query_id=query_id)
