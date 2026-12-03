"""Audit trail: every write route appends one AUDIT_LOG row through repo.insert_audit() after its write succeeded.
The actor comes from the X-User / X-Role headers (the stand-in access control); routes that need no identity record 'anonymous'."""
from dataclasses import dataclass
from typing import Any

from fastapi import Header

from app.db import repo


@dataclass(frozen=True)
class Actor:
    name: str
    role: str


def get_actor(x_user: str | None = Header(default=None, description="who is acting (recorded in the audit log)"),
              x_role: str | None = Header(default=None)) -> Actor:
    from app import auth_session
    if auth_session.auth_enabled() and auth_session.current_user.get() is not None:        # the account behind the request, never a header
        return Actor(auth_session.current_user.get().email, "account")
    return Actor((x_user or "").strip() or "anonymous", (x_role or "").strip() or "none")


async def audit(actor: Actor, action: str, entity_type: str, entity_id: Any, details: dict[str, Any] | None = None, query_id: str | None = None) -> None:
    await repo.insert_audit(actor=actor.name, role=actor.role, action=action, entity_type=entity_type, entity_id=entity_id, details=details, query_id=query_id)
