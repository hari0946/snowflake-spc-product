from datetime import datetime

from app.db import repo
from app.errors import InvalidInput, ReasonRequired
from app.services.charts import Outcome

MAX_TYPE_LENGTH = 50
MAX_REASON_LENGTH = 500


async def record_event(machine_id: str, event_type: str, started_at: datetime, ended_at: datetime | None, reason: str, user: str) -> Outcome:
    """Insert one FACT_EVENT row. The event type and reason may not hold control characters; the reason needs at least 10 characters."""
    machine_id, event_type, reason = machine_id.strip(), event_type.strip(), (reason or "").strip()
    if not machine_id:
        raise InvalidInput("machine_id is required")
    if not event_type or len(event_type) > MAX_TYPE_LENGTH:
        raise InvalidInput(f"event_type is required and at most {MAX_TYPE_LENGTH} characters")
    from app import appconfig
    if event_type.upper() not in appconfig.get_event_types():
        class EventTypeNotAllowed(InvalidInput):
            code = "EVENT_TYPE_NOT_ALLOWED"
        raise EventTypeNotAllowed(f"event_type {event_type[:30]!r} is not in the allow-list {appconfig.get_event_types()}")
    event_type = event_type.upper()
    if len(reason) < 10:
        raise ReasonRequired("A reason of at least 10 characters is required to record an event")
    if len(reason) > MAX_REASON_LENGTH:
        raise InvalidInput(f"the reason may not be longer than {MAX_REASON_LENGTH} characters")
    for name, text in (("machine_id", machine_id), ("event_type", event_type), ("reason", reason)):
        if any(ord(c) < 32 or ord(c) == 127 for c in text):
            raise InvalidInput(f"{name} may not contain control characters")
    if ended_at is not None and ended_at < started_at:
        raise InvalidInput("ended_at may not be before started_at")
    res = await repo.insert_event(machine_id, event_type, started_at, ended_at, reason)
    return Outcome({"event_id": int(res.row["EVENT_ID"]), "machine_id": machine_id, "event_type": event_type, "started_at": started_at,
                    "ended_at": ended_at, "reason": reason, "recorded_by": user}, res.query_id)
