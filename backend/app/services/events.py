# Import datetime, the type for dates and times.
from datetime import datetime

# Import the database helper functions.
from app.db import repo
# Import the errors that can be raised.
from app.errors import InvalidInput, ReasonRequired
# Import the shape of a service answer.
from app.services.charts import Outcome

# The most characters an event type may have.
MAX_TYPE_LENGTH = 50
# The most characters a reason may have.
MAX_REASON_LENGTH = 500


# Define the function that saves one event.
async def record_event(machine_id: str, event_type: str, started_at: datetime, ended_at: datetime | None, reason: str, user: str) -> Outcome:
    # A description of what it does.
    """Insert one FACT_EVENT row. The event type and reason may not hold control characters; the reason needs at least 10 characters."""
    # Remove extra spaces from the machine, the type and the reason.
    machine_id, event_type, reason = machine_id.strip(), event_type.strip(), (reason or "").strip()
    # If the machine is empty, do the next line.
    if not machine_id:
        # Refuse with an error saying the machine is needed.
        raise InvalidInput("machine_id is required")
    # If the type is empty or too long, do the next line.
    if not event_type or len(event_type) > MAX_TYPE_LENGTH:
        # Refuse with an error about the event type.
        raise InvalidInput(f"event_type is required and at most {MAX_TYPE_LENGTH} characters")
    # Import the app settings here, only when needed.
    from app import appconfig
    # If the type is not on the allowed list, do the next lines.
    if event_type.upper() not in appconfig.get_event_types():
        # Define an error class for a type that is not allowed.
        class EventTypeNotAllowed(InvalidInput):
            # Give it its own error code.
            code = "EVENT_TYPE_NOT_ALLOWED"
        # Refuse with an error that shows the allowed list.
        raise EventTypeNotAllowed(f"event_type {event_type[:30]!r} is not in the allow-list {appconfig.get_event_types()}")
    # Change the type to capital letters.
    event_type = event_type.upper()
    # If the reason is shorter than 10 characters, do the next line.
    if len(reason) < 10:
        # Refuse with an error asking for a longer reason.
        raise ReasonRequired("A reason of at least 10 characters is required to record an event")
    # If the reason is too long, do the next line.
    if len(reason) > MAX_REASON_LENGTH:
        # Refuse with an error saying how long it may be.
        raise InvalidInput(f"the reason may not be longer than {MAX_REASON_LENGTH} characters")
    # Go through the machine, type and reason.
    for name, text in (("machine_id", machine_id), ("event_type", event_type), ("reason", reason)):
        # If a text has a control character, do the next line.
        if any(ord(c) < 32 or ord(c) == 127 for c in text):
            # Refuse with an error naming the field.
            raise InvalidInput(f"{name} may not contain control characters")
    # If the end is before the start, do the next line.
    if ended_at is not None and ended_at < started_at:
        # Refuse with an error about the times.
        raise InvalidInput("ended_at may not be before started_at")
    # Save the event in the database.
    res = await repo.insert_event(machine_id, event_type, started_at, ended_at, reason)
    # Return the event with its id, machine, type and start.
    return Outcome({"event_id": int(res.row["EVENT_ID"]), "machine_id": machine_id, "event_type": event_type, "started_at": started_at,
                    # Add the end, the reason, who recorded it and the query id.
                    "ended_at": ended_at, "reason": reason, "recorded_by": user}, res.query_id)
