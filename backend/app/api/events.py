# Import APIRouter and Depends, the tool for rules that run before a route.
from fastapi import APIRouter, Depends

# Import the quality engineer role and the rule that checks it.
from app.api.auth import QUALITY_ENGINEER, require_quality_engineer
# Import the helpers that record who did what in the audit trail.
from app.audit import Actor, audit
# Import the helper that builds the meta information.
from app.meta import build_meta
# Import the shapes of an event request and an event answer.
from app.models.exclusions import EventIn, EventOut
# Import the answer wrapper and the time helper.
from app.models.schemas import Envelope, to_utc
# Import the lists of error answers for the documentation.
from app.responses import AUTH_RESPONSES, ERROR_RESPONSES
# Import the service that records events.
from app.services import events as svc

# Create a router for the event addresses, with error answers documented.
router = APIRouter(prefix="/api/v1/events", tags=["events"], responses={**ERROR_RESPONSES, **AUTH_RESPONSES})


# Make a POST route that creates an event and answers with status 201.
@router.post("", response_model=Envelope[EventOut], status_code=201)
# Define the function that records an event; it needs a user with the quality engineer role.
async def post_event(body: EventIn, user: str = Depends(require_quality_engineer)) -> Envelope[EventOut]:
    # A description of what the route does and who may use it.
    """Record a FACT_EVENT (a reset, changeover or tool change that restarts EWMA / CUSUM / V-mask charts or splits subgroups and moving ranges). Role
    quality_engineer (X-User, X-Role); a reason of at least 10 characters is required and is audited with the user."""
    # Ask the service to record the event, converting times to UTC without time zone.
    out = await svc.record_event(body.machine_id, body.event_type, to_utc(body.started_at).replace(tzinfo=None),
                                 # Pass the end time (or nothing), the reason and the user.
                                 None if body.ended_at is None else to_utc(body.ended_at).replace(tzinfo=None), body.reason, user)
    # Build a short summary of the event for the audit trail.
    entry = {"event_type": out.data["event_type"], "machine_id": out.data["machine_id"], "reason": out.data["reason"], "started_at": out.data["started_at"].isoformat()}
    # Write the audit trail entry saying who recorded the event.
    await audit(Actor(user, QUALITY_ENGINEER), "EVENT_RECORDED", "EVENT", out.data["event_id"], entry, out.query_id)
    # Return the event, the audit information and the meta information.
    return Envelope(data=EventOut(**out.data, audit={"action": "EVENT_RECORDED", "actor": user, **entry}), meta=build_meta(out.query_id))
