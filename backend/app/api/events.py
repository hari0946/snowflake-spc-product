from fastapi import APIRouter, Depends

from app.api.auth import QUALITY_ENGINEER, require_quality_engineer
from app.audit import Actor, audit
from app.meta import build_meta
from app.models.exclusions import EventIn, EventOut
from app.models.schemas import Envelope, to_utc
from app.responses import AUTH_RESPONSES, ERROR_RESPONSES
from app.services import events as svc

router = APIRouter(prefix="/api/v1/events", tags=["events"], responses={**ERROR_RESPONSES, **AUTH_RESPONSES})


@router.post("", response_model=Envelope[EventOut], status_code=201)
async def post_event(body: EventIn, user: str = Depends(require_quality_engineer)) -> Envelope[EventOut]:
    """Record a FACT_EVENT (a reset, changeover or tool change that restarts EWMA / CUSUM / V-mask charts or splits subgroups and moving ranges). Role
    quality_engineer (X-User, X-Role); a reason of at least 10 characters is required and is audited with the user."""
    out = await svc.record_event(body.machine_id, body.event_type, to_utc(body.started_at).replace(tzinfo=None),
                                 None if body.ended_at is None else to_utc(body.ended_at).replace(tzinfo=None), body.reason, user)
    entry = {"event_type": out.data["event_type"], "machine_id": out.data["machine_id"], "reason": out.data["reason"], "started_at": out.data["started_at"].isoformat()}
    await audit(Actor(user, QUALITY_ENGINEER), "EVENT_RECORDED", "EVENT", out.data["event_id"], entry, out.query_id)
    return Envelope(data=EventOut(**out.data, audit={"action": "EVENT_RECORDED", "actor": user, **entry}), meta=build_meta(out.query_id))
