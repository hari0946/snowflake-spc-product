from fastapi import APIRouter, Depends

from app.api.auth import QUALITY_ENGINEER, require_quality_engineer
from app.audit import Actor, audit
from app.meta import build_meta
from app.models.exclusions import ExclusionIn, ExclusionListItem, ExclusionOut
from app.models.schemas import Envelope
from app.responses import AUTH_RESPONSES, ERROR_RESPONSES
from app.services import exclusions as svc

router = APIRouter(prefix="/api/v1/measurements", tags=["exclusions"], responses={**ERROR_RESPONSES, **AUTH_RESPONSES})
param_router = APIRouter(prefix="/api/v1/parameters", tags=["exclusions"], responses=ERROR_RESPONSES)


@router.patch("/{measurement_id}/exclusion", response_model=Envelope[ExclusionOut])
async def patch_exclusion(measurement_id: int, body: ExclusionIn,
                          user: str = Depends(require_quality_engineer)) -> Envelope[ExclusionOut]:
    """Exclude (or re-include) one reading with a reason code and a reason of at least 10 characters; role quality_engineer (X-User, X-Role).
    400 REASON_REQUIRED; 409 EXCLUSION_LIMIT_EXCEEDED when more than 10 % of the baseline would be excluded. The point's signals are withdrawn."""
    out = await svc.set_measurement_exclusion(measurement_id, body.is_excluded, body.reason, user, body.code, body.event_id)
    entry = {"is_excluded": body.is_excluded, "code": body.code, "reason": body.reason.strip(), "event_id": body.event_id, "signals_withdrawn": out.data["signals_withdrawn"]}
    await audit(Actor(user, QUALITY_ENGINEER), "EXCLUSION_SET" if body.is_excluded else "EXCLUSION_CLEAR", "MEASUREMENT", measurement_id, entry, out.query_id)
    return Envelope(data=ExclusionOut(**out.data, audit={"action": "EXCLUSION_SET" if body.is_excluded else "EXCLUSION_CLEAR", "actor": user, **entry}), meta=build_meta(out.query_id))


@param_router.get("/{param_id}/exclusions", response_model=Envelope[list[ExclusionListItem]])
async def get_exclusions(param_id: int) -> Envelope[list[ExclusionListItem]]:
    """Every excluded reading of the parameter with its code, reason, who and when."""
    out = await svc.list_exclusions(param_id)
    return Envelope(data=[ExclusionListItem(**r) for r in out.data], meta=build_meta(out.query_id))
