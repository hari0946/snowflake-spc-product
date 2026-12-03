from fastapi import APIRouter, Depends

from app.api.auth import QUALITY_ENGINEER, require_quality_engineer
from app.audit import Actor, audit
from app.meta import build_meta
from app.models.exclusions import BulkExclusionIn, BulkExclusionOut, CorrectionIn, CorrectionOut, ExclusionIn, ExclusionListItem, ExclusionOut
from app.models.schemas import Envelope
from app.responses import AUTH_RESPONSES, ERROR_RESPONSES
from app.services import corrections as corr_svc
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


@router.post("/exclusions/bulk", response_model=Envelope[BulkExclusionOut], status_code=201)
async def post_bulk_exclusion(body: BulkExclusionIn, user: str = Depends(require_quality_engineer)) -> Envelope[BulkExclusionOut]:
    """Exclude several readings at once for one reason. A bulk exclusion must be linked to a recorded FACT_EVENT (event_id; 400 otherwise), uses the same reason code allow-list
    and reason rules as a single exclusion, and writes one audit entry. Role quality_engineer."""
    out = await svc.bulk_exclude(body.measurement_ids, body.code, body.reason, body.event_id, user)
    await audit(Actor(user, QUALITY_ENGINEER), "EXCLUSION_BULK_SET", "EVENT", body.event_id,
                {"measurement_ids": out.data["measurement_ids"], "code": body.code, "reason": body.reason.strip(), "event_id": body.event_id}, out.query_id)
    return Envelope(data=BulkExclusionOut(**out.data), meta=build_meta(out.query_id))


@router.post("/{measurement_id}/correction", response_model=Envelope[CorrectionOut], status_code=201)
async def post_correction(measurement_id: int, body: CorrectionIn, user: str = Depends(require_quality_engineer)) -> Envelope[CorrectionOut]:
    """Correct a data-entry error: the new value is stored beside the original (the reading is never edited) and read from then on; the original and the new value go to the
    audit table. Role quality_engineer; 400 REASON_REQUIRED (reason of at least 10 characters); 404 for an unknown reading."""
    out = await corr_svc.correct_measurement(measurement_id, body.value, body.reason, user)
    entry = {"original_value": out.data["original_value"], "new_value": out.data["value"], "reason": out.data["reason"]}
    await audit(Actor(user, QUALITY_ENGINEER), "MEASUREMENT_CORRECTED", "MEASUREMENT", measurement_id, entry, out.query_id)
    return Envelope(data=CorrectionOut(**out.data, audit={"action": "MEASUREMENT_CORRECTED", "actor": user, **entry}), meta=build_meta(out.query_id))


@param_router.get("/{param_id}/exclusions", response_model=Envelope[list[ExclusionListItem]])
async def get_exclusions(param_id: int) -> Envelope[list[ExclusionListItem]]:
    """Every excluded reading of the parameter with its code, reason, who and when."""
    out = await svc.list_exclusions(param_id)
    return Envelope(data=[ExclusionListItem(**r) for r in out.data], meta=build_meta(out.query_id))
