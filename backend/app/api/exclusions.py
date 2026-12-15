# Import the tools for routes and for rules that run before a route.
from fastapi import APIRouter, Depends

# Import the quality engineer role and the rule that checks it.
from app.api.auth import QUALITY_ENGINEER, require_quality_engineer
# Import the helpers that record who did what in the audit trail.
from app.audit import Actor, audit
# Import the helper that builds the meta information.
from app.meta import build_meta
# Import the shapes of the exclusion and correction requests and answers.
from app.models.exclusions import BulkExclusionIn, BulkExclusionOut, CorrectionIn, CorrectionOut, ExclusionIn, ExclusionListItem, ExclusionOut
# Import the answer wrapper.
from app.models.schemas import Envelope
# Import the lists of error answers for the documentation.
from app.responses import AUTH_RESPONSES, ERROR_RESPONSES
# Import the corrections service.
from app.services import corrections as corr_svc
# Import the exclusions service.
from app.services import exclusions as svc

# Create the router for the measurement addresses.
router = APIRouter(prefix="/api/v1/measurements", tags=["exclusions"], responses={**ERROR_RESPONSES, **AUTH_RESPONSES})
# Create the router for the parameter addresses.
param_router = APIRouter(prefix="/api/v1/parameters", tags=["exclusions"], responses=ERROR_RESPONSES)


# Make a PATCH route that excludes or includes one reading.
@router.patch("/{measurement_id}/exclusion", response_model=Envelope[ExclusionOut])
# Define the function that changes the exclusion; it receives the reading and the new state.
async def patch_exclusion(measurement_id: int, body: ExclusionIn,
                          # It also needs a user with the quality engineer role.
                          user: str = Depends(require_quality_engineer)) -> Envelope[ExclusionOut]:
    # A description of what the route does and who may use it.
    """Exclude (or re-include) one reading with a reason code and a reason of at least 10 characters; role quality_engineer (X-User, X-Role).
    400 REASON_REQUIRED; 409 EXCLUSION_LIMIT_EXCEEDED when more than 10 % of the baseline would be excluded. The point's signals are withdrawn."""
    # Ask the service to change the exclusion.
    out = await svc.set_measurement_exclusion(measurement_id, body.is_excluded, body.reason, user, body.code, body.event_id)
    # Build a short summary of the change for the audit trail.
    entry = {"is_excluded": body.is_excluded, "code": body.code, "reason": body.reason.strip(), "event_id": body.event_id, "signals_withdrawn": out.data["signals_withdrawn"]}
    # Write the audit trail entry, saying if the reading was excluded or put back.
    await audit(Actor(user, QUALITY_ENGINEER), "EXCLUSION_SET" if body.is_excluded else "EXCLUSION_CLEAR", "MEASUREMENT", measurement_id, entry, out.query_id)
    # Return the result, the audit information and the meta information.
    return Envelope(data=ExclusionOut(**out.data, audit={"action": "EXCLUSION_SET" if body.is_excluded else "EXCLUSION_CLEAR", "actor": user, **entry}), meta=build_meta(out.query_id))


# Make a POST route that excludes several readings at once and answers with status 201.
@router.post("/exclusions/bulk", response_model=Envelope[BulkExclusionOut], status_code=201)
# Define the function that excludes several readings; it needs a quality engineer.
async def post_bulk_exclusion(body: BulkExclusionIn, user: str = Depends(require_quality_engineer)) -> Envelope[BulkExclusionOut]:
    # A description of the rules for a bulk exclusion.
    """Exclude several readings at once for one reason. A bulk exclusion must be linked to a recorded FACT_EVENT (event_id; 400 otherwise), uses the same reason code allow-list
    and reason rules as a single exclusion, and writes one audit entry. Role quality_engineer."""
    # Ask the service to exclude the readings.
    out = await svc.bulk_exclude(body.measurement_ids, body.code, body.reason, body.event_id, user)
    # Write one audit trail entry for the bulk exclusion.
    await audit(Actor(user, QUALITY_ENGINEER), "EXCLUSION_BULK_SET", "EVENT", body.event_id,
                # Include the readings, the code, the reason and the event.
                {"measurement_ids": out.data["measurement_ids"], "code": body.code, "reason": body.reason.strip(), "event_id": body.event_id}, out.query_id)
    # Return the result and the meta information.
    return Envelope(data=BulkExclusionOut(**out.data), meta=build_meta(out.query_id))


# Make a POST route that corrects one reading and answers with status 201.
@router.post("/{measurement_id}/correction", response_model=Envelope[CorrectionOut], status_code=201)
# Define the function that corrects a reading; it needs a quality engineer.
async def post_correction(measurement_id: int, body: CorrectionIn, user: str = Depends(require_quality_engineer)) -> Envelope[CorrectionOut]:
    # A description of the correction: the new value is stored beside the original.
    """Correct a data-entry error: the new value is stored beside the original (the reading is never edited) and read from then on; the original and the new value go to the
    audit table. Role quality_engineer; 400 REASON_REQUIRED (reason of at least 10 characters); 404 for an unknown reading."""
    # Ask the service to correct the reading.
    out = await corr_svc.correct_measurement(measurement_id, body.value, body.reason, user)
    # Build a short summary of the change for the audit trail.
    entry = {"original_value": out.data["original_value"], "new_value": out.data["value"], "reason": out.data["reason"]}
    # Write the audit trail entry.
    await audit(Actor(user, QUALITY_ENGINEER), "MEASUREMENT_CORRECTED", "MEASUREMENT", measurement_id, entry, out.query_id)
    # Return the result, the audit information and the meta information.
    return Envelope(data=CorrectionOut(**out.data, audit={"action": "MEASUREMENT_CORRECTED", "actor": user, **entry}), meta=build_meta(out.query_id))


# Make a GET route that lists the excluded readings of a parameter.
@param_router.get("/{param_id}/exclusions", response_model=Envelope[list[ExclusionListItem]])
# Define the function that lists them.
async def get_exclusions(param_id: int) -> Envelope[list[ExclusionListItem]]:
    # A description of what the list holds.
    """Every excluded reading of the parameter with its code, reason, who and when."""
    # Ask the service for the list.
    out = await svc.list_exclusions(param_id)
    # Return the list and the meta information.
    return Envelope(data=[ExclusionListItem(**r) for r in out.data], meta=build_meta(out.query_id))
