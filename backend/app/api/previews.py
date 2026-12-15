# A note at the top: these routes only read and save nothing; they calculate from records the person types.
"""Read only: SAVES NOTHING. Results from records a person TYPES (inspection counts, machine stops), and the rolled throughput yield from typed step counts.
The preview routes run the existing route inside the server while the typed records stand in for the database read, so the calculation and its checks are
the same. Nothing is stored or audited."""
# Import datetime, the type for dates and times.
from datetime import datetime
# Import Any and Literal, types for any value and for fixed choices.
from typing import Any, Literal

# Import the tools for routes, queries and requests.
from fastapi import APIRouter, Query, Request
# Import the JSON answer type.
from fastapi.responses import JSONResponse
# Import the data shape tools of pydantic.
from pydantic import BaseModel, Field

# Import the database helper functions.
from app.db import repo
# Import the error used for bad input.
from app.errors import InvalidInput
# Import the helper that builds the meta information.
from app.meta import build_meta
# Import the answer wrapper and the time helper.
from app.models.schemas import Envelope, to_utc
# Import the list of error answers for the documentation.
from app.responses import ERROR_RESPONSES
# Import the helper that calls another route inside the server.
from app.services.page_statistics import _call
# Import the capability calculations, under the name cap.
from app.spc import capability as cap

# Create the router for the preview addresses.
router = APIRouter(prefix="/api/v1", tags=["previews"], responses=ERROR_RESPONSES)
# The most rows that may be typed.
MAX_ROWS = 5000


# Define the shape of one typed inspection row.
class InspectionRowIn(BaseModel):
    # How many items were inspected, above 0.
    sample_size: int = Field(gt=0)
    # How many were bad, 0 or more.
    defectives: int | None = Field(default=None, ge=0)
    # How many defects, 0 or more.
    defects: int | None = Field(default=None, ge=0)
    # The chances for a defect per item.
    opportunities: float | None = Field(default=None, gt=0, allow_inf_nan=False)
    # The number of units.
    units: float | None = Field(default=None, gt=0, allow_inf_nan=False)


# Define the shape of the typed inspections.
class InspectionsIn(BaseModel):
    # The list of rows, from 1 to the limit.
    rows: list[InspectionRowIn] = Field(min_length=1, max_length=MAX_ROWS)


# Define the shape of one typed machine stop.
class EventRowIn(BaseModel):
    # The type of stop, 1 to 64 characters.
    event_type: str = Field(min_length=1, max_length=64)
    # When it started.
    started_at: datetime
    # When it ended, if known.
    ended_at: datetime | None = None


# Define the shape of the typed machine stops.
class EventsIn(BaseModel):
    # The list of stops, from 1 to the limit.
    events: list[EventRowIn] = Field(min_length=1, max_length=MAX_ROWS)


# Define the shape of one typed process step.
class StepIn(BaseModel):
    # How many items entered the step.
    units_in: float = Field(ge=0, allow_inf_nan=False)
    # How many were good the first time.
    first_pass_good: float = Field(ge=0, allow_inf_nan=False)


# Define the shape of the typed steps.
class StepsIn(BaseModel):
    # The list of steps, from 1 to 500.
    steps: list[StepIn] = Field(min_length=1, max_length=500)


# Define the shape of the yield answer.
class RtyOut(BaseModel):
    # The first-pass yield of each step.
    fpy: list[float | None]
    # The number of steps.
    m: int
    # The rolled throughput yield.
    rty: float | None
    # The normalised yield.
    normalised_yield: float | None
    # The step with the worst yield.
    worst_step: int | None = None
    # The reason code if there is no result.
    reason_code: str | None = None


# Define the helper that calls the real route with the allowed query values.
async def _forward(request: Request, path: str, keys: tuple[str, ...]) -> JSONResponse:
    # Keep only the allowed query values.
    query = {k: v for k, v in request.query_params.items() if k in keys}
    # Call the real route inside the server.
    answer = await _call(request.app, "GET", path, query)
    # Return its answer with its status.
    return JSONResponse(answer["body"], status_code=answer["status"])


# Make a POST route for the preview of DPU, DPO and DPMO.
@router.post("/quality/preview/dpmo", response_model=Envelope[dict[str, Any]])
# Define the function that answers.
async def post_dpmo_preview(request: Request, body: InspectionsIn, param_id: int = Query(), from_: datetime = Query(alias="from"), to: datetime = Query()) -> JSONResponse:
    # A description of what the route does.
    """DPU, DPO and DPMO of typed inspection records: the answer of GET /quality/dpmo."""
    # Let the typed rows stand in for the database during the call.
    with repo.preview_inspections(param_id, [r.model_dump() for r in body.rows]):
        # Call the real route and return its answer.
        return await _forward(request, "/api/v1/quality/dpmo", ("param_id", "from", "to"))


# Make a POST route for the preview of capability for count data.
@router.post("/quality/preview/attribute-capability", response_model=Envelope[dict[str, Any]])
# Define the function; it takes the typed rows and the time window.
async def post_attribute_preview(request: Request, body: InspectionsIn, param_id: int = Query(), from_: datetime = Query(alias="from"), to: datetime = Query(),
                                 # It also takes the model, binomial or poisson.
                                 model: Literal["binomial", "poisson"] = Query()) -> JSONResponse:
    # A description of what the route does.
    """Capability for count data of typed inspection records: the answer of GET /parameters/{param_id}/capability/attribute."""
    # Let the typed rows stand in for the database during the call.
    with repo.preview_inspections(param_id, [r.model_dump() for r in body.rows]):
        # Call the real route and return its answer.
        return await _forward(request, f"/api/v1/parameters/{param_id}/capability/attribute", ("from", "to", "model"))


# Make a POST route for the preview of reliability.
@router.post("/assets/{machine_id}/reliability-preview", response_model=Envelope[dict[str, Any]])
# Define the function; it takes the machine, the typed stops and the time window.
async def post_reliability_preview(request: Request, machine_id: str, body: EventsIn, from_: datetime = Query(alias="from"), to: datetime = Query()) -> JSONResponse:
    # A description of what the route does.
    """MTBF and availability from typed machine stops: the answer of GET /assets/{machine_id}/reliability."""
    # Define a helper that turns a time into UTC without a time zone.
    naive = lambda t: None if t is None else to_utc(t).replace(tzinfo=None)
    # Let the typed stops stand in for the database during the call.
    with repo.preview_events(machine_id, [(e.event_type, naive(e.started_at), naive(e.ended_at)) for e in body.events]):
        # Call the real route and return its answer.
        return await _forward(request, f"/api/v1/assets/{machine_id}/reliability", ("from", "to"))


# Make a POST route for the rolled throughput yield.
@router.post("/calculators/rolled-throughput-yield", response_model=Envelope[RtyOut])
# Define the function that answers.
async def post_rolled_throughput_yield(body: StepsIn):
    # A description of what the route does.
    """First-pass yield of each step and the rolled throughput yield, from typed counts."""
    # Try to calculate.
    try:
        # Calculate the yield of each step and the rolled throughput yield.
        r = cap.first_pass_yield_rolled_throughput_yield([(s.units_in, s.first_pass_good) for s in body.steps])
    # If the numbers are not allowed, do the next line.
    except ValueError as e:
        # Raise a bad-input error with the message.
        raise InvalidInput(str(e)) from None
    # Return the result with its meta information.
    return Envelope(data=RtyOut(**r), meta=build_meta("calc", None))
