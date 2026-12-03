"""Read only: SAVES NOTHING. Results from records a person TYPES (inspection counts, machine stops), and the rolled throughput yield from typed step counts.
The preview routes run the existing route inside the server while the typed records stand in for the database read, so the calculation and its checks are
the same. Nothing is stored or audited."""
from datetime import datetime
from typing import Any, Literal

from fastapi import APIRouter, Query, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from app.db import repo
from app.errors import InvalidInput
from app.meta import build_meta
from app.models.schemas import Envelope, to_utc
from app.responses import ERROR_RESPONSES
from app.services.page_statistics import _call
from app.spc import capability as cap

router = APIRouter(prefix="/api/v1", tags=["previews"], responses=ERROR_RESPONSES)
MAX_ROWS = 5000


class InspectionRowIn(BaseModel):
    sample_size: int = Field(gt=0)
    defectives: int | None = Field(default=None, ge=0)
    defects: int | None = Field(default=None, ge=0)
    opportunities: float | None = Field(default=None, gt=0, allow_inf_nan=False)
    units: float | None = Field(default=None, gt=0, allow_inf_nan=False)


class InspectionsIn(BaseModel):
    rows: list[InspectionRowIn] = Field(min_length=1, max_length=MAX_ROWS)


class EventRowIn(BaseModel):
    event_type: str = Field(min_length=1, max_length=64)
    started_at: datetime
    ended_at: datetime | None = None


class EventsIn(BaseModel):
    events: list[EventRowIn] = Field(min_length=1, max_length=MAX_ROWS)


class StepIn(BaseModel):
    units_in: float = Field(ge=0, allow_inf_nan=False)
    first_pass_good: float = Field(ge=0, allow_inf_nan=False)


class StepsIn(BaseModel):
    steps: list[StepIn] = Field(min_length=1, max_length=500)


class RtyOut(BaseModel):
    fpy: list[float | None]
    m: int
    rty: float | None
    normalised_yield: float | None
    worst_step: int | None = None
    reason_code: str | None = None


async def _forward(request: Request, path: str, keys: tuple[str, ...]) -> JSONResponse:
    query = {k: v for k, v in request.query_params.items() if k in keys}
    answer = await _call(request.app, "GET", path, query)
    return JSONResponse(answer["body"], status_code=answer["status"])


@router.post("/quality/preview/dpmo", response_model=Envelope[dict[str, Any]])
async def post_dpmo_preview(request: Request, body: InspectionsIn, param_id: int = Query(), from_: datetime = Query(alias="from"), to: datetime = Query()) -> JSONResponse:
    """DPU, DPO and DPMO of typed inspection records: the answer of GET /quality/dpmo."""
    with repo.preview_inspections(param_id, [r.model_dump() for r in body.rows]):
        return await _forward(request, "/api/v1/quality/dpmo", ("param_id", "from", "to"))


@router.post("/quality/preview/attribute-capability", response_model=Envelope[dict[str, Any]])
async def post_attribute_preview(request: Request, body: InspectionsIn, param_id: int = Query(), from_: datetime = Query(alias="from"), to: datetime = Query(),
                                 model: Literal["binomial", "poisson"] = Query()) -> JSONResponse:
    """Capability for count data of typed inspection records: the answer of GET /parameters/{param_id}/capability/attribute."""
    with repo.preview_inspections(param_id, [r.model_dump() for r in body.rows]):
        return await _forward(request, f"/api/v1/parameters/{param_id}/capability/attribute", ("from", "to", "model"))


@router.post("/assets/{machine_id}/reliability-preview", response_model=Envelope[dict[str, Any]])
async def post_reliability_preview(request: Request, machine_id: str, body: EventsIn, from_: datetime = Query(alias="from"), to: datetime = Query()) -> JSONResponse:
    """MTBF and availability from typed machine stops: the answer of GET /assets/{machine_id}/reliability."""
    naive = lambda t: None if t is None else to_utc(t).replace(tzinfo=None)
    with repo.preview_events(machine_id, [(e.event_type, naive(e.started_at), naive(e.ended_at)) for e in body.events]):
        return await _forward(request, f"/api/v1/assets/{machine_id}/reliability", ("from", "to"))


@router.post("/calculators/rolled-throughput-yield", response_model=Envelope[RtyOut])
async def post_rolled_throughput_yield(body: StepsIn):
    """First-pass yield of each step and the rolled throughput yield, from typed counts."""
    try:
        r = cap.first_pass_yield_rolled_throughput_yield([(s.units_in, s.first_pass_good) for s in body.steps])
    except ValueError as e:
        raise InvalidInput(str(e)) from None
    return Envelope(data=RtyOut(**r), meta=build_meta("calc", None))
