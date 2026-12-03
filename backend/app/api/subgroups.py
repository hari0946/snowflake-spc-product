from datetime import datetime

from typing import Literal

from fastapi import Depends, APIRouter, Query, Response

from app.errors import InvalidInput
from app.meta import build_meta
from app.models.schemas import Envelope, to_utc
from app.models.subgroups import C4Out, CentreOut, ConstantsOut, SigmaOut, SubgroupStatsOut, SubgroupsOut, TrialLimitsOut
from app.responses import ERROR_RESPONSES
from app.services import subgroups as svc

router = APIRouter(prefix="/api/v1/parameters", tags=["subgroups"], responses=ERROR_RESPONSES)


@router.get("/{param_id}/subgroups", response_model=Envelope[SubgroupsOut])
async def get_subgroups(
    param_id: int,
    n: int = Query(description="subgroup size, an integer >= 2"),
    from_: datetime = Query(alias="from"),
    to: datetime = Query(),
    machine_id: str = Query(min_length=1),
    product_id: str = Query(min_length=1),
) -> Envelope[SubgroupsOut]:
    t_from, t_to = to_utc(from_).replace(tzinfo=None), to_utc(to).replace(tzinfo=None)
    if not t_from < t_to:
        raise InvalidInput("'from' must be before 'to'")
    out = await svc.subgroups_of_parameter(param_id, n, t_from, t_to, machine_id, product_id)
    return Envelope(data=SubgroupsOut(**out.data), meta=build_meta(out.query_id, out.counts))


@router.get("/{param_id}/subgroup-stats", response_model=Envelope[SubgroupStatsOut])
async def get_subgroup_stats(
    param_id: int,
    from_: datetime = Query(alias="from"),
    to: datetime = Query(),
    machine_id: str = Query(min_length=1),
    product_id: str = Query(min_length=1),
    subgroup_size: int | None = Query(default=None, ge=1, description="readings per subgroup"),
    subgroup_seconds: int | None = Query(default=None, ge=1, description="subgroup length in seconds"),
) -> Envelope[SubgroupStatsOut]:
    t_from, t_to = to_utc(from_).replace(tzinfo=None), to_utc(to).replace(tzinfo=None)
    if not t_from < t_to:
        raise InvalidInput("'from' must be before 'to'")
    out = await svc.subgroup_stats_of_parameter(param_id, subgroup_size, subgroup_seconds, t_from, t_to, machine_id, product_id)
    return Envelope(data=SubgroupStatsOut(**out.data), meta=build_meta(out.query_id, out.counts))


@router.get("/{param_id}/sigma", response_model=Envelope[SigmaOut])
async def get_sigma(
    param_id: int,
    method: Literal["rbar", "sbar", "mr", "pooled", "overall", "all"] = Query(),
    from_: datetime = Query(alias="from"),
    to: datetime = Query(),
    machine_id: str = Query(min_length=1),
    product_id: str = Query(min_length=1),
    subgroup_size: int | None = Query(default=None, ge=1, description="rbar, sbar, pooled, all: readings per subgroup"),
    subgroup_seconds: int | None = Query(default=None, ge=1, description="rbar, sbar, pooled, all: subgroup length in seconds"),
) -> Envelope[SigmaOut]:
    t_from, t_to = to_utc(from_).replace(tzinfo=None), to_utc(to).replace(tzinfo=None)
    if not t_from < t_to:
        raise InvalidInput("'from' must be before 'to'")
    out = await svc.sigma_of_parameter(param_id, method, subgroup_size, subgroup_seconds, t_from, t_to, machine_id, product_id)
    return Envelope(data=SigmaOut(**out.data), meta=build_meta(out.query_id, out.counts))


chart_router = APIRouter(prefix="/api/v1/charts", tags=["subgroups"], responses=ERROR_RESPONSES)


@chart_router.get("/{chart_id}/centre-lines", response_model=Envelope[CentreOut])
async def get_centre_lines(chart_id: int) -> Envelope[CentreOut]:
    out = await svc.centre_lines_of_chart(chart_id)
    return Envelope(data=CentreOut(**out.data), meta=build_meta(out.query_id, out.counts))


constants_router = APIRouter(prefix="/api/v1/constants", tags=["constants"], responses=ERROR_RESPONSES)


@constants_router.get("/c4", response_model=Envelope[C4Out])
async def get_c4(response: Response, n: int = Query(description="subgroup size, an integer >= 2 (no upper limit)"),
                 version: str | None = Query(default=None, min_length=1,
                                             description="constants version; omitted = the current one")) -> Envelope[C4Out]:
    data = svc.c4_for(n, version)
    response.headers["Cache-Control"] = "public, max-age=86400"       # immutable per version: cache for 24 h
    return Envelope(data=C4Out(**data), meta=build_meta(""))          # no database query behind this route


@constants_router.get("/{n}", response_model=Envelope[ConstantsOut])
async def get_constants(n: int, response: Response,
                        version: str | None = Query(default=None, min_length=1,
                                                    description="constants version; omitted = the current one")) -> Envelope[ConstantsOut]:
    data = svc.constants_for(n, version)
    response.headers["Cache-Control"] = "public, max-age=86400"       # immutable per version: cache for 24 h
    return Envelope(data=ConstantsOut(**data), meta=build_meta(""))     # no database query behind this route


@chart_router.post("/{chart_id}/limits/trial", response_model=Envelope[TrialLimitsOut])
async def post_trial_limits(chart_id: int, _mp: None = Depends(__import__("app.api.charts", fromlist=["modified_params"]).modified_params)) -> Envelope[TrialLimitsOut]:
    """Phase I trial limits for the chart's baseline window. Read-only: it saves neither limits nor exclusions."""
    out = await svc.trial_limits_of_chart(chart_id)
    return Envelope(data=TrialLimitsOut(**out.data), meta=build_meta(out.query_id, out.counts))
