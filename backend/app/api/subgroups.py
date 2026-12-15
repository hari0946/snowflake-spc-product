# Import datetime, the type for dates and times.
from datetime import datetime

# Import Literal, a type that allows only some given values.
from typing import Literal

# Import the tools for routes, rules that run first, queries and responses.
from fastapi import Depends, APIRouter, Query, Response

# Import the error used for bad input.
from app.errors import InvalidInput
# Import the helper that builds the meta information.
from app.meta import build_meta
# Import the answer wrapper and the time helper.
from app.models.schemas import Envelope, to_utc
# Import the shapes of the subgroup answers.
from app.models.subgroups import C4Out, CentreOut, ConstantsOut, SigmaOut, SubgroupStatsOut, SubgroupsOut, TrialLimitsOut
# Import the list of error answers for the documentation.
from app.responses import ERROR_RESPONSES
# Import the subgroups service.
from app.services import subgroups as svc

# Create the router for the parameter addresses.
router = APIRouter(prefix="/api/v1/parameters", tags=["subgroups"], responses=ERROR_RESPONSES)


# Make a GET route that gives the subgroups of a parameter.
@router.get("/{param_id}/subgroups", response_model=Envelope[SubgroupsOut])
# Define the function that answers.
async def get_subgroups(
    # The parameter number.
    param_id: int,
    # The subgroup size.
    n: int = Query(description="subgroup size, an integer >= 2"),
    # The start of the time window.
    from_: datetime = Query(alias="from"),
    # The end of the time window.
    to: datetime = Query(),
    # The machine.
    machine_id: str = Query(min_length=1),
    # The product.
    product_id: str = Query(min_length=1),
# The function answers with the subgroups.
) -> Envelope[SubgroupsOut]:
    # Turn the times into UTC without a time zone.
    t_from, t_to = to_utc(from_).replace(tzinfo=None), to_utc(to).replace(tzinfo=None)
    # If the start is not before the end, do the next line.
    if not t_from < t_to:
        # Raise an error about the times.
        raise InvalidInput("'from' must be before 'to'")
    # Ask the service for the subgroups.
    out = await svc.subgroups_of_parameter(param_id, n, t_from, t_to, machine_id, product_id)
    # Return them with the meta information.
    return Envelope(data=SubgroupsOut(**out.data), meta=build_meta(out.query_id, out.counts))


# Make a GET route that gives the subgroup statistics.
@router.get("/{param_id}/subgroup-stats", response_model=Envelope[SubgroupStatsOut])
# Define the function that answers.
async def get_subgroup_stats(
    # The parameter number.
    param_id: int,
    # The start of the time window.
    from_: datetime = Query(alias="from"),
    # The end of the time window.
    to: datetime = Query(),
    # The machine.
    machine_id: str = Query(min_length=1),
    # The product.
    product_id: str = Query(min_length=1),
    # The readings per subgroup.
    subgroup_size: int | None = Query(default=None, ge=1, description="readings per subgroup"),
    # The subgroup length in seconds.
    subgroup_seconds: int | None = Query(default=None, ge=1, description="subgroup length in seconds"),
# The function answers with the statistics.
) -> Envelope[SubgroupStatsOut]:
    # Turn the times into UTC without a time zone.
    t_from, t_to = to_utc(from_).replace(tzinfo=None), to_utc(to).replace(tzinfo=None)
    # If the start is not before the end, do the next line.
    if not t_from < t_to:
        # Raise an error about the times.
        raise InvalidInput("'from' must be before 'to'")
    # Ask the service for the statistics.
    out = await svc.subgroup_stats_of_parameter(param_id, subgroup_size, subgroup_seconds, t_from, t_to, machine_id, product_id)
    # Return them with the meta information.
    return Envelope(data=SubgroupStatsOut(**out.data), meta=build_meta(out.query_id, out.counts))


# Make a GET route that gives the sigma estimates.
@router.get("/{param_id}/sigma", response_model=Envelope[SigmaOut])
# Define the function that answers.
async def get_sigma(
    # The parameter number.
    param_id: int,
    # The method to use.
    method: Literal["rbar", "sbar", "mr", "pooled", "overall", "all"] = Query(),
    # The start of the time window.
    from_: datetime = Query(alias="from"),
    # The end of the time window.
    to: datetime = Query(),
    # The machine.
    machine_id: str = Query(min_length=1),
    # The product.
    product_id: str = Query(min_length=1),
    # The readings per subgroup.
    subgroup_size: int | None = Query(default=None, ge=1, description="rbar, sbar, pooled, all: readings per subgroup"),
    # The subgroup length in seconds.
    subgroup_seconds: int | None = Query(default=None, ge=1, description="rbar, sbar, pooled, all: subgroup length in seconds"),
# The function answers with the sigma estimates.
) -> Envelope[SigmaOut]:
    # Turn the times into UTC without a time zone.
    t_from, t_to = to_utc(from_).replace(tzinfo=None), to_utc(to).replace(tzinfo=None)
    # If the start is not before the end, do the next line.
    if not t_from < t_to:
        # Raise an error about the times.
        raise InvalidInput("'from' must be before 'to'")
    # Ask the service for the sigma estimates.
    out = await svc.sigma_of_parameter(param_id, method, subgroup_size, subgroup_seconds, t_from, t_to, machine_id, product_id)
    # Return them with the meta information.
    return Envelope(data=SigmaOut(**out.data), meta=build_meta(out.query_id, out.counts))


# Create the router for the chart addresses.
chart_router = APIRouter(prefix="/api/v1/charts", tags=["subgroups"], responses=ERROR_RESPONSES)


# Make a GET route that gives the centre lines of a chart.
@chart_router.get("/{chart_id}/centre-lines", response_model=Envelope[CentreOut])
# Define the function that answers.
async def get_centre_lines(chart_id: int) -> Envelope[CentreOut]:
    # Ask the service for the centre lines.
    out = await svc.centre_lines_of_chart(chart_id)
    # Return them with the meta information.
    return Envelope(data=CentreOut(**out.data), meta=build_meta(out.query_id, out.counts))


# Create the router for the constants addresses.
constants_router = APIRouter(prefix="/api/v1/constants", tags=["constants"], responses=ERROR_RESPONSES)


# Make a GET route that gives the c4 constant.
@constants_router.get("/c4", response_model=Envelope[C4Out])
# Define the function; it takes the subgroup size.
async def get_c4(response: Response, n: int = Query(description="subgroup size, an integer >= 2 (no upper limit)"),
                 # It also takes an optional version of the constants.
                 version: str | None = Query(default=None, min_length=1,
                                             # The function answers with the constant.
                                             description="constants version; omitted = the current one")) -> Envelope[C4Out]:
    # Read the constant.
    data = svc.c4_for(n, version)
    # Let browsers keep the answer for 24 hours, because it never changes for a version.
    response.headers["Cache-Control"] = "public, max-age=86400"       # immutable per version: cache for 24 h
    # Return the constant; no database query is behind it.
    return Envelope(data=C4Out(**data), meta=build_meta(""))          # no database query behind this route


# Make a GET route that gives the constants of a subgroup size.
@constants_router.get("/{n}", response_model=Envelope[ConstantsOut])
# Define the function; it takes the subgroup size.
async def get_constants(n: int, response: Response,
                        # It also takes an optional version of the constants.
                        version: str | None = Query(default=None, min_length=1,
                                                    # The function answers with the constants.
                                                    description="constants version; omitted = the current one")) -> Envelope[ConstantsOut]:
    # Read the constants.
    data = svc.constants_for(n, version)
    # Let browsers keep the answer for 24 hours.
    response.headers["Cache-Control"] = "public, max-age=86400"       # immutable per version: cache for 24 h
    # Return the constants; no database query is behind it.
    return Envelope(data=ConstantsOut(**data), meta=build_meta(""))     # no database query behind this route


# Make a POST route that works out trial limits for a chart.
@chart_router.post("/{chart_id}/limits/trial", response_model=Envelope[TrialLimitsOut])
# Define the function; it takes the chart number and checks the extra query values.
async def post_trial_limits(chart_id: int, _mp: None = Depends(__import__("app.api.charts", fromlist=["modified_params"]).modified_params)) -> Envelope[TrialLimitsOut]:
    # A description: it only reads and saves nothing.
    """Phase I trial limits for the chart's baseline window. Read-only: it saves neither limits nor exclusions."""
    # Ask the service for the trial limits.
    out = await svc.trial_limits_of_chart(chart_id)
    # Return them with the meta information.
    return Envelope(data=TrialLimitsOut(**out.data), meta=build_meta(out.query_id, out.counts))
