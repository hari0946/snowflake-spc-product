# Import datetime, used for the start and end of the time window.
from datetime import datetime
# Import Annotated and Literal to describe inputs with extra rules and fixed choices.
from typing import Annotated, Literal

# Import the FastAPI tools for routes, dependencies, query inputs and the raw request.
from fastapi import APIRouter, Depends, Query, Request
# Import Field to add rules (such as limits) to an input value.
from pydantic import Field

# Import the audit tools that record who did what.
from app.audit import Actor, audit
# Import the check that only allows an operator or someone above them.
from app.api.auth import require_operator_or_above
# Import the custom errors this file raises.
from app.errors import InvalidInput, MixedUnits
# Import the helper that builds the meta part of every API answer.
from app.meta import build_meta
# Import the answer shape of the gauge stability route.
from app.models.msa import ReadingsStabilityOut
# Import the answer shapes of the basic statistics routes,
from app.models.basic_stats import (CvOut, GrandMeanOut, KurtOut, MadOut, MeanCiOut, MeanOut, MedianOut, ModeOut, MrOut, PercentileOut, PooledOut, PopVarOut, PredOut, QuartileOut, RangeOut, RunChartOut, PreControlOut,
                                    # including the standard error, sigma interval, tolerance interval and Z score shapes,
                                    SemOut, SigmaCiOut, TolOut, ZOut,
                                    # and the skewness, standard deviation and variance shapes.
                                    SkewOut, StdDevOut, VarianceOut)
# Import the answer wrapper (Envelope) and the helper that converts times to UTC.
from app.models.schemas import Envelope, to_utc
# Import the standard error answers shown in the API documentation.
from app.responses import ERROR_RESPONSES
# Import the basic statistics service under the short name svc.
from app.services import basic_stats as svc

# Create the router that groups the basic statistics routes under /api/v1/parameters.
router = APIRouter(prefix="/api/v1/parameters", tags=["basic-stats"], responses=ERROR_RESPONSES)


# Define a helper that checks a confidence or coverage level.
def check_confidence(confidence: float, name: str = "confidence", example: float = 0.95) -> float:
    # Explain in a note that a level must be a fraction between 0 and 1, with a hint when a percentage is sent.
    """A level (confidence, coverage) is a fraction strictly between 0 and 1. 95 (a percentage) gets a clear hint."""
    # Check whether the level is not a number or is infinite.
    if not (confidence == confidence) or confidence in (float("inf"), float("-inf")):
        # If so, stop with an error that gives an example.
        raise InvalidInput(f"{name} must be a number between 0 and 1, e.g. {example:g} (got {confidence})")
    # Check whether the level looks like a whole percentage such as 95.
    if 1.0 < confidence < 100.0 and confidence == int(confidence):
        # If so, stop with an error telling the person to send a fraction,
        raise InvalidInput(f"{name} must be a fraction between 0 and 1, e.g. {example:g} for {example * 100:g} % (got {confidence:g}: "
                           # and show the fraction to send instead.
                           f"it looks like a percentage, send {confidence / 100:g})")
    # Check whether the level is outside the range between 0 and 1.
    if not 0.0 < confidence < 1.0:
        # If so, stop with an error that the level must be strictly between 0 and 1.
        raise InvalidInput(f"{name} must be strictly between 0 and 1, e.g. {example:g} (got {confidence:g})")
    # Return the level when it is fine.
    return confidence


# Declare a GET route at /{param_id}/stats/mean that returns the result in the standard envelope.
@router.get("/{param_id}/stats/mean", response_model=Envelope[MeanOut])
# Define the function get_mean that handles this request, with these inputs from the address.
async def get_mean(
    # Read the parameter ID from the address.
    param_id: int,
    # Read the start of the time window, sent as 'from'.
    from_: datetime = Query(alias="from"),
    # Read the end of the time window.
    to: datetime = Query(),
    # Read the machine ID, which must not be empty.
    machine_id: str = Query(min_length=1),
    # Read the product ID, which must not be empty.
    product_id: str = Query(min_length=1),
    # Read an optional target that is used for this call only and is never stored.
    target: float | None = Query(default=None, allow_inf_nan=False,
                                 # Describe that this target replaces the stored target.
                                 description="Target for this call only (not stored); overrides the stored TARGET"),
# Close the inputs and say the answer is a mean result inside an Envelope.
) -> Envelope[MeanOut]:
    # Convert both times to UTC and remove the time zone.
    t_from, t_to = to_utc(from_).replace(tzinfo=None), to_utc(to).replace(tzinfo=None)
    # Check that the start is before the end.
    if not t_from < t_to:
        # If not, stop with an error saying the start must be before the end.
        raise InvalidInput("'from' must be before 'to'")
    # Ask the service to calculate the result with mean_of_parameter.
    out = await svc.mean_of_parameter(param_id, t_from, t_to, machine_id, product_id, target)
    # Return the MeanOut in the standard envelope with its query ID and counts.
    return Envelope(data=MeanOut(**out.data), meta=build_meta(out.query_id, out.counts))


# Declare a GET route at /{param_id}/stats/median that returns the result in the standard envelope.
@router.get("/{param_id}/stats/median", response_model=Envelope[MedianOut])
# Define the function get_median that handles this request, with these inputs from the address.
async def get_median(
    # Read the parameter ID from the address.
    param_id: int,
    # Read the start of the time window, sent as 'from'.
    from_: datetime = Query(alias="from"),
    # Read the end of the time window.
    to: datetime = Query(),
    # Read the machine ID, which must not be empty.
    machine_id: str = Query(min_length=1),
    # Read the product ID, which must not be empty.
    product_id: str = Query(min_length=1),
# Close the inputs and say the answer is a MedianOut inside an Envelope.
) -> Envelope[MedianOut]:
    # Convert both times to UTC and remove the time zone.
    t_from, t_to = to_utc(from_).replace(tzinfo=None), to_utc(to).replace(tzinfo=None)
    # Check that the start is before the end.
    if not t_from < t_to:
        # If not, stop with an error saying the start must be before the end.
        raise InvalidInput("'from' must be before 'to'")
    # Ask the service to calculate the result with median_of_parameter.
    out = await svc.median_of_parameter(param_id, t_from, t_to, machine_id, product_id)
    # Return the MedianOut in the standard envelope with its query ID and counts.
    return Envelope(data=MedianOut(**out.data), meta=build_meta(out.query_id, out.counts))


# Declare a GET route at /{param_id}/stats/mode that returns the result in the standard envelope.
@router.get("/{param_id}/stats/mode", response_model=Envelope[ModeOut])
# Define the function get_mode that handles this request, with these inputs from the address.
async def get_mode(
    # Read the parameter ID from the address.
    param_id: int,
    # Read the start of the time window, sent as 'from'.
    from_: datetime = Query(alias="from"),
    # Read the end of the time window.
    to: datetime = Query(),
    # Read the machine ID, which must not be empty.
    machine_id: str = Query(min_length=1),
    # Read the product ID, which must not be empty.
    product_id: str = Query(min_length=1),
# Close the inputs and say the answer is a ModeOut inside an Envelope.
) -> Envelope[ModeOut]:
    # Convert both times to UTC and remove the time zone.
    t_from, t_to = to_utc(from_).replace(tzinfo=None), to_utc(to).replace(tzinfo=None)
    # Check that the start is before the end.
    if not t_from < t_to:
        # If not, stop with an error saying the start must be before the end.
        raise InvalidInput("'from' must be before 'to'")
    # Ask the service to calculate the result with mode_of_parameter.
    out = await svc.mode_of_parameter(param_id, t_from, t_to, machine_id, product_id)
    # Return the ModeOut in the standard envelope with its query ID and counts.
    return Envelope(data=ModeOut(**out.data), meta=build_meta(out.query_id, out.counts))


# Declare a GET route at /{param_id}/stats/range that returns the result in the standard envelope.
@router.get("/{param_id}/stats/range", response_model=Envelope[RangeOut])
# Define the function get_range that handles this request, with these inputs from the address.
async def get_range(
    # Receive the raw request, used to check the query inputs.
    request: Request,
    # Read the parameter ID from the address.
    param_id: int,
    # Read whether to work by subgroup or over all readings.
    by: Literal["subgroup", "all"] = Query(),
    # Read the start of the time window, sent as 'from'.
    from_: datetime = Query(alias="from"),
    # Read the end of the time window.
    to: datetime = Query(),
    # Read the machine ID, which must not be empty.
    machine_id: str = Query(min_length=1),
    # Read the product ID, which must not be empty.
    product_id: str = Query(min_length=1),
    # Read the optional number of readings per subgroup.
    subgroup_size: int | None = Query(default=None, ge=1, description="by=subgroup: readings per subgroup"),
    # Read the optional length of a subgroup in seconds.
    subgroup_seconds: int | None = Query(default=None, ge=1, description="by=subgroup: subgroup length in seconds"),
# Close the inputs and say the answer is a RangeOut inside an Envelope.
) -> Envelope[RangeOut]:
    # List the names of all inputs that were sent in the address.
    keys = [k for k, _ in request.query_params.multi_items()]
    # Check whether more than one parameter was asked for, or an input was repeated.
    if any(k in ("param_id", "param_ids", "parameter_id", "parameter_ids", "parameters") for k in keys) or len(keys) != len(set(keys)):
        # If so, stop with an error because a range across different units means nothing.
        raise MixedUnits("one parameter per request: a range across different parameters or units is meaningless")
    # Convert both times to UTC and remove the time zone.
    t_from, t_to = to_utc(from_).replace(tzinfo=None), to_utc(to).replace(tzinfo=None)
    # Check that the start is before the end.
    if not t_from < t_to:
        # If not, stop with an error saying the start must be before the end.
        raise InvalidInput("'from' must be before 'to'")
    # Ask the service to calculate the result with range_of_parameter.
    out = await svc.range_of_parameter(param_id, by, subgroup_size, subgroup_seconds, t_from, t_to, machine_id, product_id)
    # Return the RangeOut in the standard envelope with its query ID and counts.
    return Envelope(data=RangeOut(**out.data), meta=build_meta(out.query_id, out.counts))


# Declare a GET route at /{param_id}/stats/variance that returns the result in the standard envelope.
@router.get("/{param_id}/stats/variance", response_model=Envelope[VarianceOut])
# Define the function get_variance that handles this request, with these inputs from the address.
async def get_variance(
    # Read the parameter ID from the address.
    param_id: int,
    # Read the start of the time window, sent as 'from'.
    from_: datetime = Query(alias="from"),
    # Read the end of the time window.
    to: datetime = Query(),
    # Read the machine ID, which must not be empty.
    machine_id: str = Query(min_length=1),
    # Read the product ID, which must not be empty.
    product_id: str = Query(min_length=1),
# Close the inputs and say the answer is a VarianceOut inside an Envelope.
) -> Envelope[VarianceOut]:
    # Convert both times to UTC and remove the time zone.
    t_from, t_to = to_utc(from_).replace(tzinfo=None), to_utc(to).replace(tzinfo=None)
    # Check that the start is before the end.
    if not t_from < t_to:
        # If not, stop with an error saying the start must be before the end.
        raise InvalidInput("'from' must be before 'to'")
    # Ask the service to calculate the result with variance_of_parameter.
    out = await svc.variance_of_parameter(param_id, t_from, t_to, machine_id, product_id)
    # Return the VarianceOut in the standard envelope with its query ID and counts.
    return Envelope(data=VarianceOut(**out.data), meta=build_meta(out.query_id, out.counts))


# Declare a GET route at /{param_id}/stats/stddev that returns the result in the standard envelope.
@router.get("/{param_id}/stats/stddev", response_model=Envelope[StdDevOut], response_model_exclude_unset=True)
# Define the function get_stddev that handles this request, with these inputs from the address.
async def get_stddev(
    # Read the parameter ID from the address.
    param_id: int,
    # Read the start of the time window, sent as 'from'.
    from_: datetime = Query(alias="from"),
    # Read the end of the time window.
    to: datetime = Query(),
    # Read the machine ID, which must not be empty.
    machine_id: str = Query(min_length=1),
    # Read the product ID, which must not be empty.
    product_id: str = Query(min_length=1),
    # Read whether to add the unbiased standard deviation (s divided by c4).
    include_unbiased: bool = Query(default=False, description="adds s / c4(n); omitted otherwise"),
# Close the inputs and say the answer is a StdDevOut inside an Envelope.
) -> Envelope[StdDevOut]:
    # Convert both times to UTC and remove the time zone.
    t_from, t_to = to_utc(from_).replace(tzinfo=None), to_utc(to).replace(tzinfo=None)
    # Check that the start is before the end.
    if not t_from < t_to:
        # If not, stop with an error saying the start must be before the end.
        raise InvalidInput("'from' must be before 'to'")
    # Ask the service to calculate the result with stddev_of_parameter.
    out = await svc.stddev_of_parameter(param_id, t_from, t_to, machine_id, product_id, include_unbiased)
    # Return the StdDevOut in the standard envelope with its query ID and counts.
    return Envelope(data=StdDevOut(**out.data), meta=build_meta(out.query_id, out.counts))


# Declare a GET route at /{param_id}/stats/population-variance that returns the result in the standard envelope.
@router.get("/{param_id}/stats/population-variance", response_model=Envelope[PopVarOut])
# Define the function get_population_variance that handles this request, with these inputs from the address.
async def get_population_variance(
    # Read the parameter ID from the address.
    param_id: int,
    # Read the start of the time window, sent as 'from'.
    from_: datetime = Query(alias="from"),
    # Read the end of the time window.
    to: datetime = Query(),
    # Read the machine ID, which must not be empty.
    machine_id: str = Query(min_length=1),
    # Read the product ID, which must not be empty.
    product_id: str = Query(min_length=1),
# Close the inputs and say the answer is a PopVarOut inside an Envelope.
) -> Envelope[PopVarOut]:
    # Convert both times to UTC and remove the time zone.
    t_from, t_to = to_utc(from_).replace(tzinfo=None), to_utc(to).replace(tzinfo=None)
    # Check that the start is before the end.
    if not t_from < t_to:
        # If not, stop with an error saying the start must be before the end.
        raise InvalidInput("'from' must be before 'to'")
    # Ask the service to calculate the result with population_variance_of_parameter.
    out = await svc.population_variance_of_parameter(param_id, t_from, t_to, machine_id, product_id)
    # Return the PopVarOut in the standard envelope with its query ID and counts.
    return Envelope(data=PopVarOut(**out.data), meta=build_meta(out.query_id, out.counts))


# Declare a GET route at /{param_id}/stats/sem that returns the result in the standard envelope.
@router.get("/{param_id}/stats/sem", response_model=Envelope[SemOut])
# Define the function get_sem that handles this request, with these inputs from the address.
async def get_sem(
    # Read the parameter ID from the address.
    param_id: int,
    # Read the start of the time window, sent as 'from'.
    from_: datetime = Query(alias="from"),
    # Read the end of the time window.
    to: datetime = Query(),
    # Read the machine ID, which must not be empty.
    machine_id: str = Query(min_length=1),
    # Read the product ID, which must not be empty.
    product_id: str = Query(min_length=1),
# Close the inputs and say the answer is a SemOut inside an Envelope.
) -> Envelope[SemOut]:
    # Convert both times to UTC and remove the time zone.
    t_from, t_to = to_utc(from_).replace(tzinfo=None), to_utc(to).replace(tzinfo=None)
    # Check that the start is before the end.
    if not t_from < t_to:
        # If not, stop with an error saying the start must be before the end.
        raise InvalidInput("'from' must be before 'to'")
    # Ask the service to calculate the result with sem_of_parameter.
    out = await svc.sem_of_parameter(param_id, t_from, t_to, machine_id, product_id)
    # Return the SemOut in the standard envelope with its query ID and counts.
    return Envelope(data=SemOut(**out.data), meta=build_meta(out.query_id, out.counts))


# Declare a GET route at /{param_id}/stats/cv that returns the result in the standard envelope.
@router.get("/{param_id}/stats/cv", response_model=Envelope[CvOut])
# Define the function get_cv that handles this request, with these inputs from the address.
async def get_cv(
    # Read the parameter ID from the address.
    param_id: int,
    # Read the start of the time window, sent as 'from'.
    from_: datetime = Query(alias="from"),
    # Read the end of the time window.
    to: datetime = Query(),
    # Read the machine ID, which must not be empty.
    machine_id: str = Query(min_length=1),
    # Read the product ID, which must not be empty.
    product_id: str = Query(min_length=1),
# Close the inputs and say the answer is a CvOut inside an Envelope.
) -> Envelope[CvOut]:
    # Convert both times to UTC and remove the time zone.
    t_from, t_to = to_utc(from_).replace(tzinfo=None), to_utc(to).replace(tzinfo=None)
    # Check that the start is before the end.
    if not t_from < t_to:
        # If not, stop with an error saying the start must be before the end.
        raise InvalidInput("'from' must be before 'to'")
    # Ask the service to calculate the result with cv_of_parameter.
    out = await svc.cv_of_parameter(param_id, t_from, t_to, machine_id, product_id)
    # Return the CvOut in the standard envelope with its query ID and counts.
    return Envelope(data=CvOut(**out.data), meta=build_meta(out.query_id, out.counts))


# Declare a GET route at /{param_id}/stats/skewness that returns the result in the standard envelope.
@router.get("/{param_id}/stats/skewness", response_model=Envelope[SkewOut])
# Define the function get_skewness that handles this request, with these inputs from the address.
async def get_skewness(
    # Read the parameter ID from the address.
    param_id: int,
    # Read the start of the time window, sent as 'from'.
    from_: datetime = Query(alias="from"),
    # Read the end of the time window.
    to: datetime = Query(),
    # Read the machine ID, which must not be empty.
    machine_id: str = Query(min_length=1),
    # Read the product ID, which must not be empty.
    product_id: str = Query(min_length=1),
# Close the inputs and say the answer is a SkewOut inside an Envelope.
) -> Envelope[SkewOut]:
    # Convert both times to UTC and remove the time zone.
    t_from, t_to = to_utc(from_).replace(tzinfo=None), to_utc(to).replace(tzinfo=None)
    # Check that the start is before the end.
    if not t_from < t_to:
        # If not, stop with an error saying the start must be before the end.
        raise InvalidInput("'from' must be before 'to'")
    # Ask the service to calculate the result with skewness_of_parameter.
    out = await svc.skewness_of_parameter(param_id, t_from, t_to, machine_id, product_id)
    # Return the SkewOut in the standard envelope with its query ID and counts.
    return Envelope(data=SkewOut(**out.data), meta=build_meta(out.query_id, out.counts))


# Declare a GET route at /{param_id}/stats/kurtosis that returns the result in the standard envelope.
@router.get("/{param_id}/stats/kurtosis", response_model=Envelope[KurtOut])
# Define the function get_kurtosis that handles this request, with these inputs from the address.
async def get_kurtosis(
    # Read the parameter ID from the address.
    param_id: int,
    # Read the start of the time window, sent as 'from'.
    from_: datetime = Query(alias="from"),
    # Read the end of the time window.
    to: datetime = Query(),
    # Read the machine ID, which must not be empty.
    machine_id: str = Query(min_length=1),
    # Read the product ID, which must not be empty.
    product_id: str = Query(min_length=1),
# Close the inputs and say the answer is a KurtOut inside an Envelope.
) -> Envelope[KurtOut]:
    # Convert both times to UTC and remove the time zone.
    t_from, t_to = to_utc(from_).replace(tzinfo=None), to_utc(to).replace(tzinfo=None)
    # Check that the start is before the end.
    if not t_from < t_to:
        # If not, stop with an error saying the start must be before the end.
        raise InvalidInput("'from' must be before 'to'")
    # Ask the service to calculate the result with kurtosis_of_parameter.
    out = await svc.kurtosis_of_parameter(param_id, t_from, t_to, machine_id, product_id)
    # Return the KurtOut in the standard envelope with its query ID and counts.
    return Envelope(data=KurtOut(**out.data), meta=build_meta(out.query_id, out.counts))


# Declare a GET route at /{param_id}/stats/percentile that returns the result in the standard envelope.
@router.get("/{param_id}/stats/percentile", response_model=Envelope[PercentileOut])
# Define the function get_percentile that handles this request, with these inputs from the address.
async def get_percentile(
    # Read the parameter ID from the address.
    param_id: int,
    # Read the list of percentiles, each between 0 and 100,
    p: Annotated[list[Annotated[float, Field(ge=0, le=100, allow_inf_nan=False)]],
                 # and describe that p can be repeated to ask for several.
                 Query(min_length=1, description="percentile in [0, 100]; repeat for several, e.g. p=25&p=75")],
    # Read the start of the time window, sent as 'from'.
    from_: datetime = Query(alias="from"),
    # Read the end of the time window.
    to: datetime = Query(),
    # Read the machine ID, which must not be empty.
    machine_id: str = Query(min_length=1),
    # Read the product ID, which must not be empty.
    product_id: str = Query(min_length=1),
# Close the inputs and say the answer is a PercentileOut inside an Envelope.
) -> Envelope[PercentileOut]:
    # Convert both times to UTC and remove the time zone.
    t_from, t_to = to_utc(from_).replace(tzinfo=None), to_utc(to).replace(tzinfo=None)
    # Check that the start is before the end.
    if not t_from < t_to:
        # If not, stop with an error saying the start must be before the end.
        raise InvalidInput("'from' must be before 'to'")
    # Ask the service to calculate the result with percentile_of_parameter.
    out = await svc.percentile_of_parameter(param_id, p, t_from, t_to, machine_id, product_id)
    # Return the PercentileOut in the standard envelope with its query ID and counts.
    return Envelope(data=PercentileOut(**out.data), meta=build_meta(out.query_id, out.counts))


# Declare a GET route at /{param_id}/stats/quartiles that returns the result in the standard envelope.
@router.get("/{param_id}/stats/quartiles", response_model=Envelope[QuartileOut])
# Define the function get_quartiles that handles this request, with these inputs from the address.
async def get_quartiles(
    # Read the parameter ID from the address.
    param_id: int,
    # Read the start of the time window, sent as 'from'.
    from_: datetime = Query(alias="from"),
    # Read the end of the time window.
    to: datetime = Query(),
    # Read the machine ID, which must not be empty.
    machine_id: str = Query(min_length=1),
    # Read the product ID, which must not be empty.
    product_id: str = Query(min_length=1),
# Close the inputs and say the answer is a QuartileOut inside an Envelope.
) -> Envelope[QuartileOut]:
    # Convert both times to UTC and remove the time zone.
    t_from, t_to = to_utc(from_).replace(tzinfo=None), to_utc(to).replace(tzinfo=None)
    # Check that the start is before the end.
    if not t_from < t_to:
        # If not, stop with an error saying the start must be before the end.
        raise InvalidInput("'from' must be before 'to'")
    # Ask the service to calculate the result with quartiles_of_parameter.
    out = await svc.quartiles_of_parameter(param_id, t_from, t_to, machine_id, product_id)
    # Return the QuartileOut in the standard envelope with its query ID and counts.
    return Envelope(data=QuartileOut(**out.data), meta=build_meta(out.query_id, out.counts))


# Declare a GET route at /{param_id}/stats/mad that returns the result in the standard envelope.
@router.get("/{param_id}/stats/mad", response_model=Envelope[MadOut])
# Define the function get_mad that handles this request, with these inputs from the address.
async def get_mad(
    # Read the parameter ID from the address.
    param_id: int,
    # Read the start of the time window, sent as 'from'.
    from_: datetime = Query(alias="from"),
    # Read the end of the time window.
    to: datetime = Query(),
    # Read the machine ID, which must not be empty.
    machine_id: str = Query(min_length=1),
    # Read the product ID, which must not be empty.
    product_id: str = Query(min_length=1),
# Close the inputs and say the answer is a MadOut inside an Envelope.
) -> Envelope[MadOut]:
    # Convert both times to UTC and remove the time zone.
    t_from, t_to = to_utc(from_).replace(tzinfo=None), to_utc(to).replace(tzinfo=None)
    # Check that the start is before the end.
    if not t_from < t_to:
        # If not, stop with an error saying the start must be before the end.
        raise InvalidInput("'from' must be before 'to'")
    # Ask the service to calculate the result with mad_of_parameter.
    out = await svc.mad_of_parameter(param_id, t_from, t_to, machine_id, product_id)
    # Return the MadOut in the standard envelope with its query ID and counts.
    return Envelope(data=MadOut(**out.data), meta=build_meta(out.query_id, out.counts))


# Create a second router with the same prefix for the Z score and related routes.
zscore_router = APIRouter(prefix="/api/v1/parameters", tags=["basic-stats"], responses=ERROR_RESPONSES)


# Declare a GET route at /{param_id}/zscores that returns the result in the standard envelope.
@zscore_router.get("/{param_id}/zscores", response_model=Envelope[ZOut])
# Define the function get_zscores that handles this request, with these inputs from the address.
async def get_zscores(
    # Read the parameter ID from the address.
    param_id: int,
    # Read the mode: baseline (use a chart's limits) or descriptive (use the readings themselves).
    mode: Literal["baseline", "descriptive"] = Query(),
    # Read the start of the time window, sent as 'from'.
    from_: datetime = Query(alias="from"),
    # Read the end of the time window.
    to: datetime = Query(),
    # Read the machine ID, which must not be empty.
    machine_id: str = Query(min_length=1),
    # Read the product ID, which must not be empty.
    product_id: str = Query(min_length=1),
    # Read the chart ID whose frozen limits are the reference in baseline mode.
    chart_id: int | None = Query(default=None, description="mode=baseline: the chart whose frozen limits are the reference"),
# Close the inputs and say the answer is a ZOut inside an Envelope.
) -> Envelope[ZOut]:
    # Convert both times to UTC and remove the time zone.
    t_from, t_to = to_utc(from_).replace(tzinfo=None), to_utc(to).replace(tzinfo=None)
    # Check that the start is before the end.
    if not t_from < t_to:
        # If not, stop with an error saying the start must be before the end.
        raise InvalidInput("'from' must be before 'to'")
    # Ask the service to calculate the result with zscores_of_parameter.
    out = await svc.zscores_of_parameter(param_id, mode, chart_id, t_from, t_to, machine_id, product_id)
    # Return the ZOut in the standard envelope with its query ID and counts.
    return Envelope(data=ZOut(**out.data), meta=build_meta(out.query_id, out.counts))


# Declare a GET route at /{param_id}/moving-range that returns the result in the standard envelope.
@zscore_router.get("/{param_id}/moving-range", response_model=Envelope[MrOut])
# Define the function get_moving_range that handles this request, with these inputs from the address.
async def get_moving_range(
    # Read the parameter ID from the address.
    param_id: int,
    # Read the start of the time window, sent as 'from'.
    from_: datetime = Query(alias="from"),
    # Read the end of the time window.
    to: datetime = Query(),
    # Read the machine ID, which must not be empty.
    machine_id: str = Query(min_length=1),
    # Read the product ID, which must not be empty.
    product_id: str = Query(min_length=1),
# Close the inputs and say the answer is a MrOut inside an Envelope.
) -> Envelope[MrOut]:
    # Convert both times to UTC and remove the time zone.
    t_from, t_to = to_utc(from_).replace(tzinfo=None), to_utc(to).replace(tzinfo=None)
    # Check that the start is before the end.
    if not t_from < t_to:
        # If not, stop with an error saying the start must be before the end.
        raise InvalidInput("'from' must be before 'to'")
    # Ask the service to calculate the result with moving_range_of_parameter.
    out = await svc.moving_range_of_parameter(param_id, t_from, t_to, machine_id, product_id)
    # Return the MrOut in the standard envelope with its query ID and counts.
    return Envelope(data=MrOut(**out.data), meta=build_meta(out.query_id, out.counts))


# Declare a GET route at /{param_id}/run-chart that returns the result in the standard envelope.
@zscore_router.get("/{param_id}/run-chart", response_model=Envelope[RunChartOut])
# Define the function get_run_chart that handles this request, with these inputs from the address.
async def get_run_chart(
    # Read the parameter ID from the address.
    param_id: int,
    # Read the start of the time window, sent as 'from'.
    from_: datetime = Query(alias="from"),
    # Read the end of the time window.
    to: datetime = Query(),
    # Read the machine ID, which must not be empty.
    machine_id: str = Query(min_length=1),
    # Read the product ID, which must not be empty.
    product_id: str = Query(min_length=1),
# Close the inputs and say the answer is a RunChartOut inside an Envelope.
) -> Envelope[RunChartOut]:
    # Explain in a note that this route shows readings around their median with a runs test and no control limits.
    """Readings in time order around their median with the runs test (no control limits)."""
    # Convert both times to UTC and remove the time zone.
    t_from, t_to = to_utc(from_).replace(tzinfo=None), to_utc(to).replace(tzinfo=None)
    # Check that the start is before the end.
    if not t_from < t_to:
        # If not, stop with an error saying the start must be before the end.
        raise InvalidInput("'from' must be before 'to'")
    # Ask the service to calculate the result with run_chart_of_parameter.
    out = await svc.run_chart_of_parameter(param_id, t_from, t_to, machine_id, product_id)
    # Return the RunChartOut in the standard envelope with its query ID and counts.
    return Envelope(data=RunChartOut(**out.data), meta=build_meta(out.query_id, out.counts))


# Declare a POST route at /{param_id}/pre-control/log that returns the result in the standard envelope.
@zscore_router.post("/{param_id}/pre-control/log", response_model=Envelope[PreControlOut], status_code=201)
# Define the function post_pre_control_log that handles this request, with these inputs from the address.
async def post_pre_control_log(
    # Read the parameter ID from the address.
    param_id: int,
    # Read the start of the time window, sent as 'from'.
    from_: datetime = Query(alias="from"),
    # Read the end of the time window.
    to: datetime = Query(),
    # Read the machine ID, which must not be empty.
    machine_id: str = Query(min_length=1),
    # Read the product ID, which must not be empty.
    product_id: str = Query(min_length=1),
    # Require an operator or someone above them, and read who it is.
    actor: tuple[str, str] = Depends(require_operator_or_above),
# Close the inputs and say the answer is a PreControlOut inside an Envelope.
) -> Envelope[PreControlOut]:
    # Explain in a note that this route evaluates the window and logs its decisions, with the user in the audit.
    """Evaluate the window and write its decisions to the pre-control decision log (bound parameters, audited with the user).
    Role operator or above (X-User, X-Role). CTRL_SIGNAL is never written."""
    # Convert both times to UTC and remove the time zone.
    t_from, t_to = to_utc(from_).replace(tzinfo=None), to_utc(to).replace(tzinfo=None)
    # Check that the start is before the end.
    if not t_from < t_to:
        # If not, stop with an error saying the start must be before the end.
        raise InvalidInput("'from' must be before 'to'")
    # Evaluate the window and write its decisions to the pre-control log.
    out = await svc.log_pre_control_decisions(param_id, t_from, t_to, machine_id, product_id, actor[0])
    # Write an audit entry saying who logged the decisions,
    await audit(Actor(actor[0], actor[1]), "PRECONTROL_LOGGED", "PARAMETER", param_id,
                # with the number of decisions and the time window.
                {"n_decisions": out.data["n_logged"], "from": t_from.isoformat(), "to": t_to.isoformat()}, out.query_id)
    # Return the result in the standard envelope with its query ID and counts.
    return Envelope(data=PreControlOut(**out.data), meta=build_meta(out.query_id, out.counts))


# Declare a GET route at /{param_id}/pre-control that returns the result in the standard envelope.
@zscore_router.get("/{param_id}/pre-control", response_model=Envelope[PreControlOut])
# Define the function get_pre_control that handles this request, with these inputs from the address.
async def get_pre_control(
    # Read the parameter ID from the address.
    param_id: int,
    # Read the start of the time window, sent as 'from'.
    from_: datetime = Query(alias="from"),
    # Read the end of the time window.
    to: datetime = Query(),
    # Read the machine ID, which must not be empty.
    machine_id: str = Query(min_length=1),
    # Read the product ID, which must not be empty.
    product_id: str = Query(min_length=1),
    # Read an optional lower specification limit typed by the person, used for this request only.
    lsl: float | None = Query(default=None, allow_inf_nan=False, description="specification limit typed by the person, used for this request only; nothing is saved"),
    # Read an optional upper specification limit typed by the person, used for this request only.
    usl: float | None = Query(default=None, allow_inf_nan=False, description="specification limit typed by the person, used for this request only; nothing is saved"),
# Close the inputs and say the answer is a PreControlOut inside an Envelope.
) -> Envelope[PreControlOut]:
    # Explain in a note that this route gives the stoplight colours and decisions and stores nothing.
    """Pre-control (stoplight) colours and decisions from the specification limits. Nothing is stored."""
    # Import the database helper.
    from app.db import repo
    # Convert both times to UTC and remove the time zone.
    t_from, t_to = to_utc(from_).replace(tzinfo=None), to_utc(to).replace(tzinfo=None)
    # Check that the start is before the end.
    if not t_from < t_to:
        # If not, stop with an error saying the start must be before the end.
        raise InvalidInput("'from' must be before 'to'")
    # Use the typed limits for this request only.
    with repo.typed_limits(param_id, {"LSL": lsl, "USL": usl}):
        # Calculate the pre-control result while those limits are in effect.
        out = await svc.pre_control_of_parameter(param_id, t_from, t_to, machine_id, product_id)
    # Return the PreControlOut in the standard envelope with its query ID and counts.
    return Envelope(data=PreControlOut(**out.data), meta=build_meta(out.query_id, out.counts))


# Declare a GET route at /{param_id}/gauge-stability that returns the result in the standard envelope.
@zscore_router.get("/{param_id}/gauge-stability", response_model=Envelope[ReadingsStabilityOut])
# Define the function get_gauge_stability that handles this request, with these inputs from the address.
async def get_gauge_stability(
    # Read the parameter ID from the address.
    param_id: int,
    # Read the start of the time window, sent as 'from'.
    from_: datetime = Query(alias="from"),
    # Read the end of the time window.
    to: datetime = Query(),
    # Read the machine ID, which must not be empty.
    machine_id: str = Query(min_length=1),
    # Read the product ID, which must not be empty.
    product_id: str = Query(min_length=1),
    # Read whether drifting readings should be drawn with wide lines, which is then not a gauge check.
    widen_drift: bool = Query(default=False, description="readings that drift are drawn with wide lines (mean +/- 3 s); the drawing is then not a gauge check"),
# Close the inputs and say the answer is a ReadingsStabilityOut inside an Envelope.
) -> Envelope[ReadingsStabilityOut]:
    # Explain in a note that readings in the window are treated as repeated readings of one master part and nothing is stored.
    """Gauge stability of the window's readings, treated as repeated readings of one master part (the parameter's TARGET is its reference value when set).
    Read only: nothing is stored."""
    # Convert both times to UTC and remove the time zone.
    t_from, t_to = to_utc(from_).replace(tzinfo=None), to_utc(to).replace(tzinfo=None)
    # Check that the start is before the end.
    if not t_from < t_to:
        # If not, stop with an error saying the start must be before the end.
        raise InvalidInput("'from' must be before 'to'")
    # Ask the service to calculate the result with gauge_stability_of_parameter.
    out = await svc.gauge_stability_of_parameter(param_id, t_from, t_to, machine_id, product_id)
    # Check whether wide lines were requested.
    if widen_drift:
        # Import the wide-limits helper.
        from app.spc import drift_limits
        # Import the check for readings that follow each other.
        from app.spc.charts_variables import autocorrelation_check
        # Check how strongly each reading follows the previous one.
        r1, linked = autocorrelation_check([p["value"] for p in out.data["points"]])
        # If they are strongly and positively linked, do the next line.
        if linked and r1 > 0:
            # Widen the gauge lines.
            drift_limits.widen_gauge(out.data)
    # Return the ReadingsStabilityOut in the standard envelope with its query ID and counts.
    return Envelope(data=ReadingsStabilityOut(**out.data), meta=build_meta(out.query_id, out.counts))


# Declare a GET route at /{param_id}/sigma/pooled that returns the result in the standard envelope.
@zscore_router.get("/{param_id}/sigma/pooled", response_model=Envelope[PooledOut])
# Define the function get_pooled_sigma that handles this request, with these inputs from the address.
async def get_pooled_sigma(
    # Read the parameter ID from the address.
    param_id: int,
    # Read the start of the time window, sent as 'from'.
    from_: datetime = Query(alias="from"),
    # Read the end of the time window.
    to: datetime = Query(),
    # Read the machine ID, which must not be empty.
    machine_id: str = Query(min_length=1),
    # Read the product ID, which must not be empty.
    product_id: str = Query(min_length=1),
    # Read the optional number of readings per subgroup.
    subgroup_size: int | None = Query(default=None, ge=1, description="readings per subgroup"),
    # Read the optional length of a subgroup in seconds.
    subgroup_seconds: int | None = Query(default=None, ge=1, description="subgroup length in seconds"),
# Close the inputs and say the answer is a PooledOut inside an Envelope.
) -> Envelope[PooledOut]:
    # Convert both times to UTC and remove the time zone.
    t_from, t_to = to_utc(from_).replace(tzinfo=None), to_utc(to).replace(tzinfo=None)
    # Check that the start is before the end.
    if not t_from < t_to:
        # If not, stop with an error saying the start must be before the end.
        raise InvalidInput("'from' must be before 'to'")
    # Ask the service to calculate the result with pooled_of_parameter.
    out = await svc.pooled_of_parameter(param_id, subgroup_size, subgroup_seconds, t_from, t_to, machine_id, product_id)
    # Return the PooledOut in the standard envelope with its query ID and counts.
    return Envelope(data=PooledOut(**out.data), meta=build_meta(out.query_id, out.counts))


# Declare a GET route at /{param_id}/stats/grand-mean that returns the result in the standard envelope.
@router.get("/{param_id}/stats/grand-mean", response_model=Envelope[GrandMeanOut])
# Define the function get_grand_mean that handles this request, with these inputs from the address.
async def get_grand_mean(
    # Read the parameter ID from the address.
    param_id: int,
    # Read the start of the time window, sent as 'from'.
    from_: datetime = Query(alias="from"),
    # Read the end of the time window.
    to: datetime = Query(),
    # Read the machine ID, which must not be empty.
    machine_id: str = Query(min_length=1),
    # Read the product ID, which must not be empty.
    product_id: str = Query(min_length=1),
    # Read the optional number of readings per subgroup.
    subgroup_size: int | None = Query(default=None, ge=1, description="readings per subgroup"),
    # Read the optional length of a subgroup in seconds.
    subgroup_seconds: int | None = Query(default=None, ge=1, description="subgroup length in seconds"),
# Close the inputs and say the answer is a GrandMeanOut inside an Envelope.
) -> Envelope[GrandMeanOut]:
    # Convert both times to UTC and remove the time zone.
    t_from, t_to = to_utc(from_).replace(tzinfo=None), to_utc(to).replace(tzinfo=None)
    # Check that the start is before the end.
    if not t_from < t_to:
        # If not, stop with an error saying the start must be before the end.
        raise InvalidInput("'from' must be before 'to'")
    # Ask the service to calculate the result with grand_mean_of_parameter.
    out = await svc.grand_mean_of_parameter(param_id, subgroup_size, subgroup_seconds, t_from, t_to, machine_id, product_id)
    # Return the GrandMeanOut in the standard envelope with its query ID and counts.
    return Envelope(data=GrandMeanOut(**out.data), meta=build_meta(out.query_id, out.counts))


# Declare a GET route at /{param_id}/stats/mean-ci that returns the result in the standard envelope.
@router.get("/{param_id}/stats/mean-ci", response_model=Envelope[MeanCiOut])
# Define the function get_mean_ci that handles this request, with these inputs from the address.
async def get_mean_ci(
    # Read the parameter ID from the address.
    param_id: int,
    # Read the start of the time window, sent as 'from'.
    from_: datetime = Query(alias="from"),
    # Read the end of the time window.
    to: datetime = Query(),
    # Read the machine ID, which must not be empty.
    machine_id: str = Query(min_length=1),
    # Read the product ID, which must not be empty.
    product_id: str = Query(min_length=1),
    # Read the confidence level as a fraction, for example 0.95 and not 95.
    confidence: float = Query(default=0.95, description="two-sided confidence level as a fraction, 0 < c < 1 (0.95, not 95)"),
# Close the inputs and say the answer is a MeanCiOut inside an Envelope.
) -> Envelope[MeanCiOut]:
    # Convert both times to UTC and remove the time zone.
    t_from, t_to = to_utc(from_).replace(tzinfo=None), to_utc(to).replace(tzinfo=None)
    # Check that the start is before the end.
    if not t_from < t_to:
        # If not, stop with an error saying the start must be before the end.
        raise InvalidInput("'from' must be before 'to'")
    # Check that the confidence level is a valid fraction.
    check_confidence(confidence)
    # Ask the service to calculate the result with mean_ci_of_parameter.
    out = await svc.mean_ci_of_parameter(param_id, confidence, t_from, t_to, machine_id, product_id)
    # Return the MeanCiOut in the standard envelope with its query ID and counts.
    return Envelope(data=MeanCiOut(**out.data), meta=build_meta(out.query_id, out.counts))


# Declare a GET route at /{param_id}/stats/sigma-ci that returns the result in the standard envelope.
@router.get("/{param_id}/stats/sigma-ci", response_model=Envelope[SigmaCiOut])
# Define the function get_sigma_ci that handles this request, with these inputs from the address.
async def get_sigma_ci(
    # Read the parameter ID from the address.
    param_id: int,
    # Read the start of the time window, sent as 'from'.
    from_: datetime = Query(alias="from"),
    # Read the end of the time window.
    to: datetime = Query(),
    # Read the machine ID, which must not be empty.
    machine_id: str = Query(min_length=1),
    # Read the product ID, which must not be empty.
    product_id: str = Query(min_length=1),
    # Read the confidence level as a fraction, for example 0.95 and not 95.
    confidence: float = Query(default=0.95, description="two-sided confidence level as a fraction, 0 < c < 1 (0.95, not 95)"),
# Close the inputs and say the answer is a SigmaCiOut inside an Envelope.
) -> Envelope[SigmaCiOut]:
    # Convert both times to UTC and remove the time zone.
    t_from, t_to = to_utc(from_).replace(tzinfo=None), to_utc(to).replace(tzinfo=None)
    # Check that the start is before the end.
    if not t_from < t_to:
        # If not, stop with an error saying the start must be before the end.
        raise InvalidInput("'from' must be before 'to'")
    # Check that the confidence level is a valid fraction.
    check_confidence(confidence)
    # Ask the service to calculate the result with sigma_ci_of_parameter.
    out = await svc.sigma_ci_of_parameter(param_id, confidence, t_from, t_to, machine_id, product_id)
    # Return the SigmaCiOut in the standard envelope with its query ID and counts.
    return Envelope(data=SigmaCiOut(**out.data), meta=build_meta(out.query_id, out.counts))


# Declare a GET route at /{param_id}/stats/tolerance-interval that returns the result in the standard envelope.
@router.get("/{param_id}/stats/tolerance-interval", response_model=Envelope[TolOut])
# Define the function get_tolerance_interval that handles this request, with these inputs from the address.
async def get_tolerance_interval(
    # Read the parameter ID from the address.
    param_id: int,
    # Read the start of the time window, sent as 'from'.
    from_: datetime = Query(alias="from"),
    # Read the end of the time window.
    to: datetime = Query(),
    # Read the machine ID, which must not be empty.
    machine_id: str = Query(min_length=1),
    # Read the product ID, which must not be empty.
    product_id: str = Query(min_length=1),
    # Read the share of the population to cover, as a fraction such as 0.99.
    coverage: float = Query(default=0.99, description="proportion P of the population, a fraction (0.99, not 99)"),
    # Read the confidence level as a fraction, for example 0.95.
    confidence: float = Query(default=0.95, description="confidence gamma, a fraction (0.95, not 95)"),
    # Read the method: auto, howe, exact or distribution free.
    method: Literal["auto", "howe", "exact", "distribution_free"] = Query(default="auto", description="auto: exact for n < 30, Howe from 30; distribution_free needs n >= 473 at P 0.99 / gamma 0.95"),
# Close the inputs and say the answer is a TolOut inside an Envelope.
) -> Envelope[TolOut]:
    # Convert both times to UTC and remove the time zone.
    t_from, t_to = to_utc(from_).replace(tzinfo=None), to_utc(to).replace(tzinfo=None)
    # Check that the start is before the end.
    if not t_from < t_to:
        # If not, stop with an error saying the start must be before the end.
        raise InvalidInput("'from' must be before 'to'")
    # Check that the coverage is a valid fraction.
    check_confidence(coverage, "coverage", 0.99)
    # Check that the confidence is a valid fraction.
    check_confidence(confidence, "confidence", 0.95)
    # Ask the service to calculate the result with tolerance_interval_of_parameter.
    out = await svc.tolerance_interval_of_parameter(param_id, coverage, confidence, method, t_from, t_to, machine_id, product_id)
    # Return the TolOut in the standard envelope with its query ID and counts.
    return Envelope(data=TolOut(**out.data), meta=build_meta(out.query_id, out.counts))


# Declare a GET route at /{param_id}/stats/prediction-interval that returns the result in the standard envelope.
@router.get("/{param_id}/stats/prediction-interval", response_model=Envelope[PredOut])
# Define the function get_prediction_interval that handles this request, with these inputs from the address.
async def get_prediction_interval(
    # Read the parameter ID from the address.
    param_id: int,
    # Read the start of the time window, sent as 'from'.
    from_: datetime = Query(alias="from"),
    # Read the end of the time window.
    to: datetime = Query(),
    # Read the machine ID, which must not be empty.
    machine_id: str = Query(min_length=1),
    # Read the product ID, which must not be empty.
    product_id: str = Query(min_length=1),
    # Read the confidence level as a fraction, for example 0.95 and not 95.
    confidence: float = Query(default=0.95, description="two-sided confidence level as a fraction, 0 < c < 1 (0.95, not 95)"),
# Close the inputs and say the answer is a PredOut inside an Envelope.
) -> Envelope[PredOut]:
    # Convert both times to UTC and remove the time zone.
    t_from, t_to = to_utc(from_).replace(tzinfo=None), to_utc(to).replace(tzinfo=None)
    # Check that the start is before the end.
    if not t_from < t_to:
        # If not, stop with an error saying the start must be before the end.
        raise InvalidInput("'from' must be before 'to'")
    # Check that the confidence level is a valid fraction.
    check_confidence(confidence)
    # Ask the service to calculate the result with prediction_interval_of_parameter.
    out = await svc.prediction_interval_of_parameter(param_id, confidence, t_from, t_to, machine_id, product_id)
    # Return the PredOut in the standard envelope with its query ID and counts.
    return Envelope(data=PredOut(**out.data), meta=build_meta(out.query_id, out.counts))
