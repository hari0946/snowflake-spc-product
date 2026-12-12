from datetime import datetime
from typing import Annotated, Literal

from fastapi import APIRouter, Depends, Query, Request
from pydantic import Field

from app.audit import Actor, audit
from app.api.auth import require_operator_or_above
from app.errors import InvalidInput, MixedUnits
from app.meta import build_meta
from app.models.msa import ReadingsStabilityOut
from app.models.basic_stats import (CvOut, GrandMeanOut, KurtOut, MadOut, MeanCiOut, MeanOut, MedianOut, ModeOut, MrOut, PercentileOut, PooledOut, PopVarOut, PredOut, QuartileOut, RangeOut, RunChartOut, PreControlOut,
                                    SemOut, SigmaCiOut, TolOut, ZOut,
                                    SkewOut, StdDevOut, VarianceOut)
from app.models.schemas import Envelope, to_utc
from app.responses import ERROR_RESPONSES
from app.services import basic_stats as svc

router = APIRouter(prefix="/api/v1/parameters", tags=["basic-stats"], responses=ERROR_RESPONSES)


def check_confidence(confidence: float, name: str = "confidence", example: float = 0.95) -> float:
    """A level (confidence, coverage) is a fraction strictly between 0 and 1. 95 (a percentage) gets a clear hint."""
    if not (confidence == confidence) or confidence in (float("inf"), float("-inf")):
        raise InvalidInput(f"{name} must be a number between 0 and 1, e.g. {example:g} (got {confidence})")
    if 1.0 < confidence < 100.0 and confidence == int(confidence):
        raise InvalidInput(f"{name} must be a fraction between 0 and 1, e.g. {example:g} for {example * 100:g} % (got {confidence:g}: "
                           f"it looks like a percentage, send {confidence / 100:g})")
    if not 0.0 < confidence < 1.0:
        raise InvalidInput(f"{name} must be strictly between 0 and 1, e.g. {example:g} (got {confidence:g})")
    return confidence


@router.get("/{param_id}/stats/mean", response_model=Envelope[MeanOut])
async def get_mean(
    param_id: int,
    from_: datetime = Query(alias="from"),
    to: datetime = Query(),
    machine_id: str = Query(min_length=1),
    product_id: str = Query(min_length=1),
    target: float | None = Query(default=None, allow_inf_nan=False,
                                 description="Target for this call only (not stored); overrides the stored TARGET"),
) -> Envelope[MeanOut]:
    t_from, t_to = to_utc(from_).replace(tzinfo=None), to_utc(to).replace(tzinfo=None)
    if not t_from < t_to:
        raise InvalidInput("'from' must be before 'to'")
    out = await svc.mean_of_parameter(param_id, t_from, t_to, machine_id, product_id, target)
    return Envelope(data=MeanOut(**out.data), meta=build_meta(out.query_id, out.counts))


@router.get("/{param_id}/stats/median", response_model=Envelope[MedianOut])
async def get_median(
    param_id: int,
    from_: datetime = Query(alias="from"),
    to: datetime = Query(),
    machine_id: str = Query(min_length=1),
    product_id: str = Query(min_length=1),
) -> Envelope[MedianOut]:
    t_from, t_to = to_utc(from_).replace(tzinfo=None), to_utc(to).replace(tzinfo=None)
    if not t_from < t_to:
        raise InvalidInput("'from' must be before 'to'")
    out = await svc.median_of_parameter(param_id, t_from, t_to, machine_id, product_id)
    return Envelope(data=MedianOut(**out.data), meta=build_meta(out.query_id, out.counts))


@router.get("/{param_id}/stats/mode", response_model=Envelope[ModeOut])
async def get_mode(
    param_id: int,
    from_: datetime = Query(alias="from"),
    to: datetime = Query(),
    machine_id: str = Query(min_length=1),
    product_id: str = Query(min_length=1),
) -> Envelope[ModeOut]:
    t_from, t_to = to_utc(from_).replace(tzinfo=None), to_utc(to).replace(tzinfo=None)
    if not t_from < t_to:
        raise InvalidInput("'from' must be before 'to'")
    out = await svc.mode_of_parameter(param_id, t_from, t_to, machine_id, product_id)
    return Envelope(data=ModeOut(**out.data), meta=build_meta(out.query_id, out.counts))


@router.get("/{param_id}/stats/range", response_model=Envelope[RangeOut])
async def get_range(
    request: Request,
    param_id: int,
    by: Literal["subgroup", "all"] = Query(),
    from_: datetime = Query(alias="from"),
    to: datetime = Query(),
    machine_id: str = Query(min_length=1),
    product_id: str = Query(min_length=1),
    subgroup_size: int | None = Query(default=None, ge=1, description="by=subgroup: readings per subgroup"),
    subgroup_seconds: int | None = Query(default=None, ge=1, description="by=subgroup: subgroup length in seconds"),
) -> Envelope[RangeOut]:
    keys = [k for k, _ in request.query_params.multi_items()]
    if any(k in ("param_id", "param_ids", "parameter_id", "parameter_ids", "parameters") for k in keys) or len(keys) != len(set(keys)):
        raise MixedUnits("one parameter per request: a range across different parameters or units is meaningless")
    t_from, t_to = to_utc(from_).replace(tzinfo=None), to_utc(to).replace(tzinfo=None)
    if not t_from < t_to:
        raise InvalidInput("'from' must be before 'to'")
    out = await svc.range_of_parameter(param_id, by, subgroup_size, subgroup_seconds, t_from, t_to, machine_id, product_id)
    return Envelope(data=RangeOut(**out.data), meta=build_meta(out.query_id, out.counts))


@router.get("/{param_id}/stats/variance", response_model=Envelope[VarianceOut])
async def get_variance(
    param_id: int,
    from_: datetime = Query(alias="from"),
    to: datetime = Query(),
    machine_id: str = Query(min_length=1),
    product_id: str = Query(min_length=1),
) -> Envelope[VarianceOut]:
    t_from, t_to = to_utc(from_).replace(tzinfo=None), to_utc(to).replace(tzinfo=None)
    if not t_from < t_to:
        raise InvalidInput("'from' must be before 'to'")
    out = await svc.variance_of_parameter(param_id, t_from, t_to, machine_id, product_id)
    return Envelope(data=VarianceOut(**out.data), meta=build_meta(out.query_id, out.counts))


@router.get("/{param_id}/stats/stddev", response_model=Envelope[StdDevOut], response_model_exclude_unset=True)
async def get_stddev(
    param_id: int,
    from_: datetime = Query(alias="from"),
    to: datetime = Query(),
    machine_id: str = Query(min_length=1),
    product_id: str = Query(min_length=1),
    include_unbiased: bool = Query(default=False, description="adds s / c4(n); omitted otherwise"),
) -> Envelope[StdDevOut]:
    t_from, t_to = to_utc(from_).replace(tzinfo=None), to_utc(to).replace(tzinfo=None)
    if not t_from < t_to:
        raise InvalidInput("'from' must be before 'to'")
    out = await svc.stddev_of_parameter(param_id, t_from, t_to, machine_id, product_id, include_unbiased)
    return Envelope(data=StdDevOut(**out.data), meta=build_meta(out.query_id, out.counts))


@router.get("/{param_id}/stats/population-variance", response_model=Envelope[PopVarOut])
async def get_population_variance(
    param_id: int,
    from_: datetime = Query(alias="from"),
    to: datetime = Query(),
    machine_id: str = Query(min_length=1),
    product_id: str = Query(min_length=1),
) -> Envelope[PopVarOut]:
    t_from, t_to = to_utc(from_).replace(tzinfo=None), to_utc(to).replace(tzinfo=None)
    if not t_from < t_to:
        raise InvalidInput("'from' must be before 'to'")
    out = await svc.population_variance_of_parameter(param_id, t_from, t_to, machine_id, product_id)
    return Envelope(data=PopVarOut(**out.data), meta=build_meta(out.query_id, out.counts))


@router.get("/{param_id}/stats/sem", response_model=Envelope[SemOut])
async def get_sem(
    param_id: int,
    from_: datetime = Query(alias="from"),
    to: datetime = Query(),
    machine_id: str = Query(min_length=1),
    product_id: str = Query(min_length=1),
) -> Envelope[SemOut]:
    t_from, t_to = to_utc(from_).replace(tzinfo=None), to_utc(to).replace(tzinfo=None)
    if not t_from < t_to:
        raise InvalidInput("'from' must be before 'to'")
    out = await svc.sem_of_parameter(param_id, t_from, t_to, machine_id, product_id)
    return Envelope(data=SemOut(**out.data), meta=build_meta(out.query_id, out.counts))


@router.get("/{param_id}/stats/cv", response_model=Envelope[CvOut])
async def get_cv(
    param_id: int,
    from_: datetime = Query(alias="from"),
    to: datetime = Query(),
    machine_id: str = Query(min_length=1),
    product_id: str = Query(min_length=1),
) -> Envelope[CvOut]:
    t_from, t_to = to_utc(from_).replace(tzinfo=None), to_utc(to).replace(tzinfo=None)
    if not t_from < t_to:
        raise InvalidInput("'from' must be before 'to'")
    out = await svc.cv_of_parameter(param_id, t_from, t_to, machine_id, product_id)
    return Envelope(data=CvOut(**out.data), meta=build_meta(out.query_id, out.counts))


@router.get("/{param_id}/stats/skewness", response_model=Envelope[SkewOut])
async def get_skewness(
    param_id: int,
    from_: datetime = Query(alias="from"),
    to: datetime = Query(),
    machine_id: str = Query(min_length=1),
    product_id: str = Query(min_length=1),
) -> Envelope[SkewOut]:
    t_from, t_to = to_utc(from_).replace(tzinfo=None), to_utc(to).replace(tzinfo=None)
    if not t_from < t_to:
        raise InvalidInput("'from' must be before 'to'")
    out = await svc.skewness_of_parameter(param_id, t_from, t_to, machine_id, product_id)
    return Envelope(data=SkewOut(**out.data), meta=build_meta(out.query_id, out.counts))


@router.get("/{param_id}/stats/kurtosis", response_model=Envelope[KurtOut])
async def get_kurtosis(
    param_id: int,
    from_: datetime = Query(alias="from"),
    to: datetime = Query(),
    machine_id: str = Query(min_length=1),
    product_id: str = Query(min_length=1),
) -> Envelope[KurtOut]:
    t_from, t_to = to_utc(from_).replace(tzinfo=None), to_utc(to).replace(tzinfo=None)
    if not t_from < t_to:
        raise InvalidInput("'from' must be before 'to'")
    out = await svc.kurtosis_of_parameter(param_id, t_from, t_to, machine_id, product_id)
    return Envelope(data=KurtOut(**out.data), meta=build_meta(out.query_id, out.counts))


@router.get("/{param_id}/stats/percentile", response_model=Envelope[PercentileOut])
async def get_percentile(
    param_id: int,
    p: Annotated[list[Annotated[float, Field(ge=0, le=100, allow_inf_nan=False)]],
                 Query(min_length=1, description="percentile in [0, 100]; repeat for several, e.g. p=25&p=75")],
    from_: datetime = Query(alias="from"),
    to: datetime = Query(),
    machine_id: str = Query(min_length=1),
    product_id: str = Query(min_length=1),
) -> Envelope[PercentileOut]:
    t_from, t_to = to_utc(from_).replace(tzinfo=None), to_utc(to).replace(tzinfo=None)
    if not t_from < t_to:
        raise InvalidInput("'from' must be before 'to'")
    out = await svc.percentile_of_parameter(param_id, p, t_from, t_to, machine_id, product_id)
    return Envelope(data=PercentileOut(**out.data), meta=build_meta(out.query_id, out.counts))


@router.get("/{param_id}/stats/quartiles", response_model=Envelope[QuartileOut])
async def get_quartiles(
    param_id: int,
    from_: datetime = Query(alias="from"),
    to: datetime = Query(),
    machine_id: str = Query(min_length=1),
    product_id: str = Query(min_length=1),
) -> Envelope[QuartileOut]:
    t_from, t_to = to_utc(from_).replace(tzinfo=None), to_utc(to).replace(tzinfo=None)
    if not t_from < t_to:
        raise InvalidInput("'from' must be before 'to'")
    out = await svc.quartiles_of_parameter(param_id, t_from, t_to, machine_id, product_id)
    return Envelope(data=QuartileOut(**out.data), meta=build_meta(out.query_id, out.counts))


@router.get("/{param_id}/stats/mad", response_model=Envelope[MadOut])
async def get_mad(
    param_id: int,
    from_: datetime = Query(alias="from"),
    to: datetime = Query(),
    machine_id: str = Query(min_length=1),
    product_id: str = Query(min_length=1),
) -> Envelope[MadOut]:
    t_from, t_to = to_utc(from_).replace(tzinfo=None), to_utc(to).replace(tzinfo=None)
    if not t_from < t_to:
        raise InvalidInput("'from' must be before 'to'")
    out = await svc.mad_of_parameter(param_id, t_from, t_to, machine_id, product_id)
    return Envelope(data=MadOut(**out.data), meta=build_meta(out.query_id, out.counts))


zscore_router = APIRouter(prefix="/api/v1/parameters", tags=["basic-stats"], responses=ERROR_RESPONSES)


@zscore_router.get("/{param_id}/zscores", response_model=Envelope[ZOut])
async def get_zscores(
    param_id: int,
    mode: Literal["baseline", "descriptive"] = Query(),
    from_: datetime = Query(alias="from"),
    to: datetime = Query(),
    machine_id: str = Query(min_length=1),
    product_id: str = Query(min_length=1),
    chart_id: int | None = Query(default=None, description="mode=baseline: the chart whose frozen limits are the reference"),
) -> Envelope[ZOut]:
    t_from, t_to = to_utc(from_).replace(tzinfo=None), to_utc(to).replace(tzinfo=None)
    if not t_from < t_to:
        raise InvalidInput("'from' must be before 'to'")
    out = await svc.zscores_of_parameter(param_id, mode, chart_id, t_from, t_to, machine_id, product_id)
    return Envelope(data=ZOut(**out.data), meta=build_meta(out.query_id, out.counts))


@zscore_router.get("/{param_id}/moving-range", response_model=Envelope[MrOut])
async def get_moving_range(
    param_id: int,
    from_: datetime = Query(alias="from"),
    to: datetime = Query(),
    machine_id: str = Query(min_length=1),
    product_id: str = Query(min_length=1),
) -> Envelope[MrOut]:
    t_from, t_to = to_utc(from_).replace(tzinfo=None), to_utc(to).replace(tzinfo=None)
    if not t_from < t_to:
        raise InvalidInput("'from' must be before 'to'")
    out = await svc.moving_range_of_parameter(param_id, t_from, t_to, machine_id, product_id)
    return Envelope(data=MrOut(**out.data), meta=build_meta(out.query_id, out.counts))


@zscore_router.get("/{param_id}/run-chart", response_model=Envelope[RunChartOut])
async def get_run_chart(
    param_id: int,
    from_: datetime = Query(alias="from"),
    to: datetime = Query(),
    machine_id: str = Query(min_length=1),
    product_id: str = Query(min_length=1),
) -> Envelope[RunChartOut]:
    """Readings in time order around their median with the runs test (no control limits)."""
    t_from, t_to = to_utc(from_).replace(tzinfo=None), to_utc(to).replace(tzinfo=None)
    if not t_from < t_to:
        raise InvalidInput("'from' must be before 'to'")
    out = await svc.run_chart_of_parameter(param_id, t_from, t_to, machine_id, product_id)
    return Envelope(data=RunChartOut(**out.data), meta=build_meta(out.query_id, out.counts))


@zscore_router.post("/{param_id}/pre-control/log", response_model=Envelope[PreControlOut], status_code=201)
async def post_pre_control_log(
    param_id: int,
    from_: datetime = Query(alias="from"),
    to: datetime = Query(),
    machine_id: str = Query(min_length=1),
    product_id: str = Query(min_length=1),
    actor: tuple[str, str] = Depends(require_operator_or_above),
) -> Envelope[PreControlOut]:
    """Evaluate the window and write its decisions to the pre-control decision log (bound parameters, audited with the user).
    Role operator or above (X-User, X-Role). CTRL_SIGNAL is never written."""
    t_from, t_to = to_utc(from_).replace(tzinfo=None), to_utc(to).replace(tzinfo=None)
    if not t_from < t_to:
        raise InvalidInput("'from' must be before 'to'")
    out = await svc.log_pre_control_decisions(param_id, t_from, t_to, machine_id, product_id, actor[0])
    await audit(Actor(actor[0], actor[1]), "PRECONTROL_LOGGED", "PARAMETER", param_id,
                {"n_decisions": out.data["n_logged"], "from": t_from.isoformat(), "to": t_to.isoformat()}, out.query_id)
    return Envelope(data=PreControlOut(**out.data), meta=build_meta(out.query_id, out.counts))


@zscore_router.get("/{param_id}/pre-control", response_model=Envelope[PreControlOut])
async def get_pre_control(
    param_id: int,
    from_: datetime = Query(alias="from"),
    to: datetime = Query(),
    machine_id: str = Query(min_length=1),
    product_id: str = Query(min_length=1),
    lsl: float | None = Query(default=None, allow_inf_nan=False, description="specification limit typed by the person, used for this request only; nothing is saved"),
    usl: float | None = Query(default=None, allow_inf_nan=False, description="specification limit typed by the person, used for this request only; nothing is saved"),
) -> Envelope[PreControlOut]:
    """Pre-control (stoplight) colours and decisions from the specification limits. Nothing is stored."""
    from app.db import repo
    t_from, t_to = to_utc(from_).replace(tzinfo=None), to_utc(to).replace(tzinfo=None)
    if not t_from < t_to:
        raise InvalidInput("'from' must be before 'to'")
    with repo.typed_limits(param_id, {"LSL": lsl, "USL": usl}):
        out = await svc.pre_control_of_parameter(param_id, t_from, t_to, machine_id, product_id)
    return Envelope(data=PreControlOut(**out.data), meta=build_meta(out.query_id, out.counts))


@zscore_router.get("/{param_id}/gauge-stability", response_model=Envelope[ReadingsStabilityOut])
async def get_gauge_stability(
    param_id: int,
    from_: datetime = Query(alias="from"),
    to: datetime = Query(),
    machine_id: str = Query(min_length=1),
    product_id: str = Query(min_length=1),
    widen_drift: bool = Query(default=False, description="readings that drift are drawn with wide lines (mean +/- 3 s); the drawing is then not a gauge check"),
) -> Envelope[ReadingsStabilityOut]:
    """Gauge stability of the window's readings, treated as repeated readings of one master part (the parameter's TARGET is its reference value when set).
    Read only: nothing is stored."""
    t_from, t_to = to_utc(from_).replace(tzinfo=None), to_utc(to).replace(tzinfo=None)
    if not t_from < t_to:
        raise InvalidInput("'from' must be before 'to'")
    out = await svc.gauge_stability_of_parameter(param_id, t_from, t_to, machine_id, product_id)
    if widen_drift:
        from app.spc import drift_limits
        from app.spc.charts_variables import autocorrelation_check
        r1, linked = autocorrelation_check([p["value"] for p in out.data["points"]])
        if linked and r1 > 0:
            drift_limits.widen_gauge(out.data)
    return Envelope(data=ReadingsStabilityOut(**out.data), meta=build_meta(out.query_id, out.counts))


@zscore_router.get("/{param_id}/sigma/pooled", response_model=Envelope[PooledOut])
async def get_pooled_sigma(
    param_id: int,
    from_: datetime = Query(alias="from"),
    to: datetime = Query(),
    machine_id: str = Query(min_length=1),
    product_id: str = Query(min_length=1),
    subgroup_size: int | None = Query(default=None, ge=1, description="readings per subgroup"),
    subgroup_seconds: int | None = Query(default=None, ge=1, description="subgroup length in seconds"),
) -> Envelope[PooledOut]:
    t_from, t_to = to_utc(from_).replace(tzinfo=None), to_utc(to).replace(tzinfo=None)
    if not t_from < t_to:
        raise InvalidInput("'from' must be before 'to'")
    out = await svc.pooled_of_parameter(param_id, subgroup_size, subgroup_seconds, t_from, t_to, machine_id, product_id)
    return Envelope(data=PooledOut(**out.data), meta=build_meta(out.query_id, out.counts))


@router.get("/{param_id}/stats/grand-mean", response_model=Envelope[GrandMeanOut])
async def get_grand_mean(
    param_id: int,
    from_: datetime = Query(alias="from"),
    to: datetime = Query(),
    machine_id: str = Query(min_length=1),
    product_id: str = Query(min_length=1),
    subgroup_size: int | None = Query(default=None, ge=1, description="readings per subgroup"),
    subgroup_seconds: int | None = Query(default=None, ge=1, description="subgroup length in seconds"),
) -> Envelope[GrandMeanOut]:
    t_from, t_to = to_utc(from_).replace(tzinfo=None), to_utc(to).replace(tzinfo=None)
    if not t_from < t_to:
        raise InvalidInput("'from' must be before 'to'")
    out = await svc.grand_mean_of_parameter(param_id, subgroup_size, subgroup_seconds, t_from, t_to, machine_id, product_id)
    return Envelope(data=GrandMeanOut(**out.data), meta=build_meta(out.query_id, out.counts))


@router.get("/{param_id}/stats/mean-ci", response_model=Envelope[MeanCiOut])
async def get_mean_ci(
    param_id: int,
    from_: datetime = Query(alias="from"),
    to: datetime = Query(),
    machine_id: str = Query(min_length=1),
    product_id: str = Query(min_length=1),
    confidence: float = Query(default=0.95, description="two-sided confidence level as a fraction, 0 < c < 1 (0.95, not 95)"),
) -> Envelope[MeanCiOut]:
    t_from, t_to = to_utc(from_).replace(tzinfo=None), to_utc(to).replace(tzinfo=None)
    if not t_from < t_to:
        raise InvalidInput("'from' must be before 'to'")
    check_confidence(confidence)
    out = await svc.mean_ci_of_parameter(param_id, confidence, t_from, t_to, machine_id, product_id)
    return Envelope(data=MeanCiOut(**out.data), meta=build_meta(out.query_id, out.counts))


@router.get("/{param_id}/stats/sigma-ci", response_model=Envelope[SigmaCiOut])
async def get_sigma_ci(
    param_id: int,
    from_: datetime = Query(alias="from"),
    to: datetime = Query(),
    machine_id: str = Query(min_length=1),
    product_id: str = Query(min_length=1),
    confidence: float = Query(default=0.95, description="two-sided confidence level as a fraction, 0 < c < 1 (0.95, not 95)"),
) -> Envelope[SigmaCiOut]:
    t_from, t_to = to_utc(from_).replace(tzinfo=None), to_utc(to).replace(tzinfo=None)
    if not t_from < t_to:
        raise InvalidInput("'from' must be before 'to'")
    check_confidence(confidence)
    out = await svc.sigma_ci_of_parameter(param_id, confidence, t_from, t_to, machine_id, product_id)
    return Envelope(data=SigmaCiOut(**out.data), meta=build_meta(out.query_id, out.counts))


@router.get("/{param_id}/stats/tolerance-interval", response_model=Envelope[TolOut])
async def get_tolerance_interval(
    param_id: int,
    from_: datetime = Query(alias="from"),
    to: datetime = Query(),
    machine_id: str = Query(min_length=1),
    product_id: str = Query(min_length=1),
    coverage: float = Query(default=0.99, description="proportion P of the population, a fraction (0.99, not 99)"),
    confidence: float = Query(default=0.95, description="confidence gamma, a fraction (0.95, not 95)"),
    method: Literal["auto", "howe", "exact", "distribution_free"] = Query(default="auto", description="auto: exact for n < 30, Howe from 30; distribution_free needs n >= 473 at P 0.99 / gamma 0.95"),
) -> Envelope[TolOut]:
    t_from, t_to = to_utc(from_).replace(tzinfo=None), to_utc(to).replace(tzinfo=None)
    if not t_from < t_to:
        raise InvalidInput("'from' must be before 'to'")
    check_confidence(coverage, "coverage", 0.99)
    check_confidence(confidence, "confidence", 0.95)
    out = await svc.tolerance_interval_of_parameter(param_id, coverage, confidence, method, t_from, t_to, machine_id, product_id)
    return Envelope(data=TolOut(**out.data), meta=build_meta(out.query_id, out.counts))


@router.get("/{param_id}/stats/prediction-interval", response_model=Envelope[PredOut])
async def get_prediction_interval(
    param_id: int,
    from_: datetime = Query(alias="from"),
    to: datetime = Query(),
    machine_id: str = Query(min_length=1),
    product_id: str = Query(min_length=1),
    confidence: float = Query(default=0.95, description="two-sided confidence level as a fraction, 0 < c < 1 (0.95, not 95)"),
) -> Envelope[PredOut]:
    t_from, t_to = to_utc(from_).replace(tzinfo=None), to_utc(to).replace(tzinfo=None)
    if not t_from < t_to:
        raise InvalidInput("'from' must be before 'to'")
    check_confidence(confidence)
    out = await svc.prediction_interval_of_parameter(param_id, confidence, t_from, t_to, machine_id, product_id)
    return Envelope(data=PredOut(**out.data), meta=build_meta(out.query_id, out.counts))
