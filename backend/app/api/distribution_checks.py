from datetime import datetime
from typing import Literal

from fastapi import APIRouter, Query

from app.errors import InvalidInput
from app.meta import build_meta
from app.models import distribution as M
from app.models.schemas import Envelope, to_utc
from app.responses import ERROR_RESPONSES
from app.services import distribution as svc

router = APIRouter(prefix="/api/v1/parameters", tags=["distribution"], responses=ERROR_RESPONSES)
analysis = APIRouter(prefix="/api/v1/analysis", tags=["distribution"], responses=ERROR_RESPONSES)


def _w(from_: datetime, to: datetime):
    a, b = to_utc(from_).replace(tzinfo=None), to_utc(to).replace(tzinfo=None)
    if not a < b:
        raise InvalidInput("'from' must be before 'to'")
    return a, b


def _env(model, out):
    return Envelope(data=model(**out.data), meta=build_meta(out.query_id, out.counts))


@router.get("/{param_id}/histogram", response_model=Envelope[M.HistogramOut])
async def get_histogram(param_id: int, from_: datetime = Query(alias="from"), to: datetime = Query(), machine_id: str | None = Query(default=None, min_length=1),
                        product_id: str | None = Query(default=None, min_length=1), bins: str = Query(default="auto", pattern=r"^(auto|[1-9][0-9]*)$")):
    a, b = _w(from_, to)
    return _env(M.HistogramOut, await svc.histogram(param_id, a, b, machine_id, product_id, bins))


@router.get("/{param_id}/boxplot", response_model=Envelope[M.BoxplotOut])
async def get_boxplot(param_id: int, from_: datetime = Query(alias="from"), to: datetime = Query(), machine_id: str | None = Query(default=None, min_length=1),
                      product_id: str | None = Query(default=None, min_length=1), group_by: Literal["machine", "shift", "operator", "none"] = Query(default="none")):
    a, b = _w(from_, to)
    return _env(M.BoxplotOut, await svc.boxplot(param_id, a, b, machine_id, product_id, group_by))


@router.get("/{param_id}/normality", response_model=Envelope[M.NormalityOut])
async def get_normality(param_id: int, from_: datetime = Query(alias="from"), to: datetime = Query(), machine_id: str | None = Query(default=None, min_length=1),
                        product_id: str | None = Query(default=None, min_length=1), tests: str | None = Query(default=None, description="comma list of shapiro, anderson, dagostino, jarque_bera, lilliefors, ryan_joiner; default all")):
    a, b = _w(from_, to)
    return _env(M.NormalityOut, await svc.normality(param_id, a, b, machine_id, product_id, tests))


@router.get("/{param_id}/probability-plot", response_model=Envelope[M.ProbPlotOut])
async def get_probability_plot(param_id: int, from_: datetime = Query(alias="from"), to: datetime = Query(), machine_id: str | None = Query(default=None, min_length=1),
                               product_id: str | None = Query(default=None, min_length=1), dist: Literal["norm", "lognorm", "weibull_min", "gamma"] = Query(default="norm")):
    a, b = _w(from_, to)
    return _env(M.ProbPlotOut, await svc.probability_plot(param_id, a, b, machine_id, product_id, dist))


@router.post("/{param_id}/distribution-fit", response_model=Envelope[M.DistFitOut])
async def post_distribution_fit(param_id: int, from_: datetime = Query(alias="from"), to: datetime = Query(), machine_id: str | None = Query(default=None, min_length=1),
                                product_id: str | None = Query(default=None, min_length=1)):
    a, b = _w(from_, to)
    return _env(M.DistFitOut, await svc.distribution_fit(param_id, a, b, machine_id, product_id))


@router.get("/{param_id}/outliers/modified-z", response_model=Envelope[M.ModZOut])
async def get_modified_z(param_id: int, from_: datetime = Query(alias="from"), to: datetime = Query(), machine_id: str | None = Query(default=None, min_length=1),
                         product_id: str | None = Query(default=None, min_length=1), threshold: float = Query(default=3.5, ge=3.0, le=5.0)):
    a, b = _w(from_, to)
    return _env(M.ModZOut, await svc.modified_z(param_id, a, b, machine_id, product_id, threshold))


@router.get("/{param_id}/outliers/grubbs", response_model=Envelope[M.GrubbsOut])
async def get_grubbs(param_id: int, from_: datetime = Query(alias="from"), to: datetime = Query(), machine_id: str | None = Query(default=None, min_length=1),
                     product_id: str | None = Query(default=None, min_length=1), alpha: float = Query(default=0.05, gt=0, lt=1),
                     sides: Literal["two", "upper", "lower"] = Query(default="two")):
    a, b = _w(from_, to)
    return _env(M.GrubbsOut, await svc.grubbs_for(param_id, a, b, machine_id, product_id, alpha, sides))


@router.get("/{param_id}/outliers/dixon", response_model=Envelope[M.DixonOut])
async def get_dixon(param_id: int, from_: datetime = Query(alias="from"), to: datetime = Query(), machine_id: str | None = Query(default=None, min_length=1),
                    product_id: str | None = Query(default=None, min_length=1)):
    a, b = _w(from_, to)
    return _env(M.DixonOut, await svc.dixon_for(param_id, a, b, machine_id, product_id, 0.05))


@router.get("/{param_id}/autocorrelation", response_model=Envelope[M.AcfOut])
async def get_autocorrelation(param_id: int, from_: datetime = Query(alias="from"), to: datetime = Query(), machine_id: str | None = Query(default=None, min_length=1),
                              product_id: str | None = Query(default=None, min_length=1), max_lag: int = Query(default=20, ge=1, le=100)):
    a, b = _w(from_, to)
    return _env(M.AcfOut, await svc.autocorrelation(param_id, a, b, machine_id, product_id, max_lag))


@router.get("/{param_id}/independence-test", response_model=Envelope[M.LjungBoxOut])
async def get_independence(param_id: int, from_: datetime = Query(alias="from"), to: datetime = Query(), machine_id: str | None = Query(default=None, min_length=1),
                           product_id: str | None = Query(default=None, min_length=1), lags: int | None = Query(default=None, ge=0), fitted_params: int = Query(default=0, ge=0)):
    a, b = _w(from_, to)
    return _env(M.LjungBoxOut, await svc.independence(param_id, a, b, machine_id, product_id, lags, fitted_params))


@router.get("/{param_id}/runs-test", response_model=Envelope[M.RunsOut])
async def get_runs(param_id: int, from_: datetime = Query(alias="from"), to: datetime = Query(), machine_id: str | None = Query(default=None, min_length=1),
                   product_id: str | None = Query(default=None, min_length=1)):
    a, b = _w(from_, to)
    return _env(M.RunsOut, await svc.runs(param_id, a, b, machine_id, product_id))


@router.get("/{param_id}/trend-test", response_model=Envelope[M.TrendOut])
async def get_trend(param_id: int, from_: datetime = Query(alias="from"), to: datetime = Query(), machine_id: str | None = Query(default=None, min_length=1),
                    product_id: str | None = Query(default=None, min_length=1),
                    seasonal: bool = Query(default=False, description="true declares the readings seasonal: refused, the seasonal test is out of scope")):
    a, b = _w(from_, to)
    return _env(M.TrendOut, await svc.trend(param_id, a, b, machine_id, product_id, seasonal))


@analysis.post("/ks", response_model=Envelope[M.KsOut])
async def post_ks(req: M.KsIn):
    return _env(M.KsOut, await svc.ks(req))


@analysis.post("/chi-square-gof", response_model=Envelope[M.ChiSquareOut])
async def post_chi_square(req: M.ChiSquareIn):
    from app.spc import distribution_checks as dc
    try:
        r = dc.chi_square_goodness_of_fit(req.observed, req.expected, req.expected_proportions, req.n_estimated_params, req.labels)
    except ValueError as e:
        raise InvalidInput(str(e)) from None
    return Envelope(data=M.ChiSquareOut(**r), meta=build_meta("calc", None))


@analysis.post("/outliers/grubbs", response_model=Envelope[M.GrubbsOut])
async def post_grubbs(req: M.OutlierIn):
    return _env(M.GrubbsOut, await svc.grubbs(req))


@analysis.post("/outliers/dixon", response_model=Envelope[M.DixonOut])
async def post_dixon(req: M.DixonIn):
    return _env(M.DixonOut, await svc.dixon(req))
