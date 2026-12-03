from datetime import datetime
from typing import Literal

from fastapi import APIRouter, Query
from pydantic import BaseModel

from app.errors import InvalidInput
from app.meta import build_meta
from app.models import inference as M
from app.models.schemas import Envelope, MetaSeeded, to_utc
from app.models.multivariate import WindowIn
from app.responses import ERROR_RESPONSES
from app.services import inference as svc

router = APIRouter(prefix="/api/v1/analysis", tags=["inference"], responses=ERROR_RESPONSES)
calc = APIRouter(prefix="/api/v1/calculators", tags=["inference"], responses=ERROR_RESPONSES)
quality = APIRouter(prefix="/api/v1/quality", tags=["inference"], responses=ERROR_RESPONSES)


def _env(model, out):
    return Envelope(data=model(**out.data), meta=build_meta(out.query_id, out.counts))


@router.post("/t-test/one-sample", response_model=Envelope[M.TTestOut])
async def post_one_sample(req: M.OneSampleIn):
    return _env(M.TTestOut, await svc.one_sample(req))


@router.post("/t-test/two-sample", response_model=Envelope[M.TwoSampleOut])
async def post_two_sample(req: M.TwoSampleIn):
    return _env(M.TwoSampleOut, await svc.two_sample(req))


@router.post("/t-test/paired", response_model=Envelope[M.PairedOut])
async def post_paired(req: M.PairedIn):
    return _env(M.PairedOut, await svc.paired(req))


@router.post("/variance-test/two-sample", response_model=Envelope[M.FTestOut])
async def post_f_test(req: M.VarianceTestIn):
    return _env(M.FTestOut, await svc.f_test(req))


@router.post("/variance-test/levene", response_model=Envelope[M.LeveneOut])
async def post_levene(req: M.GroupedIn):
    return _env(M.LeveneOut, await svc.levene(req))


@router.post("/variance-test/bartlett", response_model=Envelope[M.BartlettOut])
async def post_bartlett(req: M.GroupedIn):
    return _env(M.BartlettOut, await svc.bartlett(req))


@router.post("/anova/one-way", response_model=Envelope[M.AnovaOut])
async def post_anova(req: M.GroupedIn):
    return _env(M.AnovaOut, await svc.anova(req))


@router.post("/anova/tukey", response_model=Envelope[M.TukeyOut])
async def post_tukey(req: M.GroupedIn):
    return _env(M.TukeyOut, await svc.tukey(req))


class KruskalEnvelope(BaseModel):
    data: M.KruskalOut
    meta: MetaSeeded


@router.post("/kruskal-wallis", response_model=KruskalEnvelope)
async def post_kruskal(req: M.GroupedIn):
    out = await svc.kruskal(req)
    meta = build_meta(out.query_id, out.counts)
    return KruskalEnvelope(data=M.KruskalOut(**out.data), meta=MetaSeeded(**meta.model_dump(), seed=out.data.get("seed")))


@router.post("/mann-whitney", response_model=Envelope[M.MannWhitneyOut])
async def post_mann_whitney(req: M.MannWhitneyIn):
    return _env(M.MannWhitneyOut, await svc.mann_whitney(req))


@router.post("/proportion-test", response_model=Envelope[M.ProportionOut])
async def post_proportion(req: M.ProportionIn):
    return _env(M.ProportionOut, await svc.proportions(req))


@router.post("/chi-square-independence", response_model=Envelope[M.IndependenceOut])
async def post_independence(req: M.IndependenceIn):
    """Takes the contingency table of counts directly (rows x columns); the DimensionSpec form of the prompt is not available."""
    return _env(M.IndependenceOut, await svc.independence(req))


@router.post("/correlation", response_model=Envelope[M.CorrelationOut])
async def post_correlation(req: M.CorrelationIn):
    return _env(M.CorrelationOut, await svc.correlation(req))


@router.get("/correlation-matrix", response_model=Envelope[M.CorrelationMatrixOut])
async def get_correlation_matrix(param_ids: str = Query(description="comma-separated parameter ids"), from_: datetime = Query(alias="from"), to: datetime = Query()):
    try:
        ids = [int(v) for v in param_ids.split(",") if v.strip()]
    except ValueError:
        raise InvalidInput("param_ids must be comma-separated integers") from None
    if len(ids) < 2 or len(set(ids)) != len(ids):
        raise InvalidInput("give at least two distinct parameter ids")
    w = WindowIn(**{"from": to_utc(from_), "to": to_utc(to)})
    return _env(M.CorrelationMatrixOut, await svc.correlation_matrix(ids, w))


@router.post("/regression/simple", response_model=Envelope[M.SimpleRegOut])
async def post_simple_regression(req: M.SimpleRegIn):
    return _env(M.SimpleRegOut, await svc.simple_regression(req))


@router.post("/regression/multiple", response_model=Envelope[M.MultipleRegOut])
async def post_multiple_regression(req: M.MultipleRegIn):
    return _env(M.MultipleRegOut, await svc.multiple_regression(req))


@router.post("/variance-components", response_model=Envelope[M.VarianceComponentsOut])
async def post_variance_components(req: M.VarianceComponentsIn):
    return _env(M.VarianceComponentsOut, await svc.variance_components(req))


@calc.post("/sample-size", response_model=Envelope[M.SampleSizeOut])
async def post_sample_size(req: M.SampleSizeIn):
    return _env(M.SampleSizeOut, svc.sample_size(req))


@calc.post("/power", response_model=Envelope[M.PowerOut])
async def post_power(req: M.PowerIn):
    return _env(M.PowerOut, svc.power(req))


@quality.get("/pareto", response_model=Envelope[M.ParetoOut])
async def get_pareto(param_id: int = Query(), dimension: Literal["defect_class", "downtime_reason"] = Query(default="defect_class"),
                     weight: Literal["count", "cost", "duration"] = Query(default="count"), top: int = Query(default=10, ge=1, le=100),
                     from_: datetime = Query(alias="from"), to: datetime = Query()):
    a, b = to_utc(from_).replace(tzinfo=None), to_utc(to).replace(tzinfo=None)
    if not a < b:
        raise InvalidInput("'from' must be before 'to'")
    return _env(M.ParetoOut, await svc.pareto(param_id, dimension, weight, top, a, b))
