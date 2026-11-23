from datetime import datetime

from fastapi import APIRouter, Query

from app.errors import InvalidInput
from app.meta import build_meta
from app.models import supporting as M
from app.models.schemas import Envelope, to_utc
from app.responses import ERROR_RESPONSES
from app.services import supporting as svc
from app.spc import supporting as sp

sampling = APIRouter(prefix="/api/v1/sampling", tags=["sampling"], responses=ERROR_RESPONSES)
reliab = APIRouter(prefix="/api/v1/reliability", tags=["reliability"], responses=ERROR_RESPONSES)
assets = APIRouter(prefix="/api/v1/assets", tags=["reliability"], responses=ERROR_RESPONSES)
calc = APIRouter(prefix="/api/v1/calculators", tags=["plant-metrics"], responses=ERROR_RESPONSES)
doe = APIRouter(prefix="/api/v1/doe", tags=["doe"], responses=ERROR_RESPONSES)


def _env(model, out):
    return Envelope(data=model(**out.data), meta=build_meta(out.query_id, None))


def _calc(model, fn, *a):
    try:
        return Envelope(data=model(**fn(*a)), meta=build_meta("calc", None))
    except ValueError as e:
        raise InvalidInput(str(e)) from None


@sampling.post("/oc-curve", response_model=Envelope[M.OcOut])
async def post_oc(req: M.OcIn):
    return _calc(M.OcOut, sp.oc_curve, req.n, req.c, req.lot_size, req.p_max, 101, req.hypergeometric)


@sampling.post("/aoq", response_model=Envelope[M.AoqOut])
async def post_aoq(req: M.AoqIn):
    if not req.rectifying:
        raise InvalidInput("AOQ applies to rectifying inspection only: set rectifying = true")
    return _calc(M.AoqOut, sp.aoq_aoql_ati, req.lot_size, req.n, req.c, req.p, req.policy)


@sampling.post("/variables/decide", response_model=Envelope[M.VarDecideOut])
async def post_var_decide(req: M.VarDecideIn):
    return _env(M.VarDecideOut, await svc.variables_decide(req))


@sampling.post("/variables/design", response_model=Envelope[M.VarDesignOut])
async def post_var_design(req: M.VarDesignIn):
    return _calc(M.VarDesignOut, sp.variables_plan_design, req.p1, req.alpha, req.p2, req.beta)


@sampling.post("/sprt/design", response_model=Envelope[M.SprtDesignOut])
async def post_sprt_design(req: M.SprtDesignIn):
    return _calc(M.SprtDesignOut, sp.sequential_sampling_sprt, req.p0, req.p1, req.alpha, req.beta)


@sampling.post("/sprt/evaluate", response_model=Envelope[M.SprtEvalOut])
async def post_sprt_eval(req: M.SprtEvalIn):
    try:
        d = sp.sequential_sampling_sprt(req.design.p0, req.design.p1, req.design.alpha, req.design.beta)
        return Envelope(data=M.SprtEvalOut(**sp.sprt_evaluate(d, req.results)), meta=build_meta("calc", None))
    except ValueError as e:
        raise InvalidInput(str(e)) from None


@reliab.post("/weibull/fit", response_model=Envelope[M.WeibullFitOut])
async def post_weibull_fit(req: M.WeibullFitIn):
    return _calc(M.WeibullFitOut, sp.weibull_reliability, req.failures, req.suspensions)


@reliab.post("/weibull/evaluate", response_model=Envelope[M.WeibullEvalOut])
async def post_weibull_eval(req: M.WeibullEvalIn):
    return _calc(M.WeibullEvalOut, sp.weibull_evaluate, req.beta, req.eta, req.t)


@assets.get("/{machine_id}/reliability", response_model=Envelope[M.ReliabilityOut])
async def get_reliability(machine_id: str, from_: datetime = Query(alias="from"), to: datetime = Query()):
    a, b = to_utc(from_).replace(tzinfo=None), to_utc(to).replace(tzinfo=None)
    if not a < b:
        raise InvalidInput("'from' must be before 'to'")
    return _env(M.ReliabilityOut, await svc.reliability(machine_id, a, b))


@calc.post("/oee", response_model=Envelope[M.OeeOut])
async def post_oee(req: M.OeeIn):
    return _env(M.OeeOut, svc.oee(req))


@calc.post("/copq", response_model=Envelope[M.CopqOut])
async def post_copq(req: M.CopqIn):
    return _env(M.CopqOut, svc.copq(req))


@doe.post("/effects", response_model=Envelope[M.FactorialOut])
async def post_effects(req: M.FactorialIn):
    return _env(M.FactorialOut, svc.doe_effects(req))


@doe.post("/rsm", response_model=Envelope[M.RsmOut])
async def post_rsm(req: M.RsmIn):
    return _env(M.RsmOut, svc.doe_rsm(req))


@doe.post("/signal-to-noise", response_model=Envelope[M.SnOut])
async def post_sn(req: M.SnIn):
    return _env(M.SnOut, svc.doe_sn(req))
