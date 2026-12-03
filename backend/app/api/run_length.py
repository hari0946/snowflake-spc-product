from typing import Literal
from fastapi import APIRouter, Query
from pydantic import BaseModel

from app.errors import InvalidInput
from app.meta import build_meta
from app.models import run_length as M
from app.models.schemas import Envelope, MetaSeeded
from app.responses import ERROR_RESPONSES
from app.services import run_length as svc

router = APIRouter(prefix="/api/v1/charts", tags=["run-length"], responses=ERROR_RESPONSES)
calc = APIRouter(prefix="/api/v1/calculators", tags=["run-length"], responses=ERROR_RESPONSES)
rule_sets = APIRouter(prefix="/api/v1/rule-sets", tags=["run-length"], responses=ERROR_RESPONSES)


def _env(model, out):
    return Envelope(data=model(**out.data), meta=build_meta(out.query_id, None))


@router.get("/{chart_id}/arl", response_model=Envelope[M.ArlOut])
async def get_arl(chart_id: int, shift: float = Query(default=0.0, description="mean shift in sigmas of individual readings"),
                  interval_seconds: float | None = Query(default=None, gt=0, description="configured sampling interval; default: observed in the baseline"),
                  rate_per_hour: float | None = Query(default=None, ge=0), rules: str | None = Query(default=None, description="comma list, e.g. WE1,WE2,WE3,WE4")):
    rl = [r.strip() for r in rules.split(",") if r.strip()] if rules else None
    return _env(M.ArlOut, await svc.chart_arl(chart_id, shift, interval_seconds, rate_per_hour, rl))


@calc.post("/arl", response_model=Envelope[M.ArlCalcOut])
async def post_arl(req: M.ArlCalcIn):
    return _env(M.ArlCalcOut, svc.calc_arl(req))


@calc.post("/xbar-power", response_model=Envelope[M.XbarPowerOut])
async def post_xbar_power(req: M.XbarPowerIn):
    return _env(M.XbarPowerOut, await svc.xbar_power(req))


@calc.post("/ats", response_model=Envelope[M.AtsOut])
async def post_ats(req: M.AtsIn):
    return _env(M.AtsOut, svc.ats(req))


@calc.post("/subgroup-size", response_model=Envelope[M.SubgroupSizeOut])
async def post_subgroup_size(req: M.SubgroupSizeIn):
    return _env(M.SubgroupSizeOut, await svc.subgroup_size(req))


class RuleEnvelope(BaseModel):
    data: M.RuleArlOut
    meta: MetaSeeded


@rule_sets.get("/arl", response_model=RuleEnvelope)
async def get_rule_arl(rules: str = Query(description="comma list of rule codes, e.g. WE1,WE2,WE3,WE4"), shift: float = Query(default=0.0, allow_inf_nan=False),
                       method: Literal["markov", "simulation"] = Query(default="markov"), n_runs: int = Query(default=200000, ge=2, le=1_000_000, description="simulation runs (capped at 1 000 000)")):
    rl = [r.strip() for r in rules.split(",") if r.strip()]
    if not rl:
        raise InvalidInput("give at least one rule")
    out = await svc.rule_arl(rl, shift, method, n_runs)
    meta = build_meta(out.query_id, out.counts)
    return RuleEnvelope(data=M.RuleArlOut(**out.data), meta=MetaSeeded(**meta.model_dump(), seed=out.data.get("seed", 12345) if method == "simulation" else None))
