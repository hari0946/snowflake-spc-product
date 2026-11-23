from datetime import datetime
from typing import Literal

from fastapi import APIRouter, Query

from app import appconfig
from app.errors import InvalidInput
from app.meta import build_meta
from app.models.capability import (AttrCapOut, BoxCoxOut, CapabilityOut, DpmoOut, JohnsonOut, LossOut, NonNormalCapOut, TaguchiCalcOut, TaguchiIn,
                                   ZShiftIn, ZShiftOut)
from app.models.schemas import Envelope, to_utc
from app.responses import ERROR_RESPONSES
from app.services import capability as svc
from app.spc import capability as cap

router = APIRouter(prefix="/api/v1/parameters", tags=["capability"], responses=ERROR_RESPONSES)
quality_router = APIRouter(prefix="/api/v1/quality", tags=["capability"], responses=ERROR_RESPONSES)
calc_router = APIRouter(prefix="/api/v1/calculators", tags=["capability"], responses=ERROR_RESPONSES)


def _window(from_: datetime, to: datetime):
    a, b = to_utc(from_).replace(tzinfo=None), to_utc(to).replace(tzinfo=None)
    if not a < b:
        raise InvalidInput("'from' must be before 'to'")
    return a, b


@router.get("/{param_id}/capability", response_model=Envelope[CapabilityOut])
async def get_capability(
    param_id: int, from_: datetime = Query(alias="from"), to: datetime = Query(),
    machine_id: str | None = Query(default=None, min_length=1), product_id: str | None = Query(default=None, min_length=1),
    subgroup_size: int | None = Query(default=None, ge=1), subgroup_seconds: int | None = Query(default=None, ge=1),
    confidence: float = Query(default=0.95, gt=0, lt=1), interval: Literal["two_sided", "lower"] = Query(default="two_sided"),
    cpm_sigma: Literal["overall", "within"] = Query(default="overall"), transform: Literal["none", "boxcox", "johnson"] = Query(default="none"),
    overall_unbiased: bool = Query(default=False, description="overall sigma = s / c4(N) instead of s"),
    strict: bool = Query(default=False, description="409 PROCESS_NOT_STABLE / NON_NORMAL / MSA_NOT_ACCEPTABLE instead of flagged numbers (report exports)"),
    non_normal: Literal["auto"] | None = Query(default=None, description="auto: add fitted / Box-Cox alternatives when normality is rejected"),
):
    """Cp / Cpk (within sigma), Pp / Ppk (overall s), Cpm, Cpmk, Cr, K, Z, sigma level, PPM and yield in one response."""
    t_from, t_to = _window(from_, to)
    out = await svc.capability(param_id, t_from, t_to, machine_id, product_id, subgroup_size, subgroup_seconds, confidence, interval, cpm_sigma,
                               transform, overall_unbiased, strict, non_normal)
    return Envelope(data=CapabilityOut(**out.data), meta=build_meta(out.query_id, out.counts))


@router.get("/{param_id}/capability/non-normal", response_model=Envelope[NonNormalCapOut])
async def get_non_normal(param_id: int, from_: datetime = Query(alias="from"), to: datetime = Query(),
                         machine_id: str | None = Query(default=None, min_length=1), product_id: str | None = Query(default=None, min_length=1),
                         method: Literal["auto", "fitted", "empirical"] = Query(default="auto")):
    t_from, t_to = _window(from_, to)
    out = await svc.non_normal(param_id, t_from, t_to, machine_id, product_id, method)
    return Envelope(data=NonNormalCapOut(**out.data), meta=build_meta(out.query_id, out.counts))


@router.get("/{param_id}/capability/attribute", response_model=Envelope[AttrCapOut])
async def get_attribute(param_id: int, from_: datetime = Query(alias="from"), to: datetime = Query(),
                        model: Literal["binomial", "poisson"] = Query(default="binomial")):
    t_from, t_to = _window(from_, to)
    out = await svc.attribute(param_id, t_from, t_to, model)
    return Envelope(data=AttrCapOut(**out.data), meta=build_meta(out.query_id, None))


@router.post("/{param_id}/transform/box-cox/fit", response_model=Envelope[BoxCoxOut])
async def post_box_cox(param_id: int, from_: datetime = Query(alias="from"), to: datetime = Query(),
                       machine_id: str | None = Query(default=None, min_length=1), product_id: str | None = Query(default=None, min_length=1),
                       shift: float = Query(default=0.0, description="constant added to every reading before transforming")):
    t_from, t_to = _window(from_, to)
    out = await svc.box_cox_fit(param_id, t_from, t_to, machine_id, product_id, shift)
    return Envelope(data=BoxCoxOut(**out.data), meta=build_meta(out.query_id, out.counts))


@router.post("/{param_id}/transform/johnson/fit", response_model=Envelope[JohnsonOut])
async def post_johnson(param_id: int, from_: datetime = Query(alias="from"), to: datetime = Query(),
                       machine_id: str | None = Query(default=None, min_length=1), product_id: str | None = Query(default=None, min_length=1)):
    t_from, t_to = _window(from_, to)
    out = await svc.johnson_fit(param_id, t_from, t_to, machine_id, product_id)
    return Envelope(data=JohnsonOut(**out.data), meta=build_meta(out.query_id, out.counts))


@router.get("/{param_id}/taguchi-loss", response_model=Envelope[LossOut])
async def get_taguchi(param_id: int, from_: datetime = Query(alias="from"), to: datetime = Query(),
                      machine_id: str | None = Query(default=None, min_length=1), product_id: str | None = Query(default=None, min_length=1),
                      cost_at_lsl: float | None = Query(default=None, ge=0), cost_at_usl: float | None = Query(default=None, ge=0),
                      currency: str = Query(default="USD", min_length=1, max_length=8)):
    t_from, t_to = _window(from_, to)
    out = await svc.taguchi_param(param_id, t_from, t_to, machine_id, product_id, cost_at_lsl, cost_at_usl, currency)
    return Envelope(data=LossOut(**out.data), meta=build_meta(out.query_id, out.counts))


@quality_router.get("/dpmo", response_model=Envelope[DpmoOut])
async def get_dpmo(param_id: int = Query(), from_: datetime = Query(alias="from"), to: datetime = Query()):
    """DPU / DPO / DPMO from the parameter's inspections, one row per opportunity count (split the period when it changed)."""
    t_from, t_to = _window(from_, to)
    out = await svc.dpmo(param_id, t_from, t_to)
    return Envelope(data=DpmoOut(**out.data), meta=build_meta(out.query_id, None))


@calc_router.post("/z-shift", response_model=Envelope[ZShiftOut])
async def post_z_shift(req: ZShiftIn):
    try:
        r = cap.z_shift(req.z_st, req.shift)
    except ValueError as e:
        raise InvalidInput(str(e)) from None
    return Envelope(data=ZShiftOut(z_lt=r["z_lt_conventional"], ppm_lt=r["ppm_lt_conventional"]), meta=build_meta("calc", None))


@calc_router.post("/taguchi-loss", response_model=Envelope[TaguchiCalcOut])
async def post_taguchi(req: TaguchiIn):
    if req.limit == req.target:
        raise InvalidInput("limit equals target: the tolerance has zero width")
    try:
        r = cap.taguchi_loss_function(req.target, req.limit if req.limit < req.target else None, req.limit if req.limit > req.target else None,
                                      req.cost_at_limit if req.limit < req.target else None, req.cost_at_limit if req.limit > req.target else None, y=req.y)
    except ValueError as e:
        raise InvalidInput(str(e)) from None
    return Envelope(data=TaguchiCalcOut(k=r["k_low"] if r["k_low"] is not None else r["k_high"], loss=r["loss"]), meta=build_meta("calc", None))
