from typing import Any, Literal

from fastapi import APIRouter, Depends, Query, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from app.api.auth import QUALITY_ENGINEER, require_quality_engineer
from app.audit import Actor, audit

from app.errors import InvalidInput
from app.meta import build_meta
from app.models import msa as M
from app.models.schemas import Envelope
from app.responses import ERROR_RESPONSES
from app.services import msa as svc

router = APIRouter(prefix="/api/v1/msa/studies", tags=["msa"], responses=ERROR_RESPONSES)
calc = APIRouter(prefix="/api/v1/calculators", tags=["msa"], responses=ERROR_RESPONSES)


def _env(model, out):
    return Envelope(data=model(**out.data), meta=build_meta(out.query_id, out.counts))


@router.post("", response_model=Envelope[M.StudyOut], status_code=201)
async def post_study(body: M.StudyIn, user: str = Depends(require_quality_engineer)):
    """Store an MSA study with its readings (role quality_engineer, audited MSA_STUDY_CREATED). Labels are validated identifiers; bound parameters only."""
    out = await svc.create_study(body, user)
    await audit(Actor(user, QUALITY_ENGINEER), "MSA_STUDY_CREATED", "MSA_STUDY", out.data["study_id"],
                {k: out.data[k] for k in ("param_id", "study_type", "n_parts", "n_operators", "n_trials", "n_readings")}, out.query_id)
    return _env(M.StudyOut, out)


PREVIEW_TYPES = {"grr": "GRR", "bias": "BIAS", "linearity": "LINEARITY", "type1": "TYPE1", "attribute-agreement": "ATTRIBUTE"}


@router.post("/preview/{kind}", response_model=Envelope[dict[str, Any]])
async def post_preview(request: Request, kind: Literal["grr", "bias", "linearity", "type1", "attribute-agreement"], body: M.StudyIn,
                       lsl: float | None = Query(default=None, allow_inf_nan=False), usl: float | None = Query(default=None, allow_inf_nan=False)) -> JSONResponse:
    """SAVES NOTHING. The result a study with these readings would give. The study exists only during this request: nothing is stored or audited. The checks are
    those of creating a study, and the answer is that of POST /api/v1/msa/studies/{study_id}/{kind} itself, which takes the same query parameters. lsl / usl:
    a tolerance typed for this request only."""
    from app.db import repo
    from app.services.page_statistics import _call
    if body.study_type != PREVIEW_TYPES[kind]:
        raise InvalidInput(f"a {kind} preview needs study_type {PREVIEW_TYPES[kind]}")
    n_parts, n_ops, n_trials = await svc.check_study(body)
    header = {"PARAM_ID": body.param_id, "STUDY_TYPE": body.study_type, "STUDY_DATE": body.study_date, "N_PARTS": n_parts, "N_OPERATORS": n_ops, "N_TRIALS": n_trials}
    rows = [(r.part_no, r.operator_id, r.trial_no, r.value, r.rating, r.reference_value) for r in body.readings]
    query = {k: v for k, v in request.query_params.items() if k not in ("lsl", "usl")}
    with repo.preview_study(header, rows), repo.typed_limits(body.param_id, {"LSL": lsl, "USL": usl}):
        answer = await _call(request.app, "POST", f"/api/v1/msa/studies/{repo.PREVIEW_STUDY_ID}/{kind}", query)
    return JSONResponse(answer["body"], status_code=answer["status"])


@router.post("/{study_id}/grr", response_model=Envelope[M.GrrOut])
async def post_grr(study_id: int, method: Literal["anova", "xbar_r"] = Query(default="anova"),
                   pool_p: float = Query(default=0.05, ge=0, le=1, description="ANOVA: pool the interaction when its p-value is above this (AIAG uses 0.25; 1 never pools)"),
                   historical_sigma: float | None = Query(default=None, gt=0, description="ANOVA: replace the study total variation by this historical sigma")):
    return _env(M.GrrOut, await svc.grr(study_id, method, pool_p, historical_sigma))


@router.post("/{study_id}/bias", response_model=Envelope[M.BiasOut])
async def post_bias(study_id: int, reference: float | None = Query(default=None, allow_inf_nan=False),
                    reference_uncertainty: float | None = Query(default=None, ge=0, allow_inf_nan=False)):
    return _env(M.BiasOut, await svc.bias(study_id, reference, reference_uncertainty))


@router.post("/{study_id}/linearity", response_model=Envelope[M.LinearityOut])
async def post_linearity(study_id: int, process_variation: float = Query(gt=0, description="process variation (e.g. 6 sigma) used to scale the linearity")):
    return _env(M.LinearityOut, await svc.linearity(study_id, process_variation))


@router.post("/{study_id}/type1", response_model=Envelope[M.Type1Out], response_model_by_alias=True)
async def post_type1(study_id: int, k_pct: float = Query(default=20.0, gt=0), l_sigma: float = Query(default=6.0, gt=0),
                     resolution: float | None = Query(default=None, gt=0), reference: float | None = Query(default=None, allow_inf_nan=False),
                     allow_other_l: bool = Query(default=False, description="L is 4 or 6 unless this is set")):
    return _env(M.Type1Out, await svc.type1(study_id, k_pct, l_sigma, resolution, reference, allow_other_l))


@router.post("/{study_id}/attribute-agreement", response_model=Envelope[M.AgreementOut])
async def post_agreement(study_id: int, good: float = Query(default=1.0, description="the rating that means acceptable product"),
                         weights: Literal["linear", "quadratic"] | None = Query(default=None, description="weighted kappa for ordered categories; only on request")):
    return _env(M.AgreementOut, await svc.agreement(study_id, good, weights))


@router.get("/{study_id}/stability", response_model=Envelope[M.StabilityOut])
async def get_stability(study_id: int):
    return _env(M.StabilityOut, await svc.stability(study_id))


class StabilityFreezeOut(BaseModel):
    study_id: int
    frozen_by: str
    limits: M.StabLimitsOut
    reference: float | None


class MasterReplacedIn(BaseModel):
    reason: str = Field(min_length=10, max_length=500, description="why the master was replaced or damaged (at least 10 characters)")


class MasterReplacedOut(BaseModel):
    study_id: int
    recorded_by: str
    reason: str


@router.post("/{study_id}/stability/freeze", response_model=Envelope[StabilityFreezeOut], status_code=201)
async def post_stability_freeze(study_id: int, user: str = Depends(require_quality_engineer)):
    """Freeze the gauge-stability limits of the study's master. 409 BASELINE_NOT_STABLE when the baseline is a trial (< 20 readings) or has a significant trend; 409
    LIMITS_ALREADY_FROZEN while the current master period already has frozen limits. Role quality_engineer; audited (GAUGE_STABILITY_FROZEN)."""
    out = await svc.stability_freeze_check(study_id)
    lim = {k: out.data["limits"][k] for k in ("cl", "ucl", "lcl", "sigma", "mr_bar", "mr_ucl", "is_trial")}
    await audit(Actor(user, QUALITY_ENGINEER), "GAUGE_STABILITY_FROZEN", "MSA_STUDY", study_id, {"limits": lim, "reference": out.data["reference"]}, out.query_id)
    return Envelope(data=StabilityFreezeOut(study_id=study_id, frozen_by=user, limits=M.StabLimitsOut(**out.data["limits"]), reference=out.data["reference"]), meta=build_meta(out.query_id, out.counts))


@router.post("/{study_id}/stability/master-replaced", response_model=Envelope[MasterReplacedOut], status_code=201)
async def post_master_replaced(study_id: int, body: MasterReplacedIn, user: str = Depends(require_quality_engineer)):
    """Record that the master was replaced or damaged: the next freeze starts a new limit period. Role quality_engineer; reason of at least 10 characters; audited (GAUGE_MASTER_REPLACED)."""
    import re as _re
    if _re.search(r"[\x00-\x1f\x7f]", body.reason):
        raise InvalidInput("the reason may not contain control characters")
    q = await svc.master_replaced_check(study_id)
    await audit(Actor(user, QUALITY_ENGINEER), "GAUGE_MASTER_REPLACED", "MSA_STUDY", study_id, {"reason": body.reason.strip()}, q)
    return Envelope(data=MasterReplacedOut(study_id=study_id, recorded_by=user, reason=body.reason.strip()), meta=build_meta(q))


@calc.post("/uncertainty", response_model=Envelope[M.UncertaintyOut])
async def post_uncertainty(req: M.UncertaintyIn):
    """GUM uncertainty budget from the sources given in the request (the stored per-parameter budget is not available)."""
    return _env(M.UncertaintyOut, svc.uncertainty(req))
