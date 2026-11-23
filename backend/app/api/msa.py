from typing import Literal

from fastapi import APIRouter, Query

from app.meta import build_meta
from app.models import msa as M
from app.models.schemas import Envelope
from app.responses import ERROR_RESPONSES
from app.services import msa as svc

router = APIRouter(prefix="/api/v1/msa/studies", tags=["msa"], responses=ERROR_RESPONSES)
calc = APIRouter(prefix="/api/v1/calculators", tags=["msa"], responses=ERROR_RESPONSES)


def _env(model, out):
    return Envelope(data=model(**out.data), meta=build_meta(out.query_id, None))


@router.post("/{study_id}/grr", response_model=Envelope[M.GrrOut])
async def post_grr(study_id: int, method: Literal["anova", "xbar_r"] = Query(default="anova"),
                   pool_p: float = Query(default=0.05, ge=0, le=1, description="ANOVA: pool the interaction when its p-value is above this (AIAG uses 0.25; 1 never pools)"),
                   historical_sigma: float | None = Query(default=None, gt=0, description="ANOVA: replace the study total variation by this historical sigma")):
    return _env(M.GrrOut, await svc.grr(study_id, method, pool_p, historical_sigma))


@router.post("/{study_id}/bias", response_model=Envelope[M.BiasOut])
async def post_bias(study_id: int, reference: float | None = Query(default=None)):
    return _env(M.BiasOut, await svc.bias(study_id, reference))


@router.post("/{study_id}/linearity", response_model=Envelope[M.LinearityOut])
async def post_linearity(study_id: int, process_variation: float = Query(gt=0, description="process variation (e.g. 6 sigma) used to scale the linearity")):
    return _env(M.LinearityOut, await svc.linearity(study_id, process_variation))


@router.post("/{study_id}/type1", response_model=Envelope[M.Type1Out], response_model_by_alias=True)
async def post_type1(study_id: int, k_pct: float = Query(default=20.0, gt=0), l_sigma: float = Query(default=6.0, gt=0),
                     resolution: float | None = Query(default=None, gt=0), reference: float | None = Query(default=None)):
    return _env(M.Type1Out, await svc.type1(study_id, k_pct, l_sigma, resolution, reference))


@router.post("/{study_id}/attribute-agreement", response_model=Envelope[M.AgreementOut])
async def post_agreement(study_id: int, good: float = Query(default=1.0, description="the rating that means acceptable product")):
    return _env(M.AgreementOut, await svc.agreement(study_id, good))


@router.get("/{study_id}/stability", response_model=Envelope[M.StabilityOut])
async def get_stability(study_id: int):
    return _env(M.StabilityOut, await svc.stability(study_id))


@calc.post("/uncertainty", response_model=Envelope[M.UncertaintyOut])
async def post_uncertainty(req: M.UncertaintyIn):
    """GUM uncertainty budget from the sources given in the request (the stored per-parameter budget is not available)."""
    return _env(M.UncertaintyOut, svc.uncertainty(req))
