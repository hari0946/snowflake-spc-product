from fastapi import APIRouter

from app.meta import build_meta
from app.models.multivariate import (GvIn, GvOut, MahalanobisIn, MahalanobisOut, McpIn, McpOut, McusumIn, McusumOut, MewmaIn, MewmaOut, PcaIn,
                                     PcaOut, T2In, T2Out, T2SubgroupsIn, T2SubgroupsOut)
from app.models.schemas import Envelope
from app.responses import ERROR_RESPONSES
from app.services import multivariate as svc

router = APIRouter(prefix="/api/v1/analysis", tags=["multivariate"], responses=ERROR_RESPONSES)


def _env(model, out):
    return Envelope(data=model(**out.data), meta=build_meta(out.query_id, None))


@router.post("/multivariate/t2", response_model=Envelope[T2Out])
async def post_t2(req: T2In):
    """Hotelling T2 of individual observations: baseline fit (Phase I points) and optional score window (Phase II points)."""
    return _env(T2Out, await svc.t2_individual(req))


@router.post("/multivariate/t2-subgroups", response_model=Envelope[T2SubgroupsOut])
async def post_t2_subgroups(req: T2SubgroupsIn):
    return _env(T2SubgroupsOut, await svc.t2_subgroups(req))


@router.post("/multivariate/mewma", response_model=Envelope[MewmaOut], response_model_by_alias=True)
async def post_mewma(req: MewmaIn):
    return _env(MewmaOut, await svc.mewma(req))


@router.post("/multivariate/mcusum", response_model=Envelope[McusumOut])
async def post_mcusum(req: McusumIn):
    return _env(McusumOut, await svc.mcusum(req))


@router.post("/multivariate/pca", response_model=Envelope[PcaOut])
async def post_pca(req: PcaIn):
    return _env(PcaOut, await svc.pca(req))


@router.post("/multivariate/generalized-variance", response_model=Envelope[GvOut])
async def post_gv(req: GvIn):
    return _env(GvOut, await svc.generalized_variance(req))


@router.post("/mahalanobis", response_model=Envelope[MahalanobisOut])
async def post_mahalanobis(req: MahalanobisIn):
    return _env(MahalanobisOut, await svc.mahalanobis(req))


@router.post("/multivariate-capability", response_model=Envelope[McpOut])
async def post_capability(req: McpIn):
    """limits (optional): specification limits typed by the person, used instead of the stored ones for this request only. Nothing is saved."""
    from contextlib import ExitStack
    from app.db import repo
    with ExitStack() as typed:
        for x in req.limits or []:
            typed.enter_context(repo.typed_limits(x.param_id, {"LSL": x.lsl, "USL": x.usl}))
        return _env(McpOut, await svc.capability(req))
