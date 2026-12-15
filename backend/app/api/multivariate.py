# Import APIRouter, the tool that groups related web addresses.
from fastapi import APIRouter

# Import the helper that builds the meta information.
from app.meta import build_meta
# Import the shapes of the requests and answers of the multivariate calculations.
from app.models.multivariate import (GvIn, GvOut, MahalanobisIn, MahalanobisOut, McpIn, McpOut, McusumIn, McusumOut, MewmaIn, MewmaOut, PcaIn,
                                     # Continue the list of shapes.
                                     PcaOut, T2In, T2Out, T2SubgroupsIn, T2SubgroupsOut)
# Import the answer wrapper.
from app.models.schemas import Envelope
# Import the list of error answers for the documentation.
from app.responses import ERROR_RESPONSES
# Import the multivariate service.
from app.services import multivariate as svc

# Create a router for the analysis addresses.
router = APIRouter(prefix="/api/v1/analysis", tags=["multivariate"], responses=ERROR_RESPONSES)


# Define a helper that wraps an answer in the standard format.
def _env(model, out):
    # Return the data in its shape, with the meta information.
    return Envelope(data=model(**out.data), meta=build_meta(out.query_id, None))


# Make a POST route for Hotelling T squared.
@router.post("/multivariate/t2", response_model=Envelope[T2Out])
# Define the function that runs when it is asked.
async def post_t2(req: T2In):
    # A description of the calculation.
    """Hotelling T2 of individual observations: baseline fit (Phase I points) and optional score window (Phase II points)."""
    # Run the calculation and wrap the answer.
    return _env(T2Out, await svc.t2_individual(req))


# Make a POST route for T squared of subgroups.
@router.post("/multivariate/t2-subgroups", response_model=Envelope[T2SubgroupsOut])
# Define the function that runs when it is asked.
async def post_t2_subgroups(req: T2SubgroupsIn):
    # Run the calculation and wrap the answer.
    return _env(T2SubgroupsOut, await svc.t2_subgroups(req))


# Make a POST route for the MEWMA chart.
@router.post("/multivariate/mewma", response_model=Envelope[MewmaOut], response_model_by_alias=True)
# Define the function that runs when it is asked.
async def post_mewma(req: MewmaIn):
    # Run the calculation and wrap the answer.
    return _env(MewmaOut, await svc.mewma(req))


# Make a POST route for the MCUSUM chart.
@router.post("/multivariate/mcusum", response_model=Envelope[McusumOut])
# Define the function that runs when it is asked.
async def post_mcusum(req: McusumIn):
    # Run the calculation and wrap the answer.
    return _env(McusumOut, await svc.mcusum(req))


# Make a POST route for principal component analysis.
@router.post("/multivariate/pca", response_model=Envelope[PcaOut])
# Define the function that runs when it is asked.
async def post_pca(req: PcaIn):
    # Run the calculation and wrap the answer.
    return _env(PcaOut, await svc.pca(req))


# Make a POST route for the generalized variance.
@router.post("/multivariate/generalized-variance", response_model=Envelope[GvOut])
# Define the function that runs when it is asked.
async def post_gv(req: GvIn):
    # Run the calculation and wrap the answer.
    return _env(GvOut, await svc.generalized_variance(req))


# Make a POST route for the Mahalanobis distance.
@router.post("/mahalanobis", response_model=Envelope[MahalanobisOut])
# Define the function that runs when it is asked.
async def post_mahalanobis(req: MahalanobisIn):
    # Run the calculation and wrap the answer.
    return _env(MahalanobisOut, await svc.mahalanobis(req))


# Make a POST route for multivariate capability.
@router.post("/multivariate-capability", response_model=Envelope[McpOut])
# Define the function that runs when it is asked.
async def post_capability(req: McpIn):
    # A description: typed limits are used for this request only and nothing is saved.
    """limits (optional): specification limits typed by the person, used instead of the stored ones for this request only. Nothing is saved."""
    # Import ExitStack, a tool that closes several things together.
    from contextlib import ExitStack
    # Import the database helper functions.
    from app.db import repo
    # Open an ExitStack so the typed limits are removed after the request.
    with ExitStack() as typed:
        # Go through the typed limits of each parameter.
        for x in req.limits or []:
            # Use each typed limit instead of the stored one, during this request only.
            typed.enter_context(repo.typed_limits(x.param_id, {"LSL": x.lsl, "USL": x.usl}))
        # Run the calculation and wrap the answer.
        return _env(McpOut, await svc.capability(req))
