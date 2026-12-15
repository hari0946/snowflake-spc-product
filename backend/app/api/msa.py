# Import Any and Literal, types for any value and for fixed choices.
from typing import Any, Literal

# Import the tools for routes, rules that run first, queries and requests.
from fastapi import APIRouter, Depends, Query, Request
# Import the JSON answer type.
from fastapi.responses import JSONResponse
# Import the data shape tools of pydantic.
from pydantic import BaseModel, Field

# Import the quality engineer role and the rule that checks it.
from app.api.auth import QUALITY_ENGINEER, require_quality_engineer
# Import the helpers that record who did what in the audit trail.
from app.audit import Actor, audit

# Import the error used for bad input.
from app.errors import InvalidInput
# Import the helper that builds the meta information.
from app.meta import build_meta
# Import the measurement system shapes, as "M".
from app.models import msa as M
# Import the answer wrapper.
from app.models.schemas import Envelope
# Import the list of error answers for the documentation.
from app.responses import ERROR_RESPONSES
# Import the measurement system service.
from app.services import msa as svc

# Create the router for the study addresses.
router = APIRouter(prefix="/api/v1/msa/studies", tags=["msa"], responses=ERROR_RESPONSES)
# Create the router for the calculator addresses.
calc = APIRouter(prefix="/api/v1/calculators", tags=["msa"], responses=ERROR_RESPONSES)


# Define a helper that wraps an answer in the standard format.
def _env(model, out):
    # Return the data in its shape, with the meta information.
    return Envelope(data=model(**out.data), meta=build_meta(out.query_id, out.counts))


# Make a POST route that stores a study and answers with status 201.
@router.post("", response_model=Envelope[M.StudyOut], status_code=201)
# Define the function; it needs a quality engineer.
async def post_study(body: M.StudyIn, user: str = Depends(require_quality_engineer)):
    # A description of what the route does.
    """Store an MSA study with its readings (role quality_engineer, audited MSA_STUDY_CREATED). Labels are validated identifiers; bound parameters only."""
    # Store the study.
    out = await svc.create_study(body, user)
    # Write an audit trail entry for the new study.
    await audit(Actor(user, QUALITY_ENGINEER), "MSA_STUDY_CREATED", "MSA_STUDY", out.data["study_id"],
                # Include the parameter, the type and the sizes of the study.
                {k: out.data[k] for k in ("param_id", "study_type", "n_parts", "n_operators", "n_trials", "n_readings")}, out.query_id)
    # Return the stored study.
    return _env(M.StudyOut, out)


# The table that maps each kind of preview to its study type.
PREVIEW_TYPES = {"grr": "GRR", "bias": "BIAS", "linearity": "LINEARITY", "type1": "TYPE1", "attribute-agreement": "ATTRIBUTE"}


# Make a POST route that previews a study without saving it.
@router.post("/preview/{kind}", response_model=Envelope[dict[str, Any]])
# Define the function; it takes the kind of study and the readings.
async def post_preview(request: Request, kind: Literal["grr", "bias", "linearity", "type1", "attribute-agreement"], body: M.StudyIn,
                       # It also takes optional limits typed for this request only.
                       lsl: float | None = Query(default=None, allow_inf_nan=False), usl: float | None = Query(default=None, allow_inf_nan=False)) -> JSONResponse:
    # A description: nothing is saved or audited.
    """SAVES NOTHING. The result a study with these readings would give. The study exists only during this request: nothing is stored or audited. The checks are
    those of creating a study, and the answer is that of POST /api/v1/msa/studies/{study_id}/{kind} itself, which takes the same query parameters. lsl / usl:
    a tolerance typed for this request only."""
    # Import the database helper functions here, only when needed.
    from app.db import repo
    # Import the helper that calls another route inside the server.
    from app.services.page_statistics import _call
    # If the study type does not match the kind of preview, do the next line.
    if body.study_type != PREVIEW_TYPES[kind]:
        # Raise an error naming the study type needed.
        raise InvalidInput(f"a {kind} preview needs study_type {PREVIEW_TYPES[kind]}")
    # Check the study and take its sizes.
    n_parts, n_ops, n_trials = await svc.check_study(body)
    # Build the header of the study.
    header = {"PARAM_ID": body.param_id, "STUDY_TYPE": body.study_type, "STUDY_DATE": body.study_date, "N_PARTS": n_parts, "N_OPERATORS": n_ops, "N_TRIALS": n_trials}
    # Build the rows of readings.
    rows = [(r.part_no, r.operator_id, r.trial_no, r.value, r.rating, r.reference_value) for r in body.readings]
    # Keep the query values, except the limits.
    query = {k: v for k, v in request.query_params.items() if k not in ("lsl", "usl")}
    # Let the typed study and limits stand in for the database during the call.
    with repo.preview_study(header, rows), repo.typed_limits(body.param_id, {"LSL": lsl, "USL": usl}):
        # Call the real route for this kind of study.
        answer = await _call(request.app, "POST", f"/api/v1/msa/studies/{repo.PREVIEW_STUDY_ID}/{kind}", query)
    # Return its answer with its status.
    return JSONResponse(answer["body"], status_code=answer["status"])


# Make a POST route for the Gauge R&R of a stored study.
@router.post("/{study_id}/grr", response_model=Envelope[M.GrrOut])
# Define the function; it takes the study and the method.
async def post_grr(study_id: int, method: Literal["anova", "xbar_r"] = Query(default="anova"),
                   # It also takes the level at which the interaction is pooled.
                   pool_p: float = Query(default=0.05, ge=0, le=1, description="ANOVA: pool the interaction when its p-value is above this (AIAG uses 0.25; 1 never pools)"),
                   # It also takes an optional historical sigma.
                   historical_sigma: float | None = Query(default=None, gt=0, description="ANOVA: replace the study total variation by this historical sigma")):
    # Run the calculation and wrap the answer.
    return _env(M.GrrOut, await svc.grr(study_id, method, pool_p, historical_sigma))


# Make a POST route for the bias of a study.
@router.post("/{study_id}/bias", response_model=Envelope[M.BiasOut])
# Define the function; it takes the study and an optional reference.
async def post_bias(study_id: int, reference: float | None = Query(default=None, allow_inf_nan=False),
                    # It also takes an optional uncertainty of the reference.
                    reference_uncertainty: float | None = Query(default=None, ge=0, allow_inf_nan=False)):
    # Run the calculation and wrap the answer.
    return _env(M.BiasOut, await svc.bias(study_id, reference, reference_uncertainty))


# Make a POST route for the linearity of a study.
@router.post("/{study_id}/linearity", response_model=Envelope[M.LinearityOut])
# Define the function; it takes the study and the process variation.
async def post_linearity(study_id: int, process_variation: float = Query(gt=0, description="process variation (e.g. 6 sigma) used to scale the linearity")):
    # Run the calculation and wrap the answer.
    return _env(M.LinearityOut, await svc.linearity(study_id, process_variation))


# Make a POST route for the type 1 study.
@router.post("/{study_id}/type1", response_model=Envelope[M.Type1Out], response_model_by_alias=True)
# Define the function; it takes the study, the percent and the sigma width.
async def post_type1(study_id: int, k_pct: float = Query(default=20.0, gt=0), l_sigma: float = Query(default=6.0, gt=0),
                     # It also takes the resolution and the reference.
                     resolution: float | None = Query(default=None, gt=0), reference: float | None = Query(default=None, allow_inf_nan=False),
                     # It also takes whether other widths are allowed.
                     allow_other_l: bool = Query(default=False, description="L is 4 or 6 unless this is set")):
    # Run the calculation and wrap the answer.
    return _env(M.Type1Out, await svc.type1(study_id, k_pct, l_sigma, resolution, reference, allow_other_l))


# Make a POST route for attribute agreement.
@router.post("/{study_id}/attribute-agreement", response_model=Envelope[M.AgreementOut])
# Define the function; it takes the study and the rating that means good.
async def post_agreement(study_id: int, good: float = Query(default=1.0, description="the rating that means acceptable product"),
                         # It also takes the kind of weights for kappa.
                         weights: Literal["linear", "quadratic"] | None = Query(default=None, description="weighted kappa for ordered categories; only on request")):
    # Run the calculation and wrap the answer.
    return _env(M.AgreementOut, await svc.agreement(study_id, good, weights))


# Make a GET route for the stability of a study.
@router.get("/{study_id}/stability", response_model=Envelope[M.StabilityOut])
# Define the function that answers.
async def get_stability(study_id: int):
    # Run the calculation and wrap the answer.
    return _env(M.StabilityOut, await svc.stability(study_id))


# Define the shape of the answer after the stability limits are frozen.
class StabilityFreezeOut(BaseModel):
    # The study number.
    study_id: int
    # Who froze the limits.
    frozen_by: str
    # The limits.
    limits: M.StabLimitsOut
    # The reference value.
    reference: float | None


# Define the shape of the request that records a master was replaced.
class MasterReplacedIn(BaseModel):
    # The reason, 10 to 500 characters.
    reason: str = Field(min_length=10, max_length=500, description="why the master was replaced or damaged (at least 10 characters)")


# Define the shape of the answer after a replaced master was recorded.
class MasterReplacedOut(BaseModel):
    # The study number.
    study_id: int
    # Who recorded it.
    recorded_by: str
    # The reason.
    reason: str


# Make a POST route that freezes the stability limits and answers with status 201.
@router.post("/{study_id}/stability/freeze", response_model=Envelope[StabilityFreezeOut], status_code=201)
# Define the function; it needs a quality engineer.
async def post_stability_freeze(study_id: int, user: str = Depends(require_quality_engineer)):
    # A description of the route and its 409 answers.
    """Freeze the gauge-stability limits of the study's master. 409 BASELINE_NOT_STABLE when the baseline is a trial (< 20 readings) or has a significant trend; 409
    LIMITS_ALREADY_FROZEN while the current master period already has frozen limits. Role quality_engineer; audited (GAUGE_STABILITY_FROZEN)."""
    # Check that the limits can be frozen.
    out = await svc.stability_freeze_check(study_id)
    # Take the limit values for the audit trail.
    lim = {k: out.data["limits"][k] for k in ("cl", "ucl", "lcl", "sigma", "mr_bar", "mr_ucl", "is_trial")}
    # Write the audit trail entry.
    await audit(Actor(user, QUALITY_ENGINEER), "GAUGE_STABILITY_FROZEN", "MSA_STUDY", study_id, {"limits": lim, "reference": out.data["reference"]}, out.query_id)
    # Return who froze the limits and the limits.
    return Envelope(data=StabilityFreezeOut(study_id=study_id, frozen_by=user, limits=M.StabLimitsOut(**out.data["limits"]), reference=out.data["reference"]), meta=build_meta(out.query_id, out.counts))


# Make a POST route that records a replaced master and answers with status 201.
@router.post("/{study_id}/stability/master-replaced", response_model=Envelope[MasterReplacedOut], status_code=201)
# Define the function; it needs a quality engineer.
async def post_master_replaced(study_id: int, body: MasterReplacedIn, user: str = Depends(require_quality_engineer)):
    # A description of the route.
    """Record that the master was replaced or damaged: the next freeze starts a new limit period. Role quality_engineer; reason of at least 10 characters; audited (GAUGE_MASTER_REPLACED)."""
    # Import the regular expression tool.
    import re as _re
    # If the reason has a control character, do the next line.
    if _re.search(r"[\x00-\x1f\x7f]", body.reason):
        # Raise an error about the reason.
        raise InvalidInput("the reason may not contain control characters")
    # Check that the record can be made.
    q = await svc.master_replaced_check(study_id)
    # Write the audit trail entry.
    await audit(Actor(user, QUALITY_ENGINEER), "GAUGE_MASTER_REPLACED", "MSA_STUDY", study_id, {"reason": body.reason.strip()}, q)
    # Return the study, who recorded it and the reason.
    return Envelope(data=MasterReplacedOut(study_id=study_id, recorded_by=user, reason=body.reason.strip()), meta=build_meta(q))


# Make a POST route for the uncertainty budget.
@calc.post("/uncertainty", response_model=Envelope[M.UncertaintyOut])
# Define the function that answers.
async def post_uncertainty(req: M.UncertaintyIn):
    # A description of the route.
    """GUM uncertainty budget from the sources given in the request (the stored per-parameter budget is not available)."""
    # Run the calculation and wrap the answer.
    return _env(M.UncertaintyOut, svc.uncertainty(req))
