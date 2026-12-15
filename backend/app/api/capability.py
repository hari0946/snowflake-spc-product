# Import the datetime type, used for the start and end of the time window.
from datetime import datetime
# Import Literal, which limits a setting to a short list of allowed words.
from typing import Literal

# Import the tools that build routes, read headers and read URL query settings.
from fastapi import APIRouter, Header, Query

# Import the app settings.
from app import appconfig
# Import the error used when the caller sends bad input.
from app.errors import InvalidInput
# Import the helper that builds the "meta" part of every answer.
from app.meta import build_meta
# Start importing the answer shapes for the capability results.
from app.models.capability import (AttrCapOut, BoxCoxOut, CapabilityOut, DpmoOut, JohnsonOut, LossOut, NonNormalCapOut, TaguchiCalcOut, TaguchiIn,
                                   # Finish that list of answer shapes.
                                   ZShiftIn, ZShiftOut)
# Import the standard envelope and the helper that converts a time to UTC.
from app.models.schemas import Envelope, to_utc
# Import the list of error answers shown in the API documentation.
from app.responses import ERROR_RESPONSES
# Import the service functions that do the real work; "svc" is a short name for them.
from app.services import capability as svc
# Import the capability calculations; "cap" is a short name for them.
from app.spc import capability as cap

# Create the group of routes under /api/v1/parameters for capability of one parameter.
router = APIRouter(prefix="/api/v1/parameters", tags=["capability"], responses=ERROR_RESPONSES)
# Create the group of routes under /api/v1/quality for quality counts.
quality_router = APIRouter(prefix="/api/v1/quality", tags=["capability"], responses=ERROR_RESPONSES)
# Create the group of routes under /api/v1/calculators for stand-alone calculators.
calc_router = APIRouter(prefix="/api/v1/calculators", tags=["capability"], responses=ERROR_RESPONSES)


# Define a helper that checks the time window and returns the start and end.
def _window(from_: datetime, to: datetime):
    # Convert both times to UTC and drop the time zone.
    a, b = to_utc(from_).replace(tzinfo=None), to_utc(to).replace(tzinfo=None)
    # If the start is not before the end, do the next line.
    if not a < b:
        # Refuse the request with a clear message.
        raise InvalidInput("'from' must be before 'to'")
    # Return the checked start and end times.
    return a, b


# Register a GET route that returns the capability numbers of one parameter.
@router.get("/{param_id}/capability", response_model=Envelope[CapabilityOut])
# Define the function; it waits for slow work (async) and takes these inputs.
async def get_capability(
    # The parameter id and the time window ("from" is renamed because from is a Python word).
    param_id: int, from_: datetime = Query(alias="from"), to: datetime = Query(),
    # An optional machine filter and an optional product filter.
    machine_id: str | None = Query(default=None, min_length=1), product_id: str | None = Query(default=None, min_length=1),
    # An optional subgroup size and an optional subgroup length in seconds.
    subgroup_size: int | None = Query(default=None, ge=1), subgroup_seconds: int | None = Query(default=None, ge=1),
    # The confidence level (default 95 percent) and whether the interval is two sided or lower only.
    confidence: float = Query(default=0.95, gt=0, lt=1), interval: Literal["two_sided", "lower"] = Query(default="two_sided"),
    # Which sigma the Cpm uses, and an optional data transform (none, Box-Cox or Johnson).
    cpm_sigma: Literal["overall", "within"] = Query(default="overall"), transform: Literal["none", "boxcox", "johnson"] = Query(default="none"),
    # A yes/no setting: use the unbiased overall sigma, s divided by c4.
    overall_unbiased: bool = Query(default=False, description="overall sigma = s / c4(N) instead of s"),
    # A true/false word: with true, unstable, non-normal or bad-measurement cases are refused instead of only flagged.
    strict: Literal["true", "false"] = Query(default="false", description="true: 409 PROCESS_NOT_STABLE / NON_NORMAL / MSA_NOT_ACCEPTABLE instead of flagged numbers (report exports); only true or false are accepted"),
    # An optional lower minimum number of readings; only a quality manager may use it.
    min_n: int | None = Query(default=None, ge=2, description="override the 30-reading minimum: quality_manager only (or APP_CONFIG.ALLOW_MIN_N_OVERRIDE in a test environment), with override_reason; audited"),
    # The reason for that override, up to 500 characters.
    override_reason: str | None = Query(default=None, max_length=500),
    # The optional user and role headers used for the override check.
    x_user: str | None = Header(default=None), x_role: str | None = Header(default=None),
    # An optional "within" window start; it must equal the main start.
    within_from: datetime | None = Query(default=None, description="must equal from: the within and the overall sigma use the same window (400 WINDOW_MISMATCH)"),
    # The optional within end and the optional overall start and end windows.
    within_to: datetime | None = Query(default=None), overall_from: datetime | None = Query(default=None), overall_to: datetime | None = Query(default=None),
    # An optional switch: with "auto", alternative fits are added when the data is not normal.
    non_normal: Literal["auto"] | None = Query(default=None, description="auto: add fitted / Box-Cox alternatives when normality is rejected"),
):
    # Description text: it returns Cp, Cpk, Pp, Ppk, Cpm, Cpmk, Cr, K, Z, sigma level, PPM and yield in one answer.
    """Cp / Cpk (within sigma), Pp / Ppk (overall s), Cpm, Cpmk, Cr, K, Z, sigma level, PPM and yield in one response."""
    # Check the main time window and get the start and end.
    t_from, t_to = _window(from_, to)
    # Go through the within window and the overall window, each with its name.
    for a, b, name in ((within_from, within_to, "within"), (overall_from, overall_to, "overall")):
        # If a window was only partly given, or it differs from the main window, do the next lines.
        if (a is not None or b is not None) and (a is None or b is None or _window(a, b) != (t_from, t_to)):
            # Import the invalid-input error under a short name.
            from app.errors import InvalidInput as _II
            # Define a new error type for the window mismatch.
            class WindowMismatch(_II):
                # Give it the error code WINDOW_MISMATCH.
                code = "WINDOW_MISMATCH"
            # Refuse with a message saying both sigmas must use the same window.
            raise WindowMismatch(f"the {name} sigma window differs from the capability window: both sigmas must use the same window")
    # If the caller wants to override the minimum number of readings, do the next lines.
    if min_n is not None:
        # Import the login helpers.
        from app import auth_session
        # If logins are on and a user is logged in, trust that account, not the headers.
        if auth_session.auth_enabled() and auth_session.current_user.get() is not None:     # the account behind the request, never a header
            # Use the account email as the user and give it the quality manager role.
            x_user, x_role = auth_session.current_user.get().email, "quality_manager"
        # Import the app settings again for use in this block.
        from app import appconfig
        # Import the audit helpers.
        from app.audit import Actor, audit
        # Import the role that is allowed to override.
        from app.api.auth import OVERRIDE_ROLE
        # Import the errors used in this block.
        from app.errors import Forbidden, InvalidInput as _II, Unauthenticated
        # Read the setting that allows the override freely in a test environment.
        test_env = appconfig.get_flag("ALLOW_MIN_N_OVERRIDE", False)
        # If this is not a test environment, do the next checks.
        if not test_env:
            # If the user or role is missing, do the next line.
            if not x_user or not x_role:
                # Refuse because the user and role headers are needed.
                raise Unauthenticated("The X-User and X-Role headers are required to override the minimum number of readings")
            # If the role is not the allowed role, do the next line.
            if x_role.strip() != OVERRIDE_ROLE:
                # Refuse because only that role may override.
                raise Forbidden(f"Only the role {OVERRIDE_ROLE!r} may override the minimum number of readings")
        # If the reason is missing or shorter than 10 characters, do the next line.
        if not override_reason or len(override_reason.strip()) < 10:
            # Refuse because a proper reason is required.
            raise _II("override_reason (at least 10 characters) is required to override the minimum number of readings", reason_code="REASON_REQUIRED")
        # Write an audit record that says who overrode the minimum and why.
        await audit(Actor((x_user or "test-environment").strip(), (x_role or "test-environment").strip()), "CAPABILITY_MIN_OVERRIDE", "PARAMETER", param_id,
                    # Add the new minimum, the reason and the window to the audit record.
                    {"min_n": min_n, "reason": override_reason.strip(), "window_from": str(t_from), "window_to": str(t_to)}, None)
    # Ask the service to calculate the capability with all the chosen settings.
    out = await svc.capability(param_id, t_from, t_to, machine_id, product_id, subgroup_size, subgroup_seconds, confidence, interval, cpm_sigma,
                               # Pass the remaining settings, including whether strict mode is on.
                               transform, overall_unbiased, strict == "true", non_normal, min_n)
    # Return the result wrapped in the standard envelope with the meta information.
    return Envelope(data=CapabilityOut(**out.data), meta=build_meta(out.query_id, out.counts))


# Register a GET route for non-normal capability.
@router.get("/{param_id}/capability/non-normal", response_model=Envelope[NonNormalCapOut])
# Define the function; it takes the parameter id and the time window.
async def get_non_normal(param_id: int, from_: datetime = Query(alias="from"), to: datetime = Query(),
                         # Also take an optional machine filter and product filter.
                         machine_id: str | None = Query(default=None, min_length=1), product_id: str | None = Query(default=None, min_length=1),
                         # Also take the method: auto, fitted or empirical.
                         method: Literal["auto", "fitted", "empirical"] = Query(default="auto")):
    # Check the time window and get the start and end.
    t_from, t_to = _window(from_, to)
    # Ask the service for the non-normal capability.
    out = await svc.non_normal(param_id, t_from, t_to, machine_id, product_id, method)
    # Return the result wrapped in the standard envelope.
    return Envelope(data=NonNormalCapOut(**out.data), meta=build_meta(out.query_id, out.counts))


# Register a GET route for attribute capability.
@router.get("/{param_id}/capability/attribute", response_model=Envelope[AttrCapOut])
# Define the function; it takes the parameter id and the time window.
async def get_attribute(param_id: int, from_: datetime = Query(alias="from"), to: datetime = Query(),
                        # Also take the model to use: binomial or Poisson.
                        model: Literal["binomial", "poisson"] = Query(default="binomial")):
    # Check the time window and get the start and end.
    t_from, t_to = _window(from_, to)
    # Ask the service for the attribute capability.
    out = await svc.attribute(param_id, t_from, t_to, model)
    # Return the result wrapped in the standard envelope.
    return Envelope(data=AttrCapOut(**out.data), meta=build_meta(out.query_id, None))


# Register a POST route that fits a Box-Cox transform.
@router.post("/{param_id}/transform/box-cox/fit", response_model=Envelope[BoxCoxOut])
# Define the function; it takes the parameter id and the time window.
async def post_box_cox(param_id: int, from_: datetime = Query(alias="from"), to: datetime = Query(),
                       # Also take an optional machine filter and product filter.
                       machine_id: str | None = Query(default=None, min_length=1), product_id: str | None = Query(default=None, min_length=1),
                       # Also take a constant to add to every reading before transforming.
                       shift: float = Query(default=0.0, description="constant added to every reading before transforming")):
    # Check the time window and get the start and end.
    t_from, t_to = _window(from_, to)
    # Ask the service to fit the Box-Cox transform.
    out = await svc.box_cox_fit(param_id, t_from, t_to, machine_id, product_id, shift)
    # Return the result wrapped in the standard envelope.
    return Envelope(data=BoxCoxOut(**out.data), meta=build_meta(out.query_id, out.counts))


# Register a POST route that fits a Johnson transform.
@router.post("/{param_id}/transform/johnson/fit", response_model=Envelope[JohnsonOut])
# Define the function; it takes the parameter id and the time window.
async def post_johnson(param_id: int, from_: datetime = Query(alias="from"), to: datetime = Query(),
                       # Also take an optional machine filter and product filter.
                       machine_id: str | None = Query(default=None, min_length=1), product_id: str | None = Query(default=None, min_length=1)):
    # Check the time window and get the start and end.
    t_from, t_to = _window(from_, to)
    # Ask the service to fit the Johnson transform.
    out = await svc.johnson_fit(param_id, t_from, t_to, machine_id, product_id)
    # Return the result wrapped in the standard envelope.
    return Envelope(data=JohnsonOut(**out.data), meta=build_meta(out.query_id, out.counts))


# Register a GET route that returns the Taguchi loss.
@router.get("/{param_id}/taguchi-loss", response_model=Envelope[LossOut])
# Define the function; it takes the parameter id and the time window.
async def get_taguchi(param_id: int, from_: datetime = Query(alias="from"), to: datetime = Query(),
                      # Also take an optional machine filter and product filter.
                      machine_id: str | None = Query(default=None, min_length=1), product_id: str | None = Query(default=None, min_length=1),
                      # Also take the cost at the lower and the upper limit, if known.
                      cost_at_lsl: float | None = Query(default=None, ge=0), cost_at_usl: float | None = Query(default=None, ge=0),
                      # Also take the currency code, USD by default.
                      currency: str = Query(default="USD", min_length=1, max_length=8)):
    # Check the time window and get the start and end.
    t_from, t_to = _window(from_, to)
    # Ask the service for the Taguchi loss.
    out = await svc.taguchi_param(param_id, t_from, t_to, machine_id, product_id, cost_at_lsl, cost_at_usl, currency)
    # Return the result wrapped in the standard envelope.
    return Envelope(data=LossOut(**out.data), meta=build_meta(out.query_id, out.counts))


# Register a GET route that returns defects per unit and per million opportunities.
@quality_router.get("/dpmo", response_model=Envelope[DpmoOut])
# Define the function; it takes the parameter id and the time window.
async def get_dpmo(param_id: int = Query(), from_: datetime = Query(alias="from"), to: datetime = Query()):
    # Description text: one row for each opportunity count, so split the period if it changed.
    """DPU / DPO / DPMO from the parameter's inspections, one row per opportunity count (split the period when it changed)."""
    # Check the time window and get the start and end.
    t_from, t_to = _window(from_, to)
    # Ask the service for the DPMO numbers.
    out = await svc.dpmo(param_id, t_from, t_to)
    # Return the result wrapped in the standard envelope.
    return Envelope(data=DpmoOut(**out.data), meta=build_meta(out.query_id, None))


# Register a POST route for the Z shift calculator.
@calc_router.post("/z-shift", response_model=Envelope[ZShiftOut])
# Define the function; the request body is read into the ZShiftIn model.
async def post_z_shift(req: ZShiftIn):
    # Start a block that catches calculation errors.
    try:
        # Calculate the long-term Z from the short-term Z and the shift.
        r = cap.z_shift(req.z_st, req.shift)
    # If the calculation says the input is wrong, catch that error.
    except ValueError as e:
        # Turn it into a clear "invalid input" answer.
        raise InvalidInput(str(e)) from None
    # Return the long-term Z and PPM in an envelope; "calc" shows no database query was used.
    return Envelope(data=ZShiftOut(z_lt=r["z_lt_conventional"], ppm_lt=r["ppm_lt_conventional"]), meta=build_meta("calc", None))


# Register a POST route for the Taguchi loss calculator.
@calc_router.post("/taguchi-loss", response_model=Envelope[TaguchiCalcOut])
# Define the function; the request body is read into the TaguchiIn model.
async def post_taguchi(req: TaguchiIn):
    # If the limit equals the target, do the next line.
    if req.limit == req.target:
        # Refuse because the tolerance would have zero width.
        raise InvalidInput("limit equals target: the tolerance has zero width")
    # Start a block that catches calculation errors.
    try:
        # Calculate the loss, passing the limit as lower or upper depending on which side of the target it is.
        r = cap.taguchi_loss_function(req.target, req.limit if req.limit < req.target else None, req.limit if req.limit > req.target else None,
                                      # Pass the cost at the limit on the same side, and the value y.
                                      req.cost_at_limit if req.limit < req.target else None, req.cost_at_limit if req.limit > req.target else None, y=req.y)
    # If the calculation says the input is wrong, catch that error.
    except ValueError as e:
        # Turn it into a clear "invalid input" answer.
        raise InvalidInput(str(e)) from None
    # Return the constant k and the loss in an envelope; "calc" shows no database query was used.
    return Envelope(data=TaguchiCalcOut(k=r["k_low"] if r["k_low"] is not None else r["k_high"], loss=r["loss"]), meta=build_meta("calc", None))
