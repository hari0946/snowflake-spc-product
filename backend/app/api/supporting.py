# Import datetime, the type for dates and times.
from datetime import datetime

# Import the tools for routes and queries.
from fastapi import APIRouter, Query

# Import the app settings.
from app import appconfig
# Import the error used for bad input.
from app.errors import InvalidInput
# Import the helper that builds the meta information.
from app.meta import build_meta
# Import the shapes of the supporting requests and answers, as "M".
from app.models import supporting as M
# Import the answer wrapper and the time helper.
from app.models.schemas import Envelope, to_utc
# Import the list of error answers for the documentation.
from app.responses import ERROR_RESPONSES
# Import the supporting service.
from app.services import supporting as svc
# Import the supporting calculations, under the name sp.
from app.spc import supporting as sp

# Create the router for sampling.
sampling = APIRouter(prefix="/api/v1/sampling", tags=["sampling"], responses=ERROR_RESPONSES)
# Create the router for reliability.
reliab = APIRouter(prefix="/api/v1/reliability", tags=["reliability"], responses=ERROR_RESPONSES)
# Create the router for machines.
assets = APIRouter(prefix="/api/v1/assets", tags=["reliability"], responses=ERROR_RESPONSES)
# Create the router for the plant metric calculators.
calc = APIRouter(prefix="/api/v1/calculators", tags=["plant-metrics"], responses=ERROR_RESPONSES)
# Create the router for experiment design.
doe = APIRouter(prefix="/api/v1/doe", tags=["doe"], responses=ERROR_RESPONSES)


# Define a helper that wraps an answer in the standard format.
def _env(model, out):
    # Return the data in its shape, with the meta information.
    return Envelope(data=model(**out.data), meta=build_meta(out.query_id, out.counts))


# Define a helper that runs a pure calculation and wraps its answer.
def _calc(model, fn, *a):
    # Try to calculate.
    try:
        # Return the answer with the meta information.
        return Envelope(data=model(**fn(*a)), meta=build_meta("calc", None))
    # If the numbers are not allowed, do the next line.
    except ValueError as e:
        # Raise a bad-input error with the message.
        raise InvalidInput(str(e)) from None


# Make a POST route for the operating characteristic curve.
@sampling.post("/oc-curve", response_model=Envelope[M.OcOut])
# Define the function that answers.
async def post_oc(req: M.OcIn):
    # Calculate the curve from the plan numbers.
    return _calc(M.OcOut, sp.oc_curve, req.n, req.c, req.lot_size, req.p_max, req.points, req.hypergeometric)


# Make a POST route for AOQ.
@sampling.post("/aoq", response_model=Envelope[M.AoqOut])
# Define the function that answers.
async def post_aoq(req: M.AoqIn):
    # If rectifying inspection is not chosen, do the next line.
    if not req.rectifying:
        # Raise an error saying AOQ applies only to rectifying inspection.
        raise InvalidInput("AOQ applies to rectifying inspection only: set rectifying = true")
    # Calculate the AOQ, AOQL and ATI.
    return _calc(M.AoqOut, sp.aoq_aoql_ati, req.lot_size, req.n, req.c, req.p, req.policy)


# Make a POST route that decides a variables plan.
@sampling.post("/variables/decide", response_model=Envelope[M.VarDecideOut])
# Define the function that answers.
async def post_var_decide(req: M.VarDecideIn):
    # Run the decision and wrap the answer.
    return _env(M.VarDecideOut, await svc.variables_decide(req))


# Make a POST route that designs a variables plan.
@sampling.post("/variables/design", response_model=Envelope[M.VarDesignOut])
# Define the function that answers.
async def post_var_design(req: M.VarDesignIn):
    # Calculate the plan from the quality levels and risks.
    return _calc(M.VarDesignOut, sp.variables_plan_design, req.p1, req.alpha, req.p2, req.beta)


# Make a POST route that designs a sequential plan.
@sampling.post("/sprt/design", response_model=Envelope[M.SprtDesignOut])
# Define the function that answers.
async def post_sprt_design(req: M.SprtDesignIn):
    # Calculate the plan with the truncation setting.
    return _calc(M.SprtDesignOut, sp.sequential_sampling_sprt, req.p0, req.p1, req.alpha, req.beta, req.truncation, appconfig.get_sprt_truncation_multiple())


# Make a POST route that evaluates a sequential plan.
@sampling.post("/sprt/evaluate", response_model=Envelope[M.SprtEvalOut])
# Define the function that answers.
async def post_sprt_eval(req: M.SprtEvalIn):
    # Run the evaluation and wrap the answer.
    return _env(M.SprtEvalOut, await svc.sprt_evaluate(req))


# Make a POST route that fits a Weibull model.
@reliab.post("/weibull/fit", response_model=Envelope[M.WeibullFitOut])
# Define the function that answers.
async def post_weibull_fit(req: M.WeibullFitIn):
    # Run the fit and wrap the answer.
    return _env(M.WeibullFitOut, await svc.weibull_fit(req))


# Make a POST route that evaluates a Weibull model.
@reliab.post("/weibull/evaluate", response_model=Envelope[M.WeibullEvalOut])
# Define the function that answers.
async def post_weibull_eval(req: M.WeibullEvalIn):
    # Calculate the answer from beta, eta and time.
    return _calc(M.WeibullEvalOut, sp.weibull_evaluate, req.beta, req.eta, req.t)


# Make a GET route for the reliability of a machine.
@assets.get("/{machine_id}/reliability", response_model=Envelope[M.ReliabilityOut])
# Define the function; it takes the machine and the time window.
async def get_reliability(machine_id: str, from_: datetime = Query(alias="from"), to: datetime = Query()):
    # Turn the times into UTC without a time zone.
    a, b = to_utc(from_).replace(tzinfo=None), to_utc(to).replace(tzinfo=None)
    # If the start is not before the end, do the next line.
    if not a < b:
        # Raise an error about the times.
        raise InvalidInput("'from' must be before 'to'")
    # Run the calculation and wrap the answer.
    return _env(M.ReliabilityOut, await svc.reliability(machine_id, a, b))


# Make a POST route for OEE.
@calc.post("/oee", response_model=Envelope[M.OeeOut])
# Define the function that answers.
async def post_oee(req: M.OeeIn):
    # Run the calculation and wrap the answer.
    return _env(M.OeeOut, svc.oee(req))


# Make a POST route for the cost of poor quality.
@calc.post("/copq", response_model=Envelope[M.CopqOut])
# Define the function that answers.
async def post_copq(req: M.CopqIn):
    # Run the calculation and wrap the answer.
    return _env(M.CopqOut, svc.copq(req))


# Make a POST route for factorial effects.
@doe.post("/effects", response_model=Envelope[M.FactorialOut])
# Define the function that answers.
async def post_effects(req: M.FactorialIn):
    # Run the calculation and wrap the answer.
    return _env(M.FactorialOut, svc.doe_effects(req))


# Make a POST route for the response surface model.
@doe.post("/rsm", response_model=Envelope[M.RsmOut])
# Define the function that answers.
async def post_rsm(req: M.RsmIn):
    # Run the calculation and wrap the answer.
    return _env(M.RsmOut, svc.doe_rsm(req))


# Make a POST route for the signal-to-noise ratio.
@doe.post("/signal-to-noise", response_model=Envelope[M.SnOut])
# Define the function that answers.
async def post_sn(req: M.SnIn):
    # Run the calculation and wrap the answer.
    return _env(M.SnOut, svc.doe_sn(req))


# Make a POST route that searches for a sampling plan.
@sampling.post("/plan", response_model=Envelope[M.PlanOut])
# Define the function that answers.
async def post_plan(req: M.PlanIn):
    # A description of the search and its errors.
    """The smallest single attribute plan (n, c) with P_a(AQL) >= 1 - alpha and P_a(LTPD) <= beta. 400 for values outside (0, 1) or AQL >= LTPD; 422 NO_PLAN_FOUND
    with the closest plan and its risks when none within max_n meets both."""
    # Calculate the smallest plan that meets both risks.
    return _calc(M.PlanOut, sp.sampling_plan_search, req.aql, req.ltpd, req.alpha, req.beta, req.lot_size, req.max_n)


# Make a POST route that designs an experiment.
@doe.post("/design", response_model=Envelope[M.DesignOut])
# Define the function that answers.
async def post_design(req: M.DesignIn):
    # A description of the design and its checks.
    """A full two-level factorial design with a seeded, stored run order. A fraction is refused (generators not supplied); with param_id, an unacceptable gauge study is
    refused (409 GAUGE_NOT_ACCEPTABLE) and an unknown / expired one adds a warning. Pure computation: nothing is written."""
    # Import the error used when a condition is not met.
    from app.errors import PreconditionFailed
    # If a fraction of the design was asked for, do the next line.
    if req.fraction is not None:
        # Raise an error saying fractional designs are not available yet.
        raise InvalidInput("fractional designs are not available yet: they wait for their generators (a full two-level design only)")
    # Start a list of warnings.
    warnings: list[str] = []
    # If a parameter was given, check its measurement system.
    if req.param_id is not None:
        # Import the logic service.
        from app.services import logic as lsvc
        # Read the status of the measurement system.
        st = (await lsvc.msa_status(req.param_id)).data["status"]
        # If it is not acceptable, do the next line.
        if st == "unacceptable":
            # Raise an error asking for a gauge study first.
            raise PreconditionFailed("GAUGE_NOT_ACCEPTABLE", "The measurement system is not acceptable: run the gauge study first", msa_status=st)
        # If the status is unknown or expired, do the next line.
        if st in ("unknown", "expired"):
            # Add a warning.
            warnings.append(f"MEASUREMENT_SYSTEM_{st.upper()}")
    # Build the design with the factors, replicates, centre points and seed.
    d = sp.full_two_level_design(req.factor_names, req.replicates, req.centre_points, req.seed, req.randomise, appconfig.get_positive_int("DOE_MAX_FACTORS", sp.DOE_MAX_FACTORS_DEFAULT))
    # Return the design with the warnings.
    return Envelope(data=M.DesignOut(**d, warnings=warnings), meta=build_meta("calc", None))
