# Import Literal, a type that allows only some given values.
from typing import Literal
# Import APIRouter and Query, the tools for routes and query values.
from fastapi import APIRouter, Query
# Import BaseModel, the base class for data shapes.
from pydantic import BaseModel

# Import the error used for bad input.
from app.errors import InvalidInput
# Import the helper that builds the meta information.
from app.meta import build_meta
# Import the run length shapes, as "M".
from app.models import run_length as M
# Import the answer wrapper and the meta shape with a seed.
from app.models.schemas import Envelope, MetaSeeded
# Import the list of error answers for the documentation.
from app.responses import ERROR_RESPONSES
# Import the run length service.
from app.services import run_length as svc

# Create the router for the chart addresses.
router = APIRouter(prefix="/api/v1/charts", tags=["run-length"], responses=ERROR_RESPONSES)
# Create the router for the calculator addresses.
calc = APIRouter(prefix="/api/v1/calculators", tags=["run-length"], responses=ERROR_RESPONSES)
# Create the router for the rule set addresses.
rule_sets = APIRouter(prefix="/api/v1/rule-sets", tags=["run-length"], responses=ERROR_RESPONSES)


# Define a helper that wraps an answer in the standard format.
def _env(model, out):
    # Return the data in its shape, with the meta information.
    return Envelope(data=model(**out.data), meta=build_meta(out.query_id, None))


# Make a GET route for the average run length of a chart.
@router.get("/{chart_id}/arl", response_model=Envelope[M.ArlOut])
# Define the function; it takes the chart number and the shift in sigmas.
async def get_arl(chart_id: int, shift: float = Query(default=0.0, description="mean shift in sigmas of individual readings"),
                  # It also takes the sampling interval.
                  interval_seconds: float | None = Query(default=None, gt=0, description="configured sampling interval; default: observed in the baseline"),
                  # It also takes the rate per hour and a list of rules.
                  rate_per_hour: float | None = Query(default=None, ge=0), rules: str | None = Query(default=None, description="comma list, e.g. WE1,WE2,WE3,WE4")):
    # Cut the list of rules into separate codes, or use nothing.
    rl = [r.strip() for r in rules.split(",") if r.strip()] if rules else None
    # Run the calculation and wrap the answer.
    return _env(M.ArlOut, await svc.chart_arl(chart_id, shift, interval_seconds, rate_per_hour, rl))


# Make a POST route for the run length calculator.
@calc.post("/arl", response_model=Envelope[M.ArlCalcOut])
# Define the function that runs when it is asked.
async def post_arl(req: M.ArlCalcIn):
    # Run the calculation and wrap the answer.
    return _env(M.ArlCalcOut, svc.calc_arl(req))


# Make a POST route for the X-bar chart power.
@calc.post("/xbar-power", response_model=Envelope[M.XbarPowerOut])
# Define the function that runs when it is asked.
async def post_xbar_power(req: M.XbarPowerIn):
    # Run the calculation and wrap the answer.
    return _env(M.XbarPowerOut, await svc.xbar_power(req))


# Make a POST route for the average time to signal.
@calc.post("/ats", response_model=Envelope[M.AtsOut])
# Define the function that runs when it is asked.
async def post_ats(req: M.AtsIn):
    # Run the calculation and wrap the answer.
    return _env(M.AtsOut, svc.ats(req))


# Make a POST route for the subgroup size.
@calc.post("/subgroup-size", response_model=Envelope[M.SubgroupSizeOut])
# Define the function that runs when it is asked.
async def post_subgroup_size(req: M.SubgroupSizeIn):
    # Run the calculation and wrap the answer.
    return _env(M.SubgroupSizeOut, await svc.subgroup_size(req))


# Define the shape of the answer of the rule run length route.
class RuleEnvelope(BaseModel):
    # The data of the answer.
    data: M.RuleArlOut
    # The meta information, with a seed.
    meta: MetaSeeded


# Make a GET route for the run length of a set of rules.
@rule_sets.get("/arl", response_model=RuleEnvelope)
# Define the function; it takes the rules and the shift.
async def get_rule_arl(rules: str = Query(description="comma list of rule codes, e.g. WE1,WE2,WE3,WE4"), shift: float = Query(default=0.0, allow_inf_nan=False),
                       # It also takes the method and the number of simulation runs.
                       method: Literal["markov", "simulation"] = Query(default="markov"), n_runs: int = Query(default=200000, ge=2, le=1_000_000, description="simulation runs (capped at 1 000 000)")):
    # Cut the list of rules into separate codes.
    rl = [r.strip() for r in rules.split(",") if r.strip()]
    # If no rule was given, do the next line.
    if not rl:
        # Raise an error asking for at least one rule.
        raise InvalidInput("give at least one rule")
    # Run the calculation.
    out = await svc.rule_arl(rl, shift, method, n_runs)
    # Build the meta information.
    meta = build_meta(out.query_id, out.counts)
    # Return the answer with the seed, which is given only for a simulation.
    return RuleEnvelope(data=M.RuleArlOut(**out.data), meta=MetaSeeded(**meta.model_dump(), seed=out.data.get("seed", 12345) if method == "simulation" else None))
