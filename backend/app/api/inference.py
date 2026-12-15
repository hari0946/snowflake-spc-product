# Import datetime, the type for dates and times.
from datetime import datetime
# Import Literal, a type that allows only some given values.
from typing import Literal

# Import the tools for routes and queries.
from fastapi import APIRouter, Query
# Import the base class for data shapes.
from pydantic import BaseModel

# Import the error used for bad input.
from app.errors import InvalidInput
# Import the helper that builds the meta information.
from app.meta import build_meta
# Import the inference shapes, as "M".
from app.models import inference as M
# Import the answer wrapper, the meta shape with a seed and the time helper.
from app.models.schemas import Envelope, MetaSeeded, to_utc
# Import the shape of a time window.
from app.models.multivariate import WindowIn
# Import the list of error answers for the documentation.
from app.responses import ERROR_RESPONSES
# Import the inference service.
from app.services import inference as svc

# Create the router for the analysis addresses.
router = APIRouter(prefix="/api/v1/analysis", tags=["inference"], responses=ERROR_RESPONSES)
# Create the router for the calculator addresses.
calc = APIRouter(prefix="/api/v1/calculators", tags=["inference"], responses=ERROR_RESPONSES)
# Create the router for the quality addresses.
quality = APIRouter(prefix="/api/v1/quality", tags=["inference"], responses=ERROR_RESPONSES)


# Define a helper that wraps an answer in the standard format.
def _env(model, out):
    # Return the data in its shape, with the meta information.
    return Envelope(data=model(**out.data), meta=build_meta(out.query_id, out.counts))


# Make a POST route for the one-sample t-test.
@router.post("/t-test/one-sample", response_model=Envelope[M.TTestOut])
# Define the function that answers.
async def post_one_sample(req: M.OneSampleIn):
    # Run the test and wrap the answer.
    return _env(M.TTestOut, await svc.one_sample(req))


# Make a POST route for the two-sample t-test.
@router.post("/t-test/two-sample", response_model=Envelope[M.TwoSampleOut])
# Define the function that answers.
async def post_two_sample(req: M.TwoSampleIn):
    # Run the test and wrap the answer.
    return _env(M.TwoSampleOut, await svc.two_sample(req))


# Make a POST route for the paired t-test.
@router.post("/t-test/paired", response_model=Envelope[M.PairedOut])
# Define the function that answers.
async def post_paired(req: M.PairedIn):
    # Run the test and wrap the answer.
    return _env(M.PairedOut, await svc.paired(req))


# Make a POST route for the F-test of two variances.
@router.post("/variance-test/two-sample", response_model=Envelope[M.FTestOut])
# Define the function that answers.
async def post_f_test(req: M.VarianceTestIn):
    # Run the test and wrap the answer.
    return _env(M.FTestOut, await svc.f_test(req))


# Make a POST route for Levene's test.
@router.post("/variance-test/levene", response_model=Envelope[M.LeveneOut])
# Define the function that answers.
async def post_levene(req: M.GroupedIn):
    # Run the test and wrap the answer.
    return _env(M.LeveneOut, await svc.levene(req))


# Make a POST route for Bartlett's test.
@router.post("/variance-test/bartlett", response_model=Envelope[M.BartlettOut])
# Define the function that answers.
async def post_bartlett(req: M.GroupedIn):
    # Run the test and wrap the answer.
    return _env(M.BartlettOut, await svc.bartlett(req))


# Make a POST route for the one-way ANOVA.
@router.post("/anova/one-way", response_model=Envelope[M.AnovaOut])
# Define the function that answers.
async def post_anova(req: M.GroupedIn):
    # Run the test and wrap the answer.
    return _env(M.AnovaOut, await svc.anova(req))


# Make a POST route for the Tukey comparison.
@router.post("/anova/tukey", response_model=Envelope[M.TukeyOut])
# Define the function that answers.
async def post_tukey(req: M.GroupedIn):
    # Run the test and wrap the answer.
    return _env(M.TukeyOut, await svc.tukey(req))


# Define the shape of the answer of the Kruskal-Wallis test.
class KruskalEnvelope(BaseModel):
    # The data of the answer.
    data: M.KruskalOut
    # The meta information, with a seed.
    meta: MetaSeeded


# Make a POST route for the Kruskal-Wallis test.
@router.post("/kruskal-wallis", response_model=KruskalEnvelope)
# Define the function that answers.
async def post_kruskal(req: M.GroupedIn):
    # Run the test.
    out = await svc.kruskal(req)
    # Build the meta information.
    meta = build_meta(out.query_id, out.counts)
    # Return the answer with the seed.
    return KruskalEnvelope(data=M.KruskalOut(**out.data), meta=MetaSeeded(**meta.model_dump(), seed=out.data.get("seed")))


# Make a POST route for the Mann-Whitney test.
@router.post("/mann-whitney", response_model=Envelope[M.MannWhitneyOut])
# Define the function that answers.
async def post_mann_whitney(req: M.MannWhitneyIn):
    # Run the test and wrap the answer.
    return _env(M.MannWhitneyOut, await svc.mann_whitney(req))


# Make a POST route for the proportion test.
@router.post("/proportion-test", response_model=Envelope[M.ProportionOut])
# Define the function that answers.
async def post_proportion(req: M.ProportionIn):
    # Run the test and wrap the answer.
    return _env(M.ProportionOut, await svc.proportions(req))


# Make a POST route for the chi-square test of independence.
@router.post("/chi-square-independence", response_model=Envelope[M.IndependenceOut])
# Define the function that answers.
async def post_independence(req: M.IndependenceIn):
    # A description: it takes the table of counts directly.
    """Takes the contingency table of counts directly (rows x columns); the DimensionSpec form of the prompt is not available."""
    # Run the test and wrap the answer.
    return _env(M.IndependenceOut, await svc.independence(req))


# Make a POST route for correlation.
@router.post("/correlation", response_model=Envelope[M.CorrelationOut])
# Define the function that answers.
async def post_correlation(req: M.CorrelationIn):
    # Run the calculation and wrap the answer.
    return _env(M.CorrelationOut, await svc.correlation(req))


# Make a GET route for the correlation matrix.
@router.get("/correlation-matrix", response_model=Envelope[M.CorrelationMatrixOut])
# Define the function; it takes the parameter ids and the time window.
async def get_correlation_matrix(param_ids: str = Query(description="comma-separated parameter ids"), from_: datetime = Query(alias="from"), to: datetime = Query()):
    # Try to read the ids.
    try:
        # Turn the comma-separated text into numbers.
        ids = [int(v) for v in param_ids.split(",") if v.strip()]
    # If the text is not numbers, do the next line.
    except ValueError:
        # Raise an error asking for comma-separated whole numbers.
        raise InvalidInput("param_ids must be comma-separated integers") from None
    # If fewer than two different ids were given, do the next line.
    if len(ids) < 2 or len(set(ids)) != len(ids):
        # Raise an error asking for two different ids.
        raise InvalidInput("give at least two distinct parameter ids")
    # Build the time window.
    w = WindowIn(**{"from": to_utc(from_), "to": to_utc(to)})
    # Run the calculation and wrap the answer.
    return _env(M.CorrelationMatrixOut, await svc.correlation_matrix(ids, w))


# Make a POST route for simple regression.
@router.post("/regression/simple", response_model=Envelope[M.SimpleRegOut])
# Define the function that answers.
async def post_simple_regression(req: M.SimpleRegIn):
    # Run the calculation and wrap the answer.
    return _env(M.SimpleRegOut, await svc.simple_regression(req))


# Make a POST route for multiple regression.
@router.post("/regression/multiple", response_model=Envelope[M.MultipleRegOut])
# Define the function that answers.
async def post_multiple_regression(req: M.MultipleRegIn):
    # Run the calculation and wrap the answer.
    return _env(M.MultipleRegOut, await svc.multiple_regression(req))


# Make a POST route for variance components.
@router.post("/variance-components", response_model=Envelope[M.VarianceComponentsOut])
# Define the function that answers.
async def post_variance_components(req: M.VarianceComponentsIn):
    # Run the calculation and wrap the answer.
    return _env(M.VarianceComponentsOut, await svc.variance_components(req))


# Make a POST route for the sample size calculator.
@calc.post("/sample-size", response_model=Envelope[M.SampleSizeOut])
# Define the function that answers.
async def post_sample_size(req: M.SampleSizeIn):
    # Run the calculation and wrap the answer.
    return _env(M.SampleSizeOut, svc.sample_size(req))


# Make a POST route for the power calculator.
@calc.post("/power", response_model=Envelope[M.PowerOut])
# Define the function that answers.
async def post_power(req: M.PowerIn):
    # Run the calculation and wrap the answer.
    return _env(M.PowerOut, svc.power(req))


# Make a GET route for the Pareto chart.
@quality.get("/pareto", response_model=Envelope[M.ParetoOut])
# Define the function; it takes the parameter, the grouping and the weight.
async def get_pareto(param_id: int = Query(), dimension: Literal["defect_class", "downtime_reason"] = Query(default="defect_class"),
                     # It also takes how many causes to list.
                     weight: Literal["count", "cost", "duration"] = Query(default="count"), top: int = Query(default=10, ge=1, le=100),
                     # It also takes the time window.
                     from_: datetime = Query(alias="from"), to: datetime = Query()):
    # Turn the times into UTC without a time zone.
    a, b = to_utc(from_).replace(tzinfo=None), to_utc(to).replace(tzinfo=None)
    # If the start is not before the end, do the next line.
    if not a < b:
        # Raise an error about the times.
        raise InvalidInput("'from' must be before 'to'")
    # Run the calculation and wrap the answer.
    return _env(M.ParetoOut, await svc.pareto(param_id, dimension, weight, top, a, b))
