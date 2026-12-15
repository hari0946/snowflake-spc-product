# Import the datetime type, used for the start and end of the time window.
from datetime import datetime
# Import Literal, which limits a setting to a short list of allowed words.
from typing import Literal

# Import the tools that build web routes and read URL query settings.
from fastapi import APIRouter, Query

# Import the error used when the caller sends bad input.
from app.errors import InvalidInput
# Import the helper that builds the "meta" part of every answer.
from app.meta import build_meta
# Import the answer shapes for the distribution checks; "M" is a short name for them.
from app.models import distribution as M
# Import the standard envelope and the helper that converts a time to UTC.
from app.models.schemas import Envelope, to_utc
# Import the list of error answers shown in the API documentation.
from app.responses import ERROR_RESPONSES
# Import the service functions that do the real work; "svc" is a short name for them.
from app.services import distribution as svc

# Create the group of routes under /api/v1/parameters for checks on one parameter.
router = APIRouter(prefix="/api/v1/parameters", tags=["distribution"], responses=ERROR_RESPONSES)
# Create the group of routes under /api/v1/analysis for checks on numbers sent in the request.
analysis = APIRouter(prefix="/api/v1/analysis", tags=["distribution"], responses=ERROR_RESPONSES)


# Define a helper that checks the time window and returns the start and end.
def _w(from_: datetime, to: datetime):
    # Convert both times to UTC and drop the time zone so they can be compared with database times.
    a, b = to_utc(from_).replace(tzinfo=None), to_utc(to).replace(tzinfo=None)
    # If the start is not before the end, do the next line.
    if not a < b:
        # Refuse the request with a clear message.
        raise InvalidInput("'from' must be before 'to'")
    # Return the checked start and end times.
    return a, b


# Define a helper that wraps a service result in the standard envelope.
def _env(model, out):
    # Fill the answer model with the result data and attach the meta information.
    return Envelope(data=model(**out.data), meta=build_meta(out.query_id, out.counts))


# Register a GET route that returns a histogram for one parameter.
@router.get("/{param_id}/histogram", response_model=Envelope[M.HistogramOut])
# Define the function; it takes the parameter id and the time window ("from" is renamed because from is a Python word), and optional machine filter.
async def get_histogram(param_id: int, from_: datetime = Query(alias="from"), to: datetime = Query(), machine_id: str | None = Query(default=None, min_length=1),
                        # Also take an optional product filter and the number of bins (a number or the word auto).
                        product_id: str | None = Query(default=None, min_length=1), bins: str = Query(default="auto", pattern=r"^(auto|[1-9][0-9]*)$")):
    # Check the time window and get the start and end.
    a, b = _w(from_, to)
    # Ask the service for the histogram and return it in an envelope.
    return _env(M.HistogramOut, await svc.histogram(param_id, a, b, machine_id, product_id, bins))


# Register a GET route that returns a box plot for one parameter.
@router.get("/{param_id}/boxplot", response_model=Envelope[M.BoxplotOut])
# Define the function; it takes the parameter id, the time window and an optional machine filter.
async def get_boxplot(param_id: int, from_: datetime = Query(alias="from"), to: datetime = Query(), machine_id: str | None = Query(default=None, min_length=1),
                      # Also take an optional product filter and how to group the data (machine, shift, operator or none).
                      product_id: str | None = Query(default=None, min_length=1), group_by: Literal["machine", "shift", "operator", "none"] = Query(default="none")):
    # Check the time window and get the start and end.
    a, b = _w(from_, to)
    # Ask the service for the box plot and return it in an envelope.
    return _env(M.BoxplotOut, await svc.boxplot(param_id, a, b, machine_id, product_id, group_by))


# Register a GET route that runs normality tests for one parameter.
@router.get("/{param_id}/normality", response_model=Envelope[M.NormalityOut])
# Define the function; it takes the parameter id, the time window and an optional machine filter.
async def get_normality(param_id: int, from_: datetime = Query(alias="from"), to: datetime = Query(), machine_id: str | None = Query(default=None, min_length=1),
                        # Also take an optional product filter and an optional list of which tests to run.
                        product_id: str | None = Query(default=None, min_length=1), tests: str | None = Query(default=None, description="comma list of shapiro, anderson, dagostino, jarque_bera, lilliefors, ryan_joiner; default all")):
    # Check the time window and get the start and end.
    a, b = _w(from_, to)
    # Ask the service for the normality tests and return them in an envelope.
    return _env(M.NormalityOut, await svc.normality(param_id, a, b, machine_id, product_id, tests))


# Register a GET route that returns a probability plot for one parameter.
@router.get("/{param_id}/probability-plot", response_model=Envelope[M.ProbPlotOut])
# Define the function; it takes the parameter id, the time window and an optional machine filter.
async def get_probability_plot(param_id: int, from_: datetime = Query(alias="from"), to: datetime = Query(), machine_id: str | None = Query(default=None, min_length=1),
                               # Also take an optional product filter and which distribution to compare with (normal by default).
                               product_id: str | None = Query(default=None, min_length=1), dist: Literal["norm", "lognorm", "weibull_min", "gamma"] = Query(default="norm")):
    # Check the time window and get the start and end.
    a, b = _w(from_, to)
    # Ask the service for the probability plot and return it in an envelope.
    return _env(M.ProbPlotOut, await svc.probability_plot(param_id, a, b, machine_id, product_id, dist))


# Register a POST route that fits distributions to one parameter's readings.
@router.post("/{param_id}/distribution-fit", response_model=Envelope[M.DistFitOut])
# Define the function; it takes the parameter id, the time window and an optional machine filter.
async def post_distribution_fit(param_id: int, from_: datetime = Query(alias="from"), to: datetime = Query(), machine_id: str | None = Query(default=None, min_length=1),
                                # Also take an optional product filter.
                                product_id: str | None = Query(default=None, min_length=1)):
    # Check the time window and get the start and end.
    a, b = _w(from_, to)
    # Ask the service for the distribution fit and return it in an envelope.
    return _env(M.DistFitOut, await svc.distribution_fit(param_id, a, b, machine_id, product_id))


# Register a GET route that finds outliers with the modified z-score method.
@router.get("/{param_id}/outliers/modified-z", response_model=Envelope[M.ModZOut])
# Define the function; it takes the parameter id, the time window and an optional machine filter.
async def get_modified_z(param_id: int, from_: datetime = Query(alias="from"), to: datetime = Query(), machine_id: str | None = Query(default=None, min_length=1),
                         # Also take an optional product filter and the cut-off, which must be between 3.0 and 5.0.
                         product_id: str | None = Query(default=None, min_length=1), threshold: float = Query(default=3.5, ge=3.0, le=5.0)):
    # Check the time window and get the start and end.
    a, b = _w(from_, to)
    # Ask the service for the outliers and return them in an envelope.
    return _env(M.ModZOut, await svc.modified_z(param_id, a, b, machine_id, product_id, threshold))


# Register a GET route that runs the Grubbs outlier test.
@router.get("/{param_id}/outliers/grubbs", response_model=Envelope[M.GrubbsOut])
# Define the function; it takes the parameter id, the time window and an optional machine filter.
async def get_grubbs(param_id: int, from_: datetime = Query(alias="from"), to: datetime = Query(), machine_id: str | None = Query(default=None, min_length=1),
                     # Also take an optional product filter and the significance level alpha (between 0 and 1).
                     product_id: str | None = Query(default=None, min_length=1), alpha: float = Query(default=0.05, gt=0, lt=1),
                     # Also take which side to test: both, upper or lower.
                     sides: Literal["two", "upper", "lower"] = Query(default="two")):
    # Check the time window and get the start and end.
    a, b = _w(from_, to)
    # Ask the service for the Grubbs test and return it in an envelope.
    return _env(M.GrubbsOut, await svc.grubbs_for(param_id, a, b, machine_id, product_id, alpha, sides))


# Register a GET route that runs the Dixon outlier test.
@router.get("/{param_id}/outliers/dixon", response_model=Envelope[M.DixonOut])
# Define the function; it takes the parameter id, the time window and an optional machine filter.
async def get_dixon(param_id: int, from_: datetime = Query(alias="from"), to: datetime = Query(), machine_id: str | None = Query(default=None, min_length=1),
                    # Also take an optional product filter.
                    product_id: str | None = Query(default=None, min_length=1)):
    # Check the time window and get the start and end.
    a, b = _w(from_, to)
    # Ask the service for the Dixon test with a fixed level of 0.05 and return it in an envelope.
    return _env(M.DixonOut, await svc.dixon_for(param_id, a, b, machine_id, product_id, 0.05))


# Register a GET route that returns the autocorrelation of one parameter.
@router.get("/{param_id}/autocorrelation", response_model=Envelope[M.AcfOut])
# Define the function; it takes the parameter id, the time window and an optional machine filter.
async def get_autocorrelation(param_id: int, from_: datetime = Query(alias="from"), to: datetime = Query(), machine_id: str | None = Query(default=None, min_length=1),
                              # Also take an optional product filter and the largest lag to look at (1 to 100).
                              product_id: str | None = Query(default=None, min_length=1), max_lag: int = Query(default=20, ge=1, le=100)):
    # Check the time window and get the start and end.
    a, b = _w(from_, to)
    # Ask the service for the autocorrelation and return it in an envelope.
    return _env(M.AcfOut, await svc.autocorrelation(param_id, a, b, machine_id, product_id, max_lag))


# Register a GET route that tests whether readings are independent (Ljung-Box).
@router.get("/{param_id}/independence-test", response_model=Envelope[M.LjungBoxOut])
# Define the function; it takes the parameter id, the time window and an optional machine filter.
async def get_independence(param_id: int, from_: datetime = Query(alias="from"), to: datetime = Query(), machine_id: str | None = Query(default=None, min_length=1),
                           # Also take an optional product filter, an optional number of lags and the number of fitted parameters.
                           product_id: str | None = Query(default=None, min_length=1), lags: int | None = Query(default=None, ge=0), fitted_params: int = Query(default=0, ge=0)):
    # Check the time window and get the start and end.
    a, b = _w(from_, to)
    # Ask the service for the independence test and return it in an envelope.
    return _env(M.LjungBoxOut, await svc.independence(param_id, a, b, machine_id, product_id, lags, fitted_params))


# Register a GET route that runs the runs test.
@router.get("/{param_id}/runs-test", response_model=Envelope[M.RunsOut])
# Define the function; it takes the parameter id, the time window and an optional machine filter.
async def get_runs(param_id: int, from_: datetime = Query(alias="from"), to: datetime = Query(), machine_id: str | None = Query(default=None, min_length=1),
                   # Also take an optional product filter.
                   product_id: str | None = Query(default=None, min_length=1)):
    # Check the time window and get the start and end.
    a, b = _w(from_, to)
    # Ask the service for the runs test and return it in an envelope.
    return _env(M.RunsOut, await svc.runs(param_id, a, b, machine_id, product_id))


# Register a GET route that tests for a trend in the readings.
@router.get("/{param_id}/trend-test", response_model=Envelope[M.TrendOut])
# Define the function; it takes the parameter id, the time window and an optional machine filter.
async def get_trend(param_id: int, from_: datetime = Query(alias="from"), to: datetime = Query(), machine_id: str | None = Query(default=None, min_length=1),
                    # Also take an optional product filter.
                    product_id: str | None = Query(default=None, min_length=1),
                    # Also take a yes/no flag saying the readings are seasonal; that case is refused.
                    seasonal: bool = Query(default=False, description="true declares the readings seasonal: refused, the seasonal test is out of scope")):
    # Check the time window and get the start and end.
    a, b = _w(from_, to)
    # Ask the service for the trend test and return it in an envelope.
    return _env(M.TrendOut, await svc.trend(param_id, a, b, machine_id, product_id, seasonal))


# Register a POST route at /analysis/ks for the Kolmogorov-Smirnov test on numbers sent in the request.
@analysis.post("/ks", response_model=Envelope[M.KsOut])
# Define the function; the request body is read into the KsIn model.
async def post_ks(req: M.KsIn):
    # Ask the service to run the test and return it in an envelope.
    return _env(M.KsOut, await svc.ks(req))


# Register a POST route for the chi-square goodness-of-fit test.
@analysis.post("/chi-square-gof", response_model=Envelope[M.ChiSquareOut])
# Define the function; the request body is read into the ChiSquareIn model.
async def post_chi_square(req: M.ChiSquareIn):
    # Import the calculation module only when this route is used.
    from app.spc import distribution_checks as dc
    # Start a block that catches calculation errors.
    try:
        # Run the chi-square test on the observed and expected numbers sent by the caller.
        r = dc.chi_square_goodness_of_fit(req.observed, req.expected, req.expected_proportions, req.n_estimated_params, req.labels)
    # If the calculation says the input is wrong, catch that error.
    except ValueError as e:
        # Turn it into a clear "invalid input" answer for the caller.
        raise InvalidInput(str(e)) from None
    # Return the test result in an envelope; "calc" shows no database query was used.
    return Envelope(data=M.ChiSquareOut(**r), meta=build_meta("calc", None))


# Register a POST route for the Grubbs test on numbers sent in the request.
@analysis.post("/outliers/grubbs", response_model=Envelope[M.GrubbsOut])
# Define the function; the request body is read into the OutlierIn model.
async def post_grubbs(req: M.OutlierIn):
    # Ask the service to run the test and return it in an envelope.
    return _env(M.GrubbsOut, await svc.grubbs(req))


# Register a POST route for the Dixon test on numbers sent in the request.
@analysis.post("/outliers/dixon", response_model=Envelope[M.DixonOut])
# Define the function; the request body is read into the DixonIn model.
async def post_dixon(req: M.DixonIn):
    # Ask the service to run the test and return it in an envelope.
    return _env(M.DixonOut, await svc.dixon(req))
