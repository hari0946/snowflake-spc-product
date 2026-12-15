# Import types used to describe the allowed values.
from typing import Any, Literal

# Import the base model class and the Field helper.
from pydantic import BaseModel, Field

# Import the time window request shape.
from app.models.multivariate import WindowIn
# Import the UTC datetime type used for times.
from app.models.schemas import UtcDatetime


# Define one bin of a histogram.
class BinOut(BaseModel):
    # The lower edge of the bin.
    lo: float
    # The upper edge of the bin.
    hi: float
    # How many readings fall in the bin.
    count: int
    # The count expected from the normal curve with the overall sigma, empty unless given.
    expected_overall: float | None = None
    # The count expected from the normal curve with the within sigma, empty unless given.
    expected_within: float | None = None


# Define the normal curve drawn over a histogram.
class CurveOut(BaseModel):
    # The x positions of the curve.
    x: list[float]
    # The heights using the overall sigma.
    y_overall: list[float]
    # The heights using the within sigma; they can be empty.
    y_within: list[float] | None


# Define the histogram answer.
class HistogramOut(BaseModel):
    # The number of readings.
    n: int
    # The rule used to choose the bin width.
    method: Literal["freedman_diaconis", "sturges", "manual"]
    # The width of each bin.
    bin_width: float
    # The start of the first bin.
    origin: float
    # The list of bins.
    bins: list[BinOut]
    # The lower specification limit; it can be empty.
    lsl: float | None
    # The upper specification limit; it can be empty.
    usl: float | None
    # The target; it can be empty.
    target: float | None
    # The mean of the readings.
    mean: float
    # The overall sigma; it can be empty.
    sigma_overall: float | None
    # The within sigma; it can be empty.
    sigma_within: float | None
    # The normal curve; it can be empty.
    curve: CurveOut | None
    # The expected count outside the bins; it can be empty.
    expected_outside_bins: float | None


# Define one outlier of a box plot.
class OutlierOut(BaseModel):
    # The reading id.
    measurement_id: int
    # The value.
    value: float
    # Whether it is a far outlier.
    far: bool


# Define one group of a box plot.
class BoxGroupOut(BaseModel):
    # The name of the group.
    key: str
    # The number of readings.
    n: int
    # The first quartile.
    q1: float
    # The median.
    median: float
    # The third quartile.
    q3: float
    # The interquartile range.
    iqr: float
    # The lower fence; it can be empty.
    lower_fence: float | None
    # The upper fence; it can be empty.
    upper_fence: float | None
    # The low end of the whisker.
    whisker_low: float
    # The high end of the whisker.
    whisker_high: float
    # The outliers of the group.
    outliers: list[OutlierOut]
    # The total number of outliers.
    n_outliers_total: int
    # Whether only points are shown.
    points_only: bool
    # Whether the spread is too small to draw.
    spread_too_small: bool


# Define the box plot answer.
class BoxplotOut(BaseModel):
    # The list of groups.
    groups: list[BoxGroupOut]


# Define one normality test result.
class NormalityTestOut(BaseModel):
    # The name of the test.
    name: str
    # The test statistic; it can be empty.
    statistic: float | None = None
    # The adjusted statistic; it can be empty.
    statistic_adjusted: float | None = None
    # The p value; it can be empty.
    p_value: float | None = None
    # The critical value; it can be empty.
    critical_value: float | None = None
    # The critical value at 5 percent; it can be empty.
    critical_value_5pct: float | None = None
    # The parts of the statistic; they can be empty.
    components: dict[str, float | None] | None = None
    # Whether the result is approximate.
    approximate: bool | None = None
    # The plotting position rule used.
    plotting_position: str | None = None
    # Whether the test rejects normality.
    reject: bool
    # Whether the test could be run.
    valid: bool
    # A note, or empty.
    note: str | None = None


# Define the overall normality verdict.
class NormalityOverallOut(BaseModel):
    # Whether the data counts as normal; it can be empty.
    normality_ok: bool | None
    # The rule used to decide.
    rule: str


# Define the answer of the normality tests.
class NormalityOut(BaseModel):
    # The number of readings.
    n: int
    # The result of each test.
    tests: list[NormalityTestOut]
    # The overall verdict.
    overall: NormalityOverallOut
    # The skewness.
    skewness: float
    # The excess kurtosis.
    excess_kurtosis: float


# Define one point of a probability plot.
class PlotPointOut(BaseModel):
    # The plotting position.
    q: float
    # The value.
    value: float


# Define the probability plot answer.
class ProbPlotOut(BaseModel):
    # The number of readings.
    n: int
    # The plotting position rule; only Filliben is used.
    plotting_position: Literal["filliben"]
    # The points of the plot.
    points: list[PlotPointOut]
    # The slope of the fitted line.
    slope: float
    # The intercept of the fitted line.
    intercept: float
    # The correlation.
    r: float
    # The correlation squared.
    r_squared: float
    # The Anderson-Darling statistic; it can be empty.
    ad_statistic: float | None
    # The Anderson-Darling p value; it can be empty.
    ad_p: float | None
    # The confidence band; it can be empty.
    confidence_band: list[dict[str, float]] | None


# Define one candidate distribution in a fit.
class CandidateOut(BaseModel):
    # The name of the distribution.
    dist: str
    # The number of parameters.
    k: int
    # The log-likelihood; it can be empty.
    loglik: float | None
    # The AIC value; it can be empty.
    aic: float | None
    # The corrected AIC value; it can be empty.
    aicc: float | None
    # The BIC value; it can be empty.
    bic: float | None
    # The Anderson-Darling p value; it can be empty.
    ad_p: float | None
    # Whether the candidate can be chosen.
    eligible: bool
    # The reason it cannot be chosen, if any.
    reason: str | None


# Define the distribution fit answer.
class DistFitOut(BaseModel):
    # The number of readings.
    n: int
    # The list of candidates.
    candidates: list[CandidateOut]
    # The chosen distribution; it can be empty.
    selected: str | None
    # The rule used to choose it.
    selection_rule: str


# Define one point of the modified z-score answer.
class ModZPointOut(BaseModel):
    # The reading id.
    measurement_id: int
    # The time of the reading.
    measured_at: UtcDatetime
    # The value.
    value: float
    # The modified z-score.
    m: float
    # Whether the point is flagged as an outlier.
    flagged: bool


# Define the modified z-score answer.
class ModZOut(BaseModel):
    # The number of readings.
    n: int
    # The median.
    median: float
    # The median absolute deviation.
    mad: float
    # The scale used: MAD or mean absolute deviation.
    scale_used: Literal["mad", "mean_ad"] | None
    # The list of points.
    points: list[ModZPointOut]
    # How many points were flagged.
    n_flagged: int
    # The skewness.
    skewness: float
    # A reason code when a value is empty.
    reason_code: str | None = None


# Define one lag of the autocorrelation.
class LagOut(BaseModel):
    # The lag number.
    k: int
    # The autocorrelation at that lag.
    r: float
    # Whether it is significant.
    significant: bool


# Define the Ljung-Box answer.
class LjungBoxOut(BaseModel):
    # The number of readings.
    n: int
    # The number of lags used.
    h: int
    # The degrees of freedom.
    df: int
    # The Q statistic.
    q: float
    # The p value.
    p_value: float
    # Whether independence is rejected.
    reject: bool
    # The autocorrelations.
    r: list[float]
    # The lag-1 autocorrelation.
    r1: float
    # Whether a trend was detected.
    trend_detected: bool = False
    # A note, or empty.
    note: str | None = None


# Define the autocorrelation answer.
class AcfOut(BaseModel):
    # The number of readings.
    n: int
    # The mean.
    mean: float
    # The list of lags.
    lags: list[LagOut]
    # The 95 percent bound.
    bound_95: float
    # The lag-1 autocorrelation; it can be empty.
    r1: float | None
    # The verdict: independent, weak or strong.
    verdict: Literal["independent", "weak", "strong"] | None
    # Whether the sampling was regular.
    sampling_regular: bool
    # Whether a trend was detected.
    trend_detected: bool
    # The Ljung-Box result; it can be empty.
    ljung_box: LjungBoxOut | None
    # A note, or empty.
    note: str | None = None
    # Whether the result is valid.
    valid: bool = True
    # A reason code when a value is empty.
    reason_code: str | None = None


# Define the runs test answer.
class RunsOut(BaseModel):
    # The number of readings.
    n: int
    # How many are above the median.
    n_above: int
    # How many are below the median.
    n_below: int
    # How many are on the median.
    n_on_median: int
    # The number of runs; it can be empty.
    runs: int | None
    # The expected number of runs; it can be empty.
    expected_runs: float | None
    # The variance; it can be empty.
    variance: float | None
    # The z value; it can be empty.
    z: float | None
    # The p value; it can be empty.
    p_value: float | None
    # The method used for the p value.
    p_method: Literal["exact", "normal"] | None
    # The direction of the difference.
    direction: Literal["too_few", "too_many", "as_expected"] | None
    # Whether randomness is rejected.
    reject: bool
    # Whether the test is valid.
    valid: bool
    # A reason code when a value is empty.
    reason_code: str | None = None


# Define the trend test answer.
class TrendOut(BaseModel):
    # The number of readings.
    n: int
    # The S statistic.
    s: int
    # The variance of S.
    var_s: float
    # The z value.
    z: float
    # The p value.
    p_value: float
    # Kendall's tau.
    tau: float
    # The Sen slope per reading.
    sen_slope_per_reading: float
    # The Sen slope per day; it can be empty.
    sen_slope_per_day: float | None
    # The direction of the trend.
    direction: Literal["rising", "falling", "none"]
    # Whether ties were corrected.
    tie_corrected: bool
    # Whether autocorrelation was corrected.
    autocorrelation_corrected: bool
    # The method used for the p value.
    p_method: str
    # Whether the sampling was regular.
    sampling_regular: bool = True
    # Whether the Sen slope is approximate.
    sen_approximate: bool = False
    # A note, or empty.
    note: str | None = None


# Define the request of the Kolmogorov-Smirnov test.
class KsIn(BaseModel):
    # The parameter id.
    param_id: int
    # The time window.
    window: WindowIn
    # The distribution; normal unless given.
    distribution: str = "normal"
    # The distribution parameters.
    params: list[float]
    # Where the parameters came from: fixed or estimated from the same data.
    params_source: Literal["fixed", "estimated_from_same_data"] = "fixed"


# Define the answer of the Kolmogorov-Smirnov test.
class KsOut(BaseModel):
    # The distance statistic.
    d: float
    # The p value; it can be empty.
    p_value: float | None
    # The number of readings.
    n: int
    # Whether the test is valid.
    valid: bool
    # A note, or empty.
    note: str | None


# Define the request of the chi-square test.
class ChiSquareIn(BaseModel):
    # The observed counts; at least two.
    observed: list[int] = Field(min_length=2)
    # The expected counts, empty unless given.
    expected: list[float] | None = None
    # The expected proportions, empty unless given.
    expected_proportions: list[float] | None = None
    # The number of parameters estimated from the data.
    n_estimated_params: int = Field(default=0, ge=0)
    # The labels of the cells, empty unless given.
    labels: list[str] | None = None


# Define one cell of the chi-square answer.
class ChiCellOut(BaseModel):
    # The label.
    label: str
    # The observed count.
    observed: int
    # The expected count.
    expected: float
    # The contribution to the statistic.
    contribution: float


# Define the chi-square answer.
class ChiSquareOut(BaseModel):
    # The chi-square statistic.
    chi2: float
    # The degrees of freedom.
    df: int
    # The p value.
    p_value: float
    # Whether the test is valid.
    valid: bool
    # The smallest expected count.
    min_expected: float
    # A note, or empty.
    note: str | None
    # The cells.
    cells: list[ChiCellOut]


# Define the request of an outlier test.
class OutlierIn(BaseModel):
    # The parameter id.
    param_id: int
    # The time window.
    window: WindowIn
    # The significance level.
    alpha: float = Field(default=0.05, gt=0, lt=1)
    # Which sides to test: both, upper or lower.
    sides: Literal["two", "upper", "lower"] = "two"


# Define the suspect reading of an outlier test.
class SuspectOut(BaseModel):
    # The reading id.
    measurement_id: int
    # The value.
    value: float
    # The time of the reading.
    measured_at: UtcDatetime


# Define the Grubbs test answer.
class GrubbsOut(BaseModel):
    # The number of readings.
    n: int
    # The mean.
    mean: float
    # The standard deviation.
    s: float
    # The G statistic; it can be empty.
    g: float | None
    # The critical G value; it can be empty.
    g_critical: float | None
    # The p value; it can be empty.
    p_value: float | None
    # The suspect reading; it can be empty.
    suspect: SuspectOut | None
    # Whether the suspect is an outlier.
    is_outlier: bool
    # Whether the test is valid.
    valid: bool
    # A note, or empty.
    note: str | None
    # Which sides were tested.
    sides: Literal["two", "upper", "lower"] = "two"
    # A reason code when a value is empty.
    reason_code: str | None = None


# Define the request of the Dixon test.
class DixonIn(BaseModel):
    # The values, empty unless given.
    values: list[float] | None = None
    # The parameter id, empty unless given.
    param_id: int | None = None
    # The time window, empty unless given.
    window: WindowIn | None = None
    # The significance level.
    alpha: float = 0.05


# Define the Dixon test answer.
class DixonOut(BaseModel):
    # The number of readings.
    n: int
    # The ratio type used.
    ratio_type: Literal["r10", "r11", "r21", "r22"]
    # The Q value for the high end; it can be empty.
    q_high: float | None
    # The Q value for the low end; it can be empty.
    q_low: float | None
    # The Q value used; it can be empty.
    q: float | None
    # The critical Q value.
    q_critical: float
    # The suspect value; it can be empty.
    suspect_value: float | None
    # Which side the suspect is on.
    side: Literal["high", "low"] | None
    # Whether the suspect is an outlier.
    is_outlier: bool
    # Whether the test is valid.
    valid: bool
    # A note, or empty.
    note: str | None
