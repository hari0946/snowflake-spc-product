# Import Any and Literal to describe flexible values and fixed choices.
from typing import Any, Literal

# Import the base model class and Field to describe each input and output value.
from pydantic import BaseModel, Field

# Import the time window shape from the multivariate models.
from app.models.multivariate import WindowIn
# Import the UTC date and time type.
from app.models.schemas import UtcDatetime


# Define the input for an operating characteristic curve.
class OcIn(BaseModel):
    # The sample size, at least 1.
    n: int = Field(ge=1)
    # The number of defects allowed in the sample, at least 0.
    c: int = Field(ge=0)
    # The optional lot size, at least 1.
    lot_size: int | None = Field(default=None, ge=1)
    # The optional largest defect rate to draw, above 0 and up to 1.
    p_max: float | None = Field(default=None, gt=0, le=1, allow_inf_nan=False)
    # Whether to use the hypergeometric model instead of the binomial one.
    hypergeometric: bool | None = None
    # The number of points on the curve, between 2 and 2000.
    points: int = Field(default=101, ge=2, le=2000, description="grid points of the curve (capped at 2 000)")


# Define one point of the curve.
class OcPointOut(BaseModel):
    # The defect rate.
    p: float
    # The chance the lot is accepted.
    pa: float


# Define the output of the operating characteristic curve.
class OcOut(BaseModel):
    # Which model was used.
    model: Literal["binomial", "hypergeometric"]
    # The curve points.
    curve: list[OcPointOut]
    # The defect rate at which the chance of acceptance is 95 percent.
    p_at_95: float
    # The defect rate at which the chance of acceptance is 50 percent.
    p_at_50: float
    # The defect rate at which the chance of acceptance is 10 percent.
    p_at_10: float
    # An optional note for the reader.
    note: str | None


# Define the input for the average outgoing quality calculation.
class AoqIn(BaseModel):
    # The lot size, at least 2.
    lot_size: int = Field(ge=2)
    # The sample size, at least 1.
    n: int = Field(ge=1)
    # The number of defects allowed, at least 0.
    c: int = Field(ge=0)
    # The optional defect rate to calculate for, from 0 to 1.
    p: float | None = Field(default=None, ge=0, le=1, allow_inf_nan=False)
    # What happens to defects found: replace or remove them.
    policy: Literal["replace", "remove"] = "replace"
    # Whether rejected lots are fully inspected and fixed.
    rectifying: bool = True


# Define one point of the quality curve.
class AoqPointOut(BaseModel):
    # The defect rate.
    p: float
    # The chance the lot is accepted.
    pa: float
    # The average outgoing quality at that rate.
    aoq: float
    # The average total items inspected at that rate.
    ati: float


# Define the output of the average outgoing quality calculation.
class AoqOut(BaseModel):
    # The chance of acceptance at the given rate, if one was given.
    pa: float | None = None
    # The average outgoing quality at the given rate, if one was given.
    aoq: float | None = None
    # The average total inspected at the given rate, if one was given.
    ati: float | None = None
    # The worst-case average outgoing quality limit.
    aoql: float
    # The defect rate at which that worst case happens.
    p_at_aoql: float
    # The method used to find the limit.
    aoql_method: Literal["optimiser", "grid"] = "optimiser"
    # The curve points.
    curve: list[AoqPointOut]
    # A note for the reader.
    note: str


# Define the input for a variables acceptance decision.
class VarDecideIn(BaseModel):
    # The measured values, if sent directly.
    values: list[float] | None = None
    # The parameter ID, if values are read from the database.
    param_id: int | None = None
    # The time window, if values are read from the database.
    window: WindowIn | None = None
    # The acceptability constant k, left out when a stored plan is chosen.
    k: float | None = Field(default=None, gt=0, allow_inf_nan=False, description="acceptability constant; omit it when aql and code_letter select a stored plan")
    # The sample size of the plan.
    n: int | None = Field(default=None, ge=2, description="the plan's sample size; the sample must match")
    # The lower specification limit.
    lsl: float | None = Field(default=None, allow_inf_nan=False)
    # The upper specification limit.
    usl: float | None = Field(default=None, allow_inf_nan=False)
    # The acceptable quality level of a stored plan.
    aql: str | None = Field(default=None, max_length=20)
    # The code letter of a stored plan.
    code_letter: str | None = Field(default=None, max_length=5)
    # Which limit side is being tested.
    side: Literal["upper", "lower", "both"] | None = Field(default=None, description="the limit side being tested; its limit must be given")


# Define the output of a variables acceptance decision.
class VarDecideOut(BaseModel):
    # The number of values used.
    n: int
    # Their average.
    mean: float
    # Their standard deviation.
    s: float
    # The quality index for the upper limit.
    q_upper: float | None
    # The quality index for the lower limit.
    q_lower: float | None
    # The acceptability constant used.
    k: float
    # The decision: accept or reject.
    decision: Literal["accept", "reject"]
    # Which side decided the result.
    limiting_side: Literal["upper", "lower"] | None
    # The p-value of the normality check.
    normality_p: float | None
    # Any warnings.
    warnings: list[str]
    # The version of the plan table used.
    plan_table_version: str | None = None


# Define the input for designing a variables sampling plan.
class VarDesignIn(BaseModel):
    # The acceptable defect rate, between 0 and 1.
    p1: float = Field(gt=0, lt=1)
    # The risk of rejecting a good lot, below 0.5.
    alpha: float = Field(gt=0, lt=0.5)
    # The unacceptable defect rate, between 0 and 1.
    p2: float = Field(gt=0, lt=1)
    # The risk of accepting a bad lot, below 0.5.
    beta: float = Field(gt=0, lt=0.5)


# Define the output of the plan design.
class VarDesignOut(BaseModel):
    # The sample size, rounded up.
    n: int
    # The sample size before rounding.
    n_raw: float
    # The acceptability constant.
    k: float
    # The chance of acceptance at the first defect rate.
    pa_at_p1: float
    # The chance of acceptance at the second defect rate.
    pa_at_p2: float
    # The curve of the plan.
    oc_curve: list[OcPointOut]


# Define the input for designing a sequential probability ratio test.
class SprtDesignIn(BaseModel):
    # The defect rate that is acceptable.
    p0: float = Field(gt=0, lt=1)
    # The defect rate that is not acceptable.
    p1: float = Field(gt=0, lt=1)
    # The risk of rejecting a good lot.
    alpha: float = Field(gt=0, lt=0.5)
    # The risk of accepting a bad lot.
    beta: float = Field(gt=0, lt=0.5)
    # The optional maximum number of items before the test stops.
    truncation: int | None = Field(default=None, ge=1, description="maximum items; absent -> a multiple of the fixed-sample size from APP_CONFIG SPRT_TRUNCATION_MULTIPLE (3)")


# Define the output of the sequential test design.
class SprtDesignOut(BaseModel):
    # The first defect rate.
    p0: float
    # The second defect rate.
    p1: float
    # The first risk.
    alpha: float
    # The second risk.
    beta: float
    # The natural log of the accept threshold.
    ln_a: float
    # The natural log of the reject threshold.
    ln_b: float
    # The accept threshold.
    a: float
    # The reject threshold.
    b: float
    # The first line intercept.
    h1: float
    # The second line intercept.
    h2: float
    # The slope of the decision lines.
    slope: float
    # The step taken for a defective item.
    g_defective: float
    # The step taken for a good item.
    g_good: float
    # The fewest items needed to accept.
    min_items_to_accept: int
    # The fewest defectives needed to reject.
    min_defectives_to_reject: int
    # The average sample number at the first rate.
    asn_at_p0: float
    # The average sample number at the second rate.
    asn_at_p1: float
    # The sample size of the matching fixed plan.
    n_fixed: float
    # The maximum number of items.
    m_max: int
    # Whether the maximum came from the request or the settings.
    truncation_source: Literal["request", "config"] = "config"


# Define the input for running a sequential test.
class SprtEvalIn(BaseModel):
    # The design of the test.
    design: SprtDesignIn
    # The results, one 0 or 1 per item in order.
    results: list[int] | None = Field(default=None, description="0/1 per item in inspection order; or give param_id and window to read the inspections")
    # The parameter ID, if inspections are read from the database.
    param_id: int | None = None
    # The time window, if inspections are read from the database.
    window: WindowIn | None = None


# Define one point on the test path.
class SprtPointOut(BaseModel):
    # The number of items.
    m: int
    # The number of defectives.
    d: int
    # The log likelihood ratio.
    llr: float


# Define the output of running a sequential test.
class SprtEvalOut(BaseModel):
    # The number of items used.
    m: int
    # The number of defectives found.
    d: int
    # The log likelihood ratio at the end.
    llr: float
    # The state: continue, accept or reject.
    state: Literal["continue", "accept", "reject"]
    # The item at which the decision was made.
    decided_at_item: int | None
    # The path of the test.
    path: list[SprtPointOut]
    # The number of items ignored after the decision.
    ignored_after_decision: int
    # Whether the test was cut off at the maximum.
    truncated: bool
    # Where the results came from.
    source: Literal["request", "inspections"] = "request"
    # How the items were ordered.
    ordered_by: str | None = None


# Define one observation for a Weibull fit.
class WeibullObsIn(BaseModel):
    # The time of the observation.
    time: float = Field(allow_inf_nan=False)
    # Whether the item failed or was still running (suspended).
    status: Literal["failed", "suspended"]


# Define the input for a Weibull fit.
class WeibullFitIn(BaseModel):
    # The times of failures.
    failures: list[float] | None = None
    # The times of suspensions, empty by default.
    suspensions: list[float] = []
    # The observations with a status each, as an alternative to the two lists above.
    observations: list[WeibullObsIn] | None = Field(default=None, description="times each paired with a status flag (failed or suspended); instead of failures / suspensions")


# Define the shape and scale from a second method.
class McOut(BaseModel):
    # The shape value, beta.
    beta: float
    # The scale value, eta.
    eta: float


# Define the output of a Weibull fit.
class WeibullFitOut(BaseModel):
    # The number of failures.
    n_failures: int
    # The number of suspensions.
    n_suspensions: int
    # The fitted shape.
    beta: float
    # The fitted scale.
    eta: float
    # The log likelihood of the fit.
    loglik: float
    # The confidence range of the shape.
    beta_ci: list[float]
    # The confidence range of the scale.
    eta_ci: list[float]
    # The method used.
    method: str
    # The result of the rank regression method.
    median_rank_regression: McOut | None
    # The reliability at the chosen time.
    reliability: float
    # The unreliability at the chosen time.
    unreliability: float
    # The hazard rate.
    hazard: float | None
    # The mean time to failure.
    mttf: float
    # The time by which 10 percent fail.
    b10: float
    # The time by which 50 percent fail.
    b50: float
    # A note about the mean time to failure.
    mttf_note: str | None = None
    # How well the points fit a straight line on the plot.
    plot_r2: float | None = None
    # Whether several failure modes may be mixed.
    mixed_modes_suspected: bool = False
    # Advice for the reader.
    advice: str | None = None
    # A general note.
    note: str | None = None


# Define the input for evaluating a Weibull model.
class WeibullEvalIn(BaseModel):
    # The shape.
    beta: float = Field(allow_inf_nan=False)
    # The scale.
    eta: float = Field(allow_inf_nan=False)
    # The time to evaluate at, at least 0.
    t: float = Field(ge=0, allow_inf_nan=False)


# Define the output of evaluating a Weibull model.
class WeibullEvalOut(BaseModel):
    # The reliability.
    reliability: float
    # The unreliability.
    unreliability: float
    # The hazard rate.
    hazard: float | None
    # The mean time to failure.
    mttf: float
    # The time by which 10 percent fail.
    b10: float
    # The time by which 50 percent fail.
    b50: float
    # A note for the reader.
    note: str | None
    # A note about the mean time to failure.
    mttf_note: str | None = None


# Define the output of the machine reliability figures.
class ReliabilityOut(BaseModel):
    # The scheduled hours.
    scheduled_h: float
    # The planned downtime hours.
    planned_down_h: float
    # The unplanned downtime hours.
    unplanned_down_h: float
    # The operating hours.
    operating_h: float
    # The number of failures.
    failures: int
    # The number of micro stops.
    micro_stops: int
    # The mean time between failures in hours.
    mtbf_h: float | None
    # The lower 95 percent limit of that time.
    mtbf_lower_95_h: float | None
    # The mean time to repair in hours.
    mttr_h: float | None
    # The availability.
    availability: float | None
    # The failure rate per hour.
    failure_rate_per_h: float | None
    # Whether an event is still open.
    open_event: bool
    # The number of events.
    n_events: int = 0
    # The number of events merged together.
    n_merged: int = 0


# Define one row of input for the overall equipment effectiveness calculation.
class OeeRowIn(BaseModel):
    # An optional label for the row.
    key: str | None = Field(default=None, max_length=50)
    # The planned minutes.
    planned_min: float = Field(allow_inf_nan=False)
    # The minutes the machine ran.
    run_min: float = Field(allow_inf_nan=False)
    # The total count made.
    total_count: float = Field(ge=0, allow_inf_nan=False)
    # The good count made.
    good_count: float = Field(ge=0, allow_inf_nan=False)
    # The ideal time per item, needed for the calculation.
    ideal_cycle_min: float | None = Field(default=None, allow_inf_nan=False, description="missing or zero -> 409 CYCLE_TIME_REQUIRED")
    # The start of the count period.
    count_from: UtcDatetime | None = None
    # The end of the count period.
    count_to: UtcDatetime | None = None
    # The start of the stops period.
    stops_from: UtcDatetime | None = None
    # The end of the stops period.
    stops_to: UtcDatetime | None = None


# Define the input for the effectiveness calculation.
class OeeIn(BaseModel):
    # The list of rows, at least one.
    rows: list[OeeRowIn] = Field(min_length=1)


# Define one row of the effectiveness output.
class OeeRowOut(BaseModel):
    # The row label.
    key: str
    # The planned minutes.
    planned_min: float
    # The minutes the machine ran.
    run_min: float
    # The total count made.
    total_count: float
    # The good count made.
    good_count: float
    # The availability.
    availability: float
    # The performance.
    performance: float | None
    # The performance before it was capped.
    performance_uncapped: float | None
    # The quality.
    quality: float | None
    # The overall effectiveness.
    oee: float
    # Whether the performance was capped.
    performance_capped: bool


# Define the totals of the effectiveness output.
class OeeTotalsOut(BaseModel):
    # The planned minutes.
    planned_min: float
    # The minutes the machine ran.
    run_min: float
    # The total count made.
    total_count: float
    # The good count made.
    good_count: float
    # The availability.
    availability: float
    # The performance.
    performance: float | None
    # The performance before it was capped.
    performance_uncapped: float | None
    # The quality.
    quality: float | None
    # The overall effectiveness.
    oee: float
    # Whether the performance was capped.
    performance_capped: bool


# Define the losses part of the effectiveness output.
class OeeLossesOut(BaseModel):
    # The minutes lost to availability.
    availability_min: float
    # The minutes lost to performance.
    performance_min: float
    # The minutes lost to quality.
    quality_min: float


# Define the full effectiveness output.
class OeeOut(BaseModel):
    # The rows.
    rows: list[OeeRowOut]
    # The totals.
    totals: OeeTotalsOut
    # The losses.
    losses: OeeLossesOut


# Define one cost entry for the cost of poor quality.
class CopqEntryIn(BaseModel):
    # The period the cost belongs to.
    period: str
    # The cost category.
    category: Literal["prevention", "appraisal", "internal_failure", "external_failure"]
    # The amount of money.
    amount: float = Field(allow_inf_nan=False)
    # The currency, USD by default.
    currency: str = Field(default="USD", min_length=1, max_length=10)


# Define the input for the cost of poor quality.
class CopqIn(BaseModel):
    # The list of cost entries.
    entries: list[CopqEntryIn]
    # Optional sales figures per period.
    sales: dict[str, float] | None = None


# Define one output row of the cost of poor quality.
class CopqRowOut(BaseModel):
    # The period.
    period: str
    # The prevention cost.
    prevention: float
    # The appraisal cost.
    appraisal: float
    # The internal failure cost.
    internal_failure: float
    # The external failure cost.
    external_failure: float
    # The cost of poor quality.
    copq: float
    # The cost of quality.
    coq: float
    # The cost of poor quality as a percentage of sales.
    copq_pct_sales: float | None
    # The cost of quality as a percentage of sales.
    coq_pct_sales: float | None
    # The categories that were not recorded.
    not_recorded: list[str]


# Define the output of the cost of poor quality.
class CopqOut(BaseModel):
    # The rows.
    rows: list[CopqRowOut]
    # The currency used.
    currency: str | None
    # The definition used for the cost of poor quality.
    copq_definition: str
    # Whether there were no entries.
    empty: bool
    # An optional message.
    message: str | None = None


# Define the input for a factorial experiment.
class FactorialIn(BaseModel):
    # The levels of each factor for each run, at least two runs.
    levels: list[list[int]] = Field(min_length=2)
    # The measured responses for each run.
    responses: list[list[float]] = Field(min_length=2)
    # Optional names of the factors.
    names: list[str] | None = None
    # Optional responses of the centre points.
    centre: list[float] | None = None
    # The significance level, 0.05 by default.
    alpha: float = Field(default=0.05, gt=0, lt=1)


# Define one effect in the factorial output.
class EffectOut(BaseModel):
    # The name of the term.
    term: str
    # The size of the effect.
    effect: float
    # The coefficient.
    coefficient: float
    # The standard error.
    std_error: float | None
    # The t value.
    t: float | None
    # The p-value.
    p_value: float | None
    # Whether the effect is significant.
    significant: bool
    # The method used to judge it.
    method: Literal["replicate_t", "lenth"]


# Define the curvature check of the factorial output.
class CurvatureOut(BaseModel):
    # The size of the curvature.
    curvature: float
    # The number of centre points.
    n_centre: int
    # The t value.
    t: float | None
    # The p-value.
    p_value: float | None


# Define the output of a factorial experiment.
class FactorialOut(BaseModel):
    # The number of runs.
    n_runs: int
    # The number of replicates.
    replicates: int
    # The effects.
    effects: list[EffectOut]
    # Which effects are mixed up with each other.
    aliases: dict[str, Any] | None
    # The grand mean.
    grand_mean: float
    # The error variance.
    error_variance: float | None = None
    # The error degrees of freedom.
    error_df: int | None = None
    # The pseudo standard error.
    pse: float | None = None
    # The degrees of freedom of the Lenth method.
    lenth_df: float | None = None
    # A note for the reader.
    note: str | None = None
    # The curvature check, if any.
    curvature: CurvatureOut | None = None
    # Whether the design is full or fractional.
    design: Literal["full", "fractional"] = "full"


# Define the input for a response surface fit.
class RsmIn(BaseModel):
    # The settings of each run, at least three.
    x: list[list[float]] = Field(min_length=3)
    # The responses, at least three.
    y: list[float] = Field(min_length=3)
    # Optional centre of the settings.
    centre: list[float] | None = None
    # Optional half range of each setting, all above 0.
    half_range: list[float] | None = Field(default=None, description="every value above 0")


# Define one coefficient in the response surface output.
class RsmCoefOut(BaseModel):
    # The name of the term.
    term: str
    # The estimate.
    estimate: float
    # The standard error.
    std_error: float | None
    # The p-value.
    p_value: float | None


# Define the output of a response surface fit.
class RsmOut(BaseModel):
    # The coefficients.
    coefficients: list[RsmCoefOut]
    # The R-squared.
    r_squared: float | None
    # The adjusted R-squared.
    adj_r_squared: float | None
    # Whether the model uses all the data with nothing left to test.
    saturated: bool
    # The p-value of the lack of fit test.
    lack_of_fit_p: float | None
    # The stationary point in coded units.
    stationary_point_coded: list[float] | None
    # The stationary point in natural units.
    stationary_point_natural: list[float] | None
    # The predicted response at that point.
    predicted_at_stationary: float | None
    # Whether the point is a maximum, minimum or saddle.
    nature: Literal["maximum", "minimum", "saddle"] | None
    # Whether the point is inside the tested region.
    inside_region: bool | None
    # Whether the point is an extrapolation.
    extrapolation: bool | None = None
    # The eigenvalues.
    eigenvalues: list[float]
    # The direction of steepest ascent.
    steepest_ascent: list[float] | None
    # A note for the reader.
    note: str | None
    # The recommendation to run confirmation experiments.
    recommendation: str = "Run confirmation experiments at the predicted optimum"


# Define the input for a signal-to-noise analysis.
class SnIn(BaseModel):
    # The levels of the factors for each run.
    levels: list[list[float]] = Field(min_length=1)
    # The responses for each run.
    responses: list[list[float]] = Field(min_length=1)
    # The type: larger is better, smaller is better, or nominal.
    type: Literal["larger", "smaller", "nominal", "nominal_target"]
    # The target, for the nominal type.
    target: float | None = None
    # Optional names of the factors.
    names: list[str] | None = None


# Define one run in the signal-to-noise output.
class SnRunOut(BaseModel):
    # The run number.
    run_no: int
    # The number of responses.
    n: int
    # The mean.
    mean: float
    # The standard deviation.
    s: float | None
    # The signal-to-noise ratio in decibels.
    sn_db: float | None
    # The reason a value is missing.
    reason: str | None
    # A code for that reason.
    reason_code: str | None = None
    # A note for the reader.
    note: str | None = None


# Define one factor effect in the signal-to-noise output.
class SnEffectOut(BaseModel):
    # The factor name.
    factor: str
    # The level of the factor.
    level: float
    # The mean signal-to-noise ratio at that level.
    mean_sn: float | None


# Define the output of the signal-to-noise analysis.
class SnOut(BaseModel):
    # The runs.
    runs: list[SnRunOut]
    # The factor effects.
    factor_effects: list[SnEffectOut]
    # The best level of each factor.
    best_levels: dict[str, float]


# Define the input for designing a sampling plan.
class PlanIn(BaseModel):
    # The acceptable quality level, as a fraction between 0 and 1.
    aql: float = Field(allow_inf_nan=False, description="acceptable quality level (fraction defective), strictly between 0 and 1")
    # The lot tolerance defect rate, above the acceptable level.
    ltpd: float = Field(allow_inf_nan=False, description="lot tolerance percent defective (fraction), above the AQL")
    # The risk of rejecting a good lot, 0.05 by default.
    alpha: float = Field(default=0.05, allow_inf_nan=False)
    # The risk of accepting a bad lot, 0.10 by default.
    beta: float = Field(default=0.10, allow_inf_nan=False)
    # The optional lot size.
    lot_size: int | None = Field(default=None, ge=2)
    # The largest sample size to try.
    max_n: int = Field(default=2000, ge=2, le=100000)


# Define the output of the sampling plan design.
class PlanOut(BaseModel):
    # The sample size.
    n: int
    # The number of defects allowed.
    c: int
    # The chance of acceptance at the acceptable quality level.
    pa_at_aql: float
    # The chance of acceptance at the lot tolerance level.
    pa_at_ltpd: float
    # The risk to the producer.
    producer_risk: float
    # The risk to the consumer.
    consumer_risk: float
    # The model used.
    model: Literal["binomial", "hypergeometric"]
    # Whether the plan meets the conditions asked for.
    meets_conditions: bool
    # The largest sample size that was tried.
    max_n: int


# Define the input for building an experiment design.
class DesignIn(BaseModel):
    # The names of the factors, between 2 and 20.
    factor_names: list[str] = Field(min_length=2, max_length=20)
    # The number of times each run is repeated.
    replicates: int = Field(default=1, ge=1, le=20)
    # The number of centre points to add.
    centre_points: int = Field(default=0, ge=0, le=20)
    # The random seed so the same design can be rebuilt.
    seed: int = Field(default=12345, ge=0, lt=2 ** 32)
    # Whether to put the runs in random order.
    randomise: bool = True
    # The fraction for fractional designs, which is refused for now.
    fraction: int | None = Field(default=None, description="fractional designs wait for their generators: any value is refused")
    # The parameter whose gauge status must be acceptable first.
    param_id: int | None = Field(default=None, description="when given, the gauge status of the parameter is a precondition (409 when unacceptable)")


# Define one run in the design output.
class DesignRunOut(BaseModel):
    # The run number.
    run_no: int
    # The standard order number.
    standard_order: int | None
    # The replicate number.
    replicate: int | None
    # Whether it is a centre point.
    is_centre: bool
    # The level of each factor.
    levels: dict[str, int]


# Define the output of the experiment design.
class DesignOut(BaseModel):
    # The factor names.
    factors: list[str]
    # The number of runs.
    n_runs: int
    # The number of replicates.
    replicates: int
    # The number of centre points.
    centre_points: int
    # Whether the runs are in random order.
    randomised: bool
    # The seed used.
    seed: int
    # The type of design.
    design: str
    # The runs.
    runs: list[DesignRunOut]
    # Notes for the reader.
    notes: list[str]
    # Warnings, empty by default.
    warnings: list[str] = []
