# Import the UTC datetime type used for times.
from app.models.schemas import UtcDatetime
# Import the date type.
from datetime import date
# Import types used to describe the allowed values.
from typing import Any, Literal

# Import the base model class, the config helper, the Field helper and the function that builds models on the fly.
from pydantic import BaseModel, ConfigDict, Field, create_model

# Start a long text that lists the names of the gauge R&R numbers.
_GRR_F = ("ev av interaction grr pv tv pct_grr_tv pct_grr_tol pct_contribution spread_multiplier tolerance interaction_p reproducibility_operator "
          # Finish the list and split it into separate names.
          "r_bar xbar_diff r_p k1 k2 k3 pct_ev pct_av pct_pv").split()


# Define one row of the ANOVA table.
class AnovaRowOut(BaseModel):
    # The source of variation.
    source: str
    # The degrees of freedom.
    df: int
    # The sum of squares.
    ss: float
    # The mean square.
    ms: float
    # The F value; it can be empty.
    f: float | None
    # The p value; it can be empty.
    p_value: float | None


# Define one cell of the range table.
class RangeCellOut(BaseModel):
    # The part number.
    part_no: int
    # The operator index.
    operator_index: int
    # The range.
    range: float


# Build the gauge R&R answer model on the fly.
GrrOut = create_model(
    # Add the method, the numbers of parts, operators, trials and so on.
    "GrrOut", method=(Literal["anova", "xbar_r"], ...), p=(int | None, None), o=(int | None, None), r=(int, ...), n=(int | None, None), k=(int | None, None),
    # Add the pooled flag, the number of distinct categories and the verdict.
    pooled=(bool | None, None), ndc=(int | None, None), verdict=(Literal["acceptable", "conditional", "unacceptable"] | None, None),
    # Add the verdict basis, the tolerance notes and the constants version.
    verdict_basis=(Literal["tv", "tolerance"], "tv"), tolerance_one_sided=(bool, False), tolerance_reason=(str | None, None), pv_zero=(bool, False), k_constants_version=(str | None, None), process_variation_judgement=(Literal["available", "unable"] | None, None),
    # Add the clamped components, the provisional flag and a note.
    clamped_components=(list[str], []), av_clamped=(bool | None, None), provisional=(bool | None, None), note=(str | None, None),
    # Add the ANOVA table and the cells whose range is out of control.
    anova=(list[AnovaRowOut] | None, None), range_out_of_control=(list[RangeCellOut] | None, None),
    # Add one optional number for each name in the list above, and a description.
    **{f: (float | None, None) for f in _GRR_F}, __doc__="Gauge R&R result (ANOVA or average-and-range).")


# Define the answer of a bias study.
class BiasOut(BaseModel):
    # The number of readings.
    n: int
    # The reference value.
    reference: float
    # The mean of the readings.
    mean: float
    # The bias, the mean minus the reference.
    bias: float
    # The standard deviation.
    s: float
    # The degrees of freedom.
    df: int
    # The t value; it can be empty.
    t: float | None
    # The p value; it can be empty.
    p_value: float | None
    # The lower end of the confidence interval.
    ci_lower: float
    # The upper end of the confidence interval.
    ci_upper: float
    # The bias as a percent of the tolerance; it can be empty.
    pct_bias_tolerance: float | None
    # Whether the bias is significant.
    significant: bool
    # Whether there are too few readings.
    low_n: bool
    # A note, or empty.
    note: str | None
    # The uncertainty of the reference value, empty unless given.
    reference_uncertainty: float | None = None
    # Whether the conclusion is limited by that uncertainty.
    conclusion_limited: bool = False


# Define one bias result for one reference value.
class ByRefOut(BaseModel):
    # The reference value.
    reference: float
    # The number of readings.
    n: int
    # The mean bias.
    mean_bias: float
    # The bias as a percent.
    pct_bias: float


# Define one point of the confidence band.
class BandOut(BaseModel):
    # The x position.
    x: float
    # The lower edge.
    lo: float
    # The upper edge.
    hi: float


# Define the answer of a linearity study.
class LinearityOut(BaseModel):
    # The number of reference values.
    g: int
    # The total number of readings.
    n_total: int
    # The slope of the fitted line.
    slope: float
    # The intercept of the fitted line.
    intercept: float
    # The R squared value; it can be empty.
    r_squared: float | None
    # The p value of the slope; it can be empty.
    slope_p: float | None
    # The p value of the intercept; it can be empty.
    intercept_p: float | None
    # The linearity number.
    linearity: float
    # The linearity as a percent.
    pct_linearity: float
    # What the percent is compared with: process variation or tolerance.
    basis: Literal["process_variation", "tolerance"]
    # The bias for each reference value.
    by_reference: list[ByRefOut]
    # The confidence band.
    band: list[BandOut]
    # Whether the result is acceptable.
    acceptable: bool
    # Whether only averages were used.
    averages_only: bool
    # A note, or empty.
    note: str | None
    # Whether there are too few references.
    few_references: bool = False
    # Whether there are too few readings.
    low_n: bool = False


# Define the answer of a Type 1 gauge study.
class Type1Out(BaseModel):
    # Allow the model to be filled by field name as well as by its alias.
    model_config = ConfigDict(populate_by_name=True)
    # The number of readings.
    n: int
    # The reference value.
    reference: float
    # The tolerance.
    tolerance: float
    # The mean.
    mean: float
    # The standard deviation.
    s: float
    # The bias.
    bias: float
    # The Cg value; it can be empty.
    cg: float | None
    # The Cgk value; it can be empty.
    cgk: float | None
    # The percent of the tolerance used.
    k_pct: float
    # The number of sigmas used.
    l_sigma: float
    # The t value of the bias; it can be empty.
    bias_t: float | None
    # The p value of the bias; it can be empty.
    bias_p: float | None
    # The resolution as a percent of the tolerance; it can be empty.
    resolution_pct_tol: float | None
    # Whether the study passed; it is sent as "pass" because pass is a Python word.
    pass_: bool = Field(alias="pass")
    # Whether there are too few readings.
    low_n: bool
    # A note, or empty.
    note: str | None


# Define the result of an appraiser compared with the standard.
class VsStdOut(BaseModel):
    # The kappa value; it can be empty.
    kappa: float | None
    # The confidence interval; it can be empty.
    ci: list[float] | None
    # The share of correct answers.
    effectiveness: float
    # The miss rate; it can be empty.
    miss_rate: float | None
    # The false alarm rate; it can be empty.
    false_alarm_rate: float | None
    # A note, or empty.
    note: str | None


# Define the agreement of an appraiser with themselves.
class WithinOut(BaseModel):
    # The kappa value; it can be empty.
    kappa: float | None
    # The percent of agreement.
    pct_agreement: float


# Define the result of one appraiser.
class AppraiserOut(BaseModel):
    # The appraiser's name.
    id: str
    # The result compared with the standard; it can be empty.
    vs_standard: VsStdOut | None
    # The result within the appraiser; it can be empty.
    within: WithinOut | None


# Define the agreement between appraisers.
class BetweenOut(BaseModel):
    # The Fleiss kappa; it can be empty.
    fleiss_kappa: float | None
    # The confidence interval; it can be empty.
    ci: list[float] | None
    # A note, empty unless given.
    note: str | None = None


# Define the answer of an agreement study.
class AgreementOut(BaseModel):
    # The number of parts.
    n_parts: int
    # The result of each appraiser.
    appraisers: list[AppraiserOut]
    # The agreement between appraisers; it can be empty.
    between: BetweenOut | None
    # The verdict: good, marginal or poor.
    verdict: Literal["good", "marginal", "poor"] | None
    # Whether there are too few parts.
    few_parts: bool
    # The kind of weights used, empty unless given.
    weights: str | None = None


# Define one source of uncertainty in a request.
class UncSourceIn(BaseModel):
    # The name of the source.
    source: str
    # The type: A (measured) or B (estimated).
    type: Literal["A", "B"]
    # The value.
    value: float
    # The distribution of the value, empty unless given.
    distribution: Literal["standard", "rectangular", "triangular", "normal"] | None = None
    # The sensitivity; 1 unless given, and it must be a finite number.
    sensitivity: float = Field(default=1.0, allow_inf_nan=False)
    # The number of readings, empty unless given.
    n: int | None = None
    # The coverage factor of this source, empty unless given.
    k: float | None = Field(default=None, allow_inf_nan=False)
    # The degrees of freedom, empty unless given.
    df: float | None = Field(default=None, allow_inf_nan=False)
    # Whether this source is correlated with others.
    correlated: bool = False
    # Whether this source already includes repeatability.
    includes_repeatability: bool = False


# Define the request of an uncertainty calculation.
class UncertaintyIn(BaseModel):
    # The list of sources; at least one is needed.
    sources: list[UncSourceIn] = Field(min_length=1)
    # The tolerance, which must be above zero if given.
    tolerance: float | None = Field(default=None, gt=0, allow_inf_nan=False)
    # The coverage factor k, which must be at least 1 if given.
    coverage_factor: float | None = Field(default=None, allow_inf_nan=False, description="k; at least 1 (default 2, or t for few degrees of freedom)")


# Define one source in the uncertainty answer.
class UncSourceOut(BaseModel):
    # The name of the source.
    source: str
    # The type of the source.
    type: str
    # The value.
    value: float
    # The distribution used.
    distribution: str
    # The divisor used to get a standard uncertainty.
    divisor: float
    # The sensitivity.
    sensitivity: float
    # The standard uncertainty.
    standard_uncertainty: float
    # The share of the total, as a percent.
    contribution_pct: float


# Define the uncertainty answer.
class UncertaintyOut(BaseModel):
    # The list of sources.
    sources: list[UncSourceOut]
    # The combined uncertainty.
    u_combined: float
    # The effective degrees of freedom; it can be empty.
    nu_eff: float | None
    # The coverage factor.
    k: float
    # The expanded uncertainty.
    u_expanded: float
    # The percent of the tolerance; it can be empty.
    pct_of_tolerance: float | None
    # A list of warnings.
    warnings: list[str] = []
    # The names of the correlated sources.
    correlated_sources: list[str] = []


# Define one point of the stability chart.
class StabPointOut(BaseModel):
    # The position of the reading.
    index: int
    # The value.
    value: float
    # The moving range; it can be empty.
    mr: float | None
    # The signals found at this point.
    signals: list[str]


# Define the limits of the stability chart.
class StabLimitsOut(BaseModel):
    # The centre line.
    cl: float
    # The upper limit.
    ucl: float
    # The lower limit.
    lcl: float
    # The sigma.
    sigma: float
    # The average moving range.
    mr_bar: float
    # The upper limit of the moving range.
    mr_ucl: float
    # Whether the limits are only trial limits.
    is_trial: bool


# Define the drift information of the stability chart.
class DriftOut(BaseModel):
    # The p value of the Mann-Kendall trend test; it can be empty.
    mann_kendall_p: float | None
    # The Sen slope per day; it can be empty.
    sen_slope_per_day: float | None
    # The Sen slope per reading; it can be empty.
    sen_slope_per_reading: float | None
    # The S statistic; it can be empty.
    s: int | None


# Define the stability answer.
class StabilityOut(BaseModel):
    # The points of the chart.
    points: list[StabPointOut]
    # The limits of the chart.
    limits: StabLimitsOut
    # The reference value; it can be empty.
    reference: float | None
    # The estimated bias; it can be empty.
    bias_estimate: float | None
    # The drift information.
    drift: DriftOut
    # The status: stable, drifting or signal.
    status: Literal["stable", "drifting", "signal"]
    # Whether the limits can be frozen.
    can_freeze: bool


# Define the stability answer for the readings of a parameter.
class ReadingsStabilityOut(StabilityOut):
    # Description text: it is the stability answer plus the time of each reading.
    """The stability of the readings of a parameter, treated as repeated readings of one master: the stability answer plus the time of each reading."""
    # The time of each reading.
    times: list[UtcDatetime]
    # Whether wide limits were used for drifting readings; it is not a gauge check.
    wide: bool = False      # widen_drift was applied: wide lines for drifting readings, not a gauge check


# Define one reading in a study request.
class MsaReadingIn(BaseModel):
    # The part number, from 1 to 100000.
    part_no: int = Field(ge=1, le=100000)
    # The operator name, 1 to 50 characters.
    operator_id: str = Field(min_length=1, max_length=50)
    # The trial number, from 1 to 1000.
    trial_no: int = Field(ge=1, le=1000)
    # The measured value, empty unless given, and it must be a finite number.
    value: float | None = Field(default=None, allow_inf_nan=False)
    # The rating, empty unless given, and it must be a finite number.
    rating: float | None = Field(default=None, allow_inf_nan=False)
    # The reference value, empty unless given, and it must be a finite number.
    reference_value: float | None = Field(default=None, allow_inf_nan=False)


# Define the request that saves a study.
class StudyIn(BaseModel):
    # The parameter the study belongs to.
    param_id: int
    # The type of the study, 1 to 20 characters.
    study_type: str = Field(min_length=1, max_length=20)
    # The date of the study, empty unless given.
    study_date: date | None = None
    # The readings of the study; between 1 and 5000.
    readings: list[MsaReadingIn] = Field(min_length=1, max_length=5000)


# Define the answer after a study was saved.
class StudyOut(BaseModel):
    # The new study id.
    study_id: int
    # The parameter id.
    param_id: int
    # The type of the study.
    study_type: str
    # The number of parts.
    n_parts: int
    # The number of operators.
    n_operators: int
    # The number of trials.
    n_trials: int
    # The number of readings.
    n_readings: int
    # Who created the study.
    created_by: str
