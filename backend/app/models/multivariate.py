# Import Literal, which limits a setting to a short list of allowed words.
from typing import Literal

# Import the base model class, the config helper, the Field helper and the validator helper.
from pydantic import BaseModel, ConfigDict, Field, model_validator

# Import the UTC datetime type used for times.
from app.models.schemas import UtcDatetime


# Define a time window in a request.
class WindowIn(BaseModel):
    # Allow the model to be filled by field name as well as by its alias.
    model_config = ConfigDict(populate_by_name=True)
    # The start of the window; it is sent as "from" because from is a Python word.
    from_: UtcDatetime = Field(alias="from")
    # The end of the window.
    to: UtcDatetime

    # Mark the next method as a check that runs after the model is filled.
    @model_validator(mode="after")
    # Define the check on the order of the two times.
    def _order(self):
        # If the start is not before the end, do the next line.
        if not self.from_ < self.to:
            # Refuse with a clear message.
            raise ValueError("'from' must be before 'to'")
        # Return the model.
        return self


# Define the base request of the multivariate charts.
class MvIn(BaseModel):
    # The parameter ids; at least two are needed.
    param_ids: list[int] = Field(min_length=2)
    # The baseline window.
    baseline: WindowIn
    # The scoring window, empty unless given.
    score: WindowIn | None = None
    # The false alarm level; 0.0027 unless given.
    alpha: float = Field(default=0.0027, gt=0, lt=1)


# Define the request of the T-squared chart for single readings.
class T2In(MvIn):
    # How the covariance is estimated: the sample or the successive differences.
    cov_method: Literal["sample", "successive_differences"] = "sample"


# Define the request of the T-squared chart for subgroups.
class T2SubgroupsIn(MvIn):
    # The subgroup size; at least 2.
    subgroup_size: int = Field(ge=2)
    # The target values, empty unless given.
    target: list[float] | None = None


# Define the request of the MEWMA chart.
class MewmaIn(MvIn):
    # The smoothing weight; it is sent as "lambda" because lambda is a Python word.
    lambda_: float = Field(default=0.2, alias="lambda")
    # The in-control average run length wanted.
    arl0: int = 200
    # The event types that restart the chart, empty unless given.
    restart_event_types: list[str] | None = None
    # Allow the model to be filled by field name as well as by its alias.
    model_config = ConfigDict(populate_by_name=True)


# Define the request of the multivariate CUSUM chart.
class McusumIn(MvIn):
    # The reference value.
    k: float = 0.5
    # The in-control average run length wanted.
    arl0: int = 200


# Define the request of the principal component charts.
class PcaIn(MvIn):
    # The scaling used: correlation or covariance.
    scaling: Literal["correlation", "covariance"] = "correlation"
    # The number of components, empty to choose it automatically.
    a: int | None = Field(default=None, ge=1)
    # The share of variance the components must explain.
    var_target: float = Field(default=0.9, gt=0, le=1)


# Define the request of the generalized variance chart.
class GvIn(BaseModel):
    # The parameter ids; at least two are needed.
    param_ids: list[int] = Field(min_length=2)
    # The baseline window.
    baseline: WindowIn
    # The subgroup size; at least 2.
    subgroup_size: int = Field(ge=2)
    # The false alarm level.
    alpha: float = Field(default=0.0027, gt=0, lt=1)
    # The form of the limits: three sigma or probability.
    limit_form: Literal["three_sigma", "probability"] = "three_sigma"


# Define the contribution of one parameter to a T-squared value.
class ContributionOut(BaseModel):
    # The parameter id.
    param_id: int
    # The contribution; it can be empty.
    d: float | None
    # The share of the total T-squared value.
    share: float | None          # d / T2


# Define the baseline summary of a multivariate chart.
class MvBaselineOut(BaseModel):
    # The number of baseline units.
    m: int
    # The number of parameters.
    p: int
    # The mean of each parameter.
    mean: list[float]
    # The covariance table.
    cov: list[list[float]]
    # The condition number of the covariance.
    cond_number: float
    # The phase I upper limit.
    ucl_phase1: float
    # The phase II upper limit.
    ucl_phase2: float
    # How many units were dropped because a parameter was missing.
    dropped_units: int           # units missing a parameter (not aligned in time)
    # The covariance method used.
    cov_method: str


# Define one point of the T-squared chart.
class MvPointOut(BaseModel):
    # The unit id.
    unit_id: int
    # The time of the point.
    t: UtcDatetime
    # The values of the parameters.
    values: list[float]
    # The T-squared value.
    t2: float
    # The phase: I or II.
    phase: Literal["I", "II"]
    # The upper limit.
    ucl: float
    # Whether the point is a signal.
    signal: bool
    # The contribution of each parameter.
    contributions: list[ContributionOut]


# Define the answer of the T-squared chart.
class T2Out(BaseModel):
    # The baseline summary.
    baseline: MvBaselineOut
    # The list of points.
    points: list[MvPointOut]


# Define the baseline summary of the subgroup chart.
class SubBaselineOut(BaseModel):
    # The number of baseline subgroups.
    m: int
    # The subgroup size.
    n: float
    # The number of parameters.
    p: int
    # The second degrees of freedom.
    df2: int
    # The phase I upper limit.
    ucl_phase1: float
    # The phase II upper limit.
    ucl_phase2: float
    # The condition number.
    cond_number: float
    # Whether the limit is approximate.
    approximate: bool
    # How many units were dropped.
    dropped_units: int


# Define one point of the subgroup chart.
class SubPointOut(BaseModel):
    # The subgroup id.
    subgroup_id: int
    # The time of the point.
    t: UtcDatetime
    # The subgroup size.
    n: int
    # The mean of each parameter.
    mean_vec: list[float]
    # The T-squared value.
    t2: float
    # The phase: I or II.
    phase: Literal["I", "II"]
    # The upper limit.
    ucl: float
    # Whether the point is a signal.
    signal: bool
    # The contribution of each parameter.
    contributions: list[ContributionOut]


# Define the answer of the subgroup chart.
class T2SubgroupsOut(BaseModel):
    # The baseline summary.
    baseline: SubBaselineOut
    # The list of points.
    points: list[SubPointOut]


# Define the design of the MEWMA chart.
class MewmaDesignOut(BaseModel):
    # The number of parameters.
    p: int
    # The smoothing weight; it is sent as "lambda".
    lambda_: float = Field(alias="lambda")
    # The limit H.
    H: float
    # The in-control average run length.
    arl0: int
    # Where the limit came from: table, given or simulation.
    h_source: Literal["table", "given", "simulation"]
    # Allow the model to be filled by field name as well as by its alias.
    model_config = ConfigDict(populate_by_name=True)


# Define one point of the MEWMA chart.
class MewmaPointOut(BaseModel):
    # The unit id.
    unit_id: int
    # The time of the point.
    t: UtcDatetime
    # The values of the parameters.
    values: list[float]
    # The smoothed values.
    z: list[float]
    # The T-squared value.
    t2: float
    # Whether the point is a signal.
    signal: bool


# Define the answer of the MEWMA chart.
class MewmaOut(BaseModel):
    # The design.
    design: MewmaDesignOut
    # The list of points.
    points: list[MewmaPointOut]
    # How many units were dropped.
    dropped_units: int


# Define the design of the multivariate CUSUM chart.
class McusumDesignOut(BaseModel):
    # The number of parameters.
    p: int
    # The reference value.
    k: float
    # The decision limit.
    h: float
    # The in-control average run length.
    arl0: int


# Define one point of the multivariate CUSUM chart.
class McusumPointOut(BaseModel):
    # The unit id.
    unit_id: int
    # The time of the point.
    t: UtcDatetime
    # The values of the parameters.
    values: list[float]
    # The distance value.
    c: float
    # The cumulative sums.
    s: list[float]
    # The CUSUM statistic.
    y: float
    # Whether the point is a signal.
    signal: bool


# Define the answer of the multivariate CUSUM chart.
class McusumOut(BaseModel):
    # The design.
    design: McusumDesignOut
    # The list of points.
    points: list[McusumPointOut]
    # The estimated direction of the shift.
    direction_estimate: list[float] | None
    # How many units were dropped.
    dropped_units: int


# Define the contribution of one parameter to the squared prediction error.
class SpeContribOut(BaseModel):
    # The parameter id.
    param_id: int
    # The contribution value.
    value: float


# Define one point of the principal component charts.
class PcaPointOut(BaseModel):
    # The unit id.
    unit_id: int
    # The time of the point.
    t: UtcDatetime
    # The T-squared value.
    t2: float
    # The squared prediction error; it can be empty.
    spe: float | None
    # Whether the T-squared chart signals.
    t2_signal: bool
    # Whether the error chart signals.
    spe_signal: bool
    # The component scores.
    scores: list[float]
    # The contribution of each parameter to the error.
    spe_contrib: list[SpeContribOut]


# Define the answer of the principal component charts.
class PcaOut(BaseModel):
    # The number of components kept.
    a: int
    # The variance explained by each component.
    explained_variance: list[float]
    # The T-squared upper limit.
    t2_ucl: float
    # The error upper limit; empty when all components are kept.
    spe_ucl: float | None        # null when A = p: the SPE panel is hidden
    # The number of baseline units.
    m: int
    # The number of parameters.
    p: int
    # The scaling used.
    scaling: str
    # The parameters that were left out.
    excluded_param_ids: list[int]
    # A list of warnings.
    warnings: list[str]
    # The list of points.
    points: list[PcaPointOut]
    # How many units were dropped.
    dropped_units: int


# Define one point of the generalized variance chart.
class GvPointOut(BaseModel):
    # The subgroup id.
    subgroup_id: int
    # The time of the point.
    t: UtcDatetime
    # The subgroup size.
    n: int
    # The determinant of the covariance.
    det_s: float
    # The signals found at this point.
    signals: list[str]


# Define the limits of the generalized variance chart.
class GvLimitsOut(BaseModel):
    # The centre line.
    cl: float
    # The upper limit.
    ucl: float
    # The lower limit.
    lcl: float
    # Whether the lower limit was clamped to zero.
    lcl_is_clamped: bool
    # The sigma of the determinant.
    det_sigma: float
    # The first coefficient.
    b1: float
    # The second coefficient.
    b2: float
    # The subgroup size.
    n: int
    # The number of parameters.
    p: int
    # The form of the limits.
    limit_form: str


# Define the answer of the generalized variance chart.
class GvOut(BaseModel):
    # The list of points.
    points: list[GvPointOut]
    # The limits.
    limits: GvLimitsOut
    # Whether the process is in control; it gates the paired T-squared chart.
    in_control: bool             # gates the paired T2 chart
    # How many units were dropped.
    dropped_units: int


# Define the request of a Mahalanobis distance calculation.
class MahalanobisIn(BaseModel):
    # The parameter ids; at least two are needed.
    param_ids: list[int] = Field(min_length=2)
    # The reference window.
    reference: WindowIn
    # The scoring window or a list of values, empty unless given.
    score: WindowIn | list[list[float]] | None = None
    # The false alarm level.
    alpha: float = Field(default=0.0027, gt=0, lt=1)
    # Whether the robust method is wanted; it is not available yet.
    robust: bool = False
    # The cutoff to use: auto or chi-square.
    cutoff: Literal["auto", "chi2"] = "auto"


# Define one point of the Mahalanobis answer.
class MahalanobisPointOut(BaseModel):
    # The unit id; empty for values sent in the request.
    unit_id: int | None
    # The squared distance.
    d2: float
    # Whether the point is part of the reference data.
    in_reference: bool
    # The cutoff.
    cutoff: float
    # The type of cutoff used.
    cutoff_type: Literal["beta", "f", "chi2"]
    # Whether the point is an outlier.
    is_outlier: bool


# Define the answer of the Mahalanobis calculation.
class MahalanobisOut(BaseModel):
    # The number of reference units.
    m: int
    # The number of parameters.
    p: int
    # The mean of each parameter.
    mean: list[float]
    # The covariance table.
    cov: list[list[float]]
    # The condition number.
    cond_number: float
    # How many units were dropped.
    dropped_units: int
    # The list of points.
    points: list[MahalanobisPointOut]


# Define a specification limit typed for one parameter.
class McpLimitIn(BaseModel):
    # The parameter id.
    param_id: int
    # The lower limit, empty unless given.
    lsl: float | None = Field(default=None, allow_inf_nan=False)
    # The upper limit, empty unless given.
    usl: float | None = Field(default=None, allow_inf_nan=False)


# Define the request of the multivariate capability.
class McpIn(BaseModel):
    # The limits typed for this request only; they are not saved.
    limits: list[McpLimitIn] | None = Field(default=None, description="specification limits typed for this request only; they are not saved")
    # The parameter ids; at least two are needed.
    param_ids: list[int] = Field(min_length=2)
    # The window.
    window: WindowIn
    # The kind of sigma used; only overall is allowed.
    sigma_kind: Literal["overall"] = "overall"


# Define the capability of one parameter in the answer.
class McpParamOut(BaseModel):
    # The parameter id.
    param_id: int
    # The Pp value; it can be empty.
    pp: float | None
    # The Ppk value.
    ppk: float


# Define the answer of the multivariate capability.
class McpOut(BaseModel):
    # The number of units.
    m: int
    # The number of parameters.
    p: int
    # The MCP index; it can be empty.
    mcp: float | None
    # The MCPM index; it can be empty.
    mcpm: float | None
    # The expected joint parts per million outside the limits.
    expected_ppm_joint: float
    # The result of each parameter.
    per_param: list[McpParamOut]
    # The method used.
    method: str
    # Whether the process is stable; it is not assessed here, so it is always empty.
    stability_ok: bool | None    # not assessed here: always null
    # A warning flag about normality.
    normality_warning: bool
    # A list of warnings.
    warnings: list[str]
    # How many units were dropped.
    dropped_units: int
