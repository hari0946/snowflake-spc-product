# Import Annotated, Any and Literal to describe values with extra rules, any type, and fixed choices.
from typing import Annotated, Any, Literal

# Import the pydantic tools that define and check the shape of API data.
from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, model_validator

# Import the UTC date and time type.
from app.models.schemas import UtcDatetime

# Define a helper that turns an ID into text.
def _id_str(v):
    # Explain in a note that IDs are very large numbers, so they are always sent as text to keep JavaScript from rounding them.
    """Ids of readings, points and inspections are 64-bit hashes that exceed JavaScript's safe integer range: they are always sent as strings."""
    # Return the value unchanged when it is empty or already text, otherwise turn it into a whole number and then text.
    return v if v is None or isinstance(v, str) else str(int(v))


# Define IdStr, a text type that converts numbers to text before checking.
IdStr = Annotated[str, BeforeValidator(_id_str)]

# Define the allowed names of rule sets.
RuleSetName = Literal["WE", "NELSON", "AIAG", "WESTGARD", "CUSTOM"]
# Define the allowed ways to build subgroups.
SubgroupMode = Literal["column", "size", "time"]


# Define ParameterOut, a set of named values built on BaseModel.
class ParameterOut(BaseModel):
    # Store the param id as a whole number.
    param_id: int
    # Store the machine id as text, may be empty.
    machine_id: str | None
    # Store the tag as text, may be empty.
    tag: str | None
    # Store the uom as text, may be empty.
    uom: str | None
    # Store the lsl as a number, may be empty.
    lsl: float | None
    # Store the usl as a number, may be empty.
    usl: float | None
    # Store the target as a number, may be empty.
    target: float | None
    # Store the resolution as a number, may be empty.
    resolution: float | None
    # Store the is one sided as a true or false value, may be empty.
    is_one_sided: bool | None
    # Store the is control material as a true or false value, may be empty, with a default.
    is_control_material: bool | None = None
    # Store the expected drift as a true or false value, may be empty, with a default.
    expected_drift: bool | None = None
    # Store the is customer critical as a true or false value, may be empty, with a default.
    is_customer_critical: bool | None = None


# Define ProductReadingsOut, a set of named values built on BaseModel.
class ProductReadingsOut(BaseModel):
    # Store the product id as text, may be empty (null: readings without a product (the statistics routes cannot select them)).
    product_id: str | None          # null: readings without a product (the statistics routes cannot select them)
    # Store the first at as a date and time in UTC.
    first_at: UtcDatetime
    # Store the last at as a date and time in UTC.
    last_at: UtcDatetime
    # Store the n readings as a whole number.
    n_readings: int


# Define ParameterListItemOut, a set of named values built on BaseModel.
class ParameterListItemOut(BaseModel):
    # Store the param id as a whole number.
    param_id: int
    # Store the machine id as text, may be empty.
    machine_id: str | None
    # Store the tag as text, may be empty (the readable parameter name).
    tag: str | None                 # the readable parameter name
    # Store the uom as text, may be empty.
    uom: str | None
    # Store the products as a list (empty when the parameter has no readings).
    products: list[ProductReadingsOut]   # empty when the parameter has no readings


# Define ChartListItemOut, a set of named values built on BaseModel.
class ChartListItemOut(BaseModel):
    # Store the chart id as a whole number.
    chart_id: int
    # Store the param id as a whole number.
    param_id: int
    # Store the tag as text, may be empty.
    tag: str | None
    # Store the machine id as text, may be empty.
    machine_id: str | None
    # Store the uom as text, may be empty.
    uom: str | None
    # Store the chart type as text.
    chart_type: str
    # Store the subgroup mode as text, may be empty.
    subgroup_mode: str | None
    # Store the subgroup size as a whole number, may be empty.
    subgroup_size: int | None
    # Store the rule set as text, may be empty.
    rule_set: str | None
    # Store the chart machine id as text, may be empty (the chart's own stream, when it has one).
    chart_machine_id: str | None      # the chart's own stream, when it has one
    # Store the chart product id as text, may be empty.
    chart_product_id: str | None
    # Store the is active as a true or false value, may be empty.
    is_active: bool | None
    # Store the has frozen limits as a true or false value.
    has_frozen_limits: bool
    # Store the source as one of a fixed set of words, may be empty (what the chart is drawn from; null for a chart type the backend does not know).
    source: Literal["measurements", "inspections", "events"] | None   # what the chart is drawn from; null for a chart type the backend does not know
    # Store the first at as a date and time in UTC, may be empty (first / last row of that source; null when it has none).
    first_at: UtcDatetime | None      # first / last row of that source; null when it has none
    # Store the last at as a date and time in UTC, may be empty.
    last_at: UtcDatetime | None
    # Store the n rows as a whole number.
    n_rows: int


# Define PageResultOut, a set of named values built on BaseModel.
class PageResultOut(BaseModel):
    # Store the status as a whole number (the HTTP status the result's own route answered).
    status: int                      # the HTTP status the result's own route answered
    # Store the body as a dictionary (that route's answer: {data, meta} or {code, detail, ...}).
    body: dict[str, Any]             # that route's answer: {data, meta} or {code, detail, ...}


# Define PageStatisticsOut, a set of named values built on BaseModel.
class PageStatisticsOut(BaseModel):
    # Store the group as one of a fixed set of words.
    group: Literal["quick", "slow"]
    # Store the results as a dictionary.
    results: dict[str, PageResultOut]


# Define ChartFields, a set of named values built on BaseModel.
class ChartFields(BaseModel):
    # Allow the model to be filled by field name as well as by alias.
    model_config = ConfigDict(populate_by_name=True)

    # Store the param id as a whole number.
    param_id: int
    # Store the chart type as text, with a default.
    chart_type: str = Field(min_length=1, max_length=64)
    # Store the subgroup mode as a SubgroupMode value.
    subgroup_mode: SubgroupMode
    # Store the subgroup size as a whole number, may be empty, with a default.
    subgroup_size: int | None = Field(default=None, ge=1)
    # Store the subgroup seconds as a whole number, may be empty, with a default.
    subgroup_seconds: int | None = Field(default=None, ge=1)
    # Store the rule set as a RuleSetName value.
    rule_set: RuleSetName
    # Store the baseline from as a date and time in UTC, may be empty, with a default.
    baseline_from: UtcDatetime | None = None
    # Store the baseline to as a date and time in UTC, may be empty, with a default.
    baseline_to: UtcDatetime | None = None
    # Store the lambda as a number, may be empty, with a default.
    lambda_: float | None = Field(default=None, alias="lambda", allow_inf_nan=False)
    # Store the ewma l as a number, may be empty, with a default.
    ewma_l: float | None = Field(default=None, allow_inf_nan=False)
    # Store the cusum k as a number, may be empty, with a default.
    cusum_k: float | None = Field(default=None, allow_inf_nan=False)
    # Store the cusum h as a number, may be empty, with a default.
    cusum_h: float | None = Field(default=None, allow_inf_nan=False)
    # Store the machine id as text, may be empty, with a default.
    machine_id: str | None = Field(default=None, min_length=1, max_length=256, description="the stream the chart is bound to (required when the data hold several machines)")
    # Store the product id as text, may be empty, with a default.
    product_id: str | None = Field(default=None, min_length=1, max_length=256)


# Define ChartCreateIn, a set of named values built on ChartFields.
class ChartCreateIn(ChartFields):
    # Run the next check after all fields are filled in.
    @model_validator(mode="after")
    # Define the check that the fields fit together.
    def _consistent(self):
        # Check whether size mode was chosen without a subgroup size.
        if self.subgroup_mode == "size" and self.subgroup_size is None:
            # If so, raise an error asking for the size.
            raise ValueError("subgroup_size is required when subgroup_mode is 'size'")
        # Check whether time mode was chosen without a number of seconds.
        if self.subgroup_mode == "time" and self.subgroup_seconds is None:
            # If so, raise an error asking for the seconds.
            raise ValueError("subgroup_seconds is required when subgroup_mode is 'time'")
        # Check whether only one of the two baseline dates was given.
        if (self.baseline_from is None) != (self.baseline_to is None):
            # If so, raise an error asking for both or neither.
            raise ValueError("give both baseline_from and baseline_to, or neither")
        # Check whether the baseline start is not before the baseline end.
        if self.baseline_from is not None and not self.baseline_from < self.baseline_to:
            # If so, raise an error saying the start must be before the end.
            raise ValueError("baseline_from must be before baseline_to")
        # Return the checked object.
        return self


# Define ChartOut, a set of named values built on ChartFields.
class ChartOut(ChartFields):
    # Store the chart id as a whole number.
    chart_id: int
    # Store the warnings as a list, with a default (NATURAL_SUBGROUPS_AVAILABLE: n = 1 chosen although the data carry SUBGROUP_ID groups of n >= 2).
    warnings: list[str] = []        # NATURAL_SUBGROUPS_AVAILABLE: n = 1 chosen although the data carry SUBGROUP_ID groups of n >= 2


# Define FreezeIn, a set of named values built on BaseModel.
class FreezeIn(BaseModel):
    # Store the locked by as text, with a default.
    locked_by: str = Field(min_length=1, max_length=256)


# Define LimitOut, a set of named values built on BaseModel.
class LimitOut(BaseModel):
    # Store the limit id as a whole number.
    limit_id: int
    # Store the chart id as a whole number.
    chart_id: int
    # Store the cl as a number, may be empty.
    cl: float | None
    # Store the ucl as a number, may be empty.
    ucl: float | None
    # Store the lcl as a number, may be empty.
    lcl: float | None
    # Store the sigma as a number, may be empty.
    sigma: float | None
    # Store the sigma method as text, may be empty.
    sigma_method: str | None
    # Store the n points as a whole number, may be empty.
    n_points: int | None
    # Store the limit source as text, may be empty.
    limit_source: str | None
    # Store the valid from as a date and time in UTC, may be empty.
    valid_from: UtcDatetime | None
    # Store the valid to as a date and time in UTC, may be empty.
    valid_to: UtcDatetime | None
    # Store the locked by as text, may be empty.
    locked_by: str | None
    # Store the locked at as a date and time in UTC, may be empty.
    locked_at: UtcDatetime | None
    # Store the constants version as text, may be empty.
    constants_version: str | None
    # Store the source query id as text, may be empty.
    source_query_id: str | None
    # Store the baseline from as a date and time in UTC, may be empty, with a default (the window the limits were computed from).
    baseline_from: UtcDatetime | None = None   # the window the limits were computed from
    # Store the baseline to as a date and time in UTC, may be empty, with a default.
    baseline_to: UtcDatetime | None = None


# Define SignalOut, a set of named values built on BaseModel.
class SignalOut(BaseModel):
    # Store the rule code as text.
    rule_code: str
    # Store the decision as one of a fixed set of words, may be empty, with a default (Levey-Jennings rules only).
    decision: Literal["reject", "warning"] | None = None   # Levey-Jennings rules only
    # Store the side as one of a fixed set of words, may be empty ('high' = above the centre line / UCL side).
    side: Literal["high", "low"] | None   # 'high' = above the centre line / UCL side
    # Store the severity as text.
    severity: str
    # Store the pattern point ids as a list.
    pattern_point_ids: list[IdStr]


# Define PointOut, a set of named values built on BaseModel.
class PointOut(BaseModel):
    # Store the point id as an ID kept as text.
    point_id: IdStr
    # Store the t as a date and time in UTC.
    t: UtcDatetime
    # Store the value as a number.
    value: float
    # Store the z as a number, may be empty.
    z: float | None
    # Store the z reason code as text, may be empty (NO_LIMITS | ZERO_SIGMA | Z_NOT_FINITE when z is null).
    z_reason_code: str | None  # NO_LIMITS | ZERO_SIGMA | Z_NOT_FINITE when z is null
    # Store the signals as a list.
    signals: list[SignalOut]
    # Store the id as an ID kept as text (same value as point_id).
    id: IdStr                  # same value as point_id
    # Store the limit id as a whole number, may be empty (the limit row valid at t; null for trial limits or when none applies).
    limit_id: int | None       # the limit row valid at t; null for trial limits or when none applies
    # Store the cl as a number, may be empty.
    cl: float | None
    # Store the ucl as a number, may be empty.
    ucl: float | None
    # Store the lcl as a number, may be empty.
    lcl: float | None
    # Store the is excluded as a true or false value (in CTRL_EXCLUSION: not evaluated, draw hollow).
    is_excluded: bool          # in CTRL_EXCLUSION: not evaluated, draw hollow
    # Store the subgroup id as a whole number, may be empty (subgroup charts only: 1-based number of the subgroup; point_id is its last reading).
    subgroup_id: int | None    # subgroup charts only: 1-based number of the subgroup; point_id is its last reading
    # Store the n as a whole number, may be empty (subgroup size (n = 1: widest limits, draw hollow)).
    n: int | None              # subgroup size (n = 1: widest limits, draw hollow)
    # Store the xbar as a number, may be empty (subgroup mean (equals value)).
    xbar: float | None         # subgroup mean (equals value)
    # Store the measurement id as an ID kept as text, may be empty, with a default (I_MR only: equals point_id).
    measurement_id: IdStr | None = None   # I_MR only: equals point_id
    # Store the hollow as a true or false value, with a default (subgroup charts: a one-reading subgroup (widest limits) is drawn hollow).
    hollow: bool = False       # subgroup charts: a one-reading subgroup (widest limits) is drawn hollow
    # Store the zone as one of a fixed set of words, may be empty, with a default (zone charts: band of one sigma; on a boundary the outer zone (display only)).
    zone: Literal["C", "B", "A", "OUT"] | None = None   # zone charts: band of one sigma; on a boundary the outer zone (display only)
    # Store the side as one of a fixed set of words, may be empty, with a default (zone charts: which side of the centre line).
    side: Literal["above", "below", "on"] | None = None  # zone charts: which side of the centre line
    # Store the weight as a whole number, may be empty, with a default (ZONE only: weight of the point's zone).
    weight: int | None = None           # ZONE only: weight of the point's zone
    # Store the score as a whole number, may be empty, with a default (ZONE only: cumulative score S_i).
    score: int | None = None            # ZONE only: cumulative score S_i
    # Store the signal as a true or false value, may be empty, with a default (ZONE only: S_i >= threshold).
    signal: bool | None = None          # ZONE only: S_i >= threshold
    # Store the ucl count as a whole number, may be empty, with a default (limit_form=probability: exact UCL as a count (ucl is then in plotted units)).
    ucl_count: int | None = None     # limit_form=probability: exact UCL as a count (ucl is then in plotted units)
    # Store the lcl count as a whole number, may be empty, with a default (exact LCL as a count; null = no lower limit).
    lcl_count: int | None = None     # exact LCL as a count; null = no lower limit
    # Store the demerits total as a number, may be empty, with a default (D_CHART only: D_i = sum_j w_j c_ij (value is D_i / units)).
    demerits_total: float | None = None   # D_CHART only: D_i = sum_j w_j c_ij (value is D_i / units)
    # Store the by class as a dictionary, may be empty, with a default (D_CHART only: defects per class).
    by_class: dict[str, int] | None = None   # D_CHART only: defects per class
    # Store the event id as a whole number, may be empty, with a default (G_CHART only (value is the gap before the event)).
    event_id: int | None = None         # G_CHART only (value is the gap before the event)
    # Store the count as a whole number, may be empty, with a default (Z_P / Z_U only: defectives (P) or defects (U)).
    count: int | None = None            # Z_P / Z_U only: defectives (P) or defects (U)
    # Store the raw value as a number, may be empty, with a default (Z_P / Z_U only: p_i or u_i).
    raw_value: float | None = None      # Z_P / Z_U only: p_i or u_i
    # Store the expected count as a number, may be empty, with a default (Z_P / Z_U only: n_i p_bar or n_i u_bar).
    expected_count: float | None = None # Z_P / Z_U only: n_i p_bar or n_i u_bar
    # Store the caution as a true or false value, may be empty, with a default (Z_P / Z_U only: expected count below 5, no zone rules applied).
    caution: bool | None = None         # Z_P / Z_U only: expected count below 5, no zone rules applied
    # Store the units as a number, may be empty, with a default (U_CHART only: inspection units n_i).
    units: float | None = None          # U_CHART only: inspection units n_i
    # Store the defects as a whole number, may be empty, with a default (U_CHART only: defects c_i (value is u_i = c_i / n_i)).
    defects: int | None = None          # U_CHART only: defects c_i (value is u_i = c_i / n_i)
    # Store the inspection id as an ID kept as text, may be empty, with a default (P_CHART only).
    inspection_id: IdStr | None = None    # P_CHART only
    # Store the defectives as a whole number, may be empty, with a default (P_CHART only (n is the sample size, value the proportion)).
    defectives: int | None = None       # P_CHART only (n is the sample size, value the proportion)
    # Store the forecast as a number, may be empty, with a default (EWMA_PRED only: z_(t-1), the forecast of the reading).
    forecast: float | None = None       # EWMA_PRED only: z_(t-1), the forecast of the reading
    # Store the error as a number, may be empty, with a default (EWMA_PRED only: value - forecast (the plotted statistic)).
    error: float | None = None          # EWMA_PRED only: value - forecast (the plotted statistic)
    # Store the cusum as a number, may be empty, with a default (CUSUM view=vmask only: the raw cumulative sum S_i of the segment).
    cusum: float | None = None          # CUSUM view=vmask only: the raw cumulative sum S_i of the segment
    # Store the c plus as a number, may be empty, with a default (CUSUM only).
    c_plus: float | None = None         # CUSUM only
    # Store the c minus as a number, may be empty, with a default.
    c_minus: float | None = None
    # Store the n plus as a whole number, may be empty, with a default (CUSUM only: consecutive points with C+ > 0).
    n_plus: int | None = None           # CUSUM only: consecutive points with C+ > 0
    # Store the n minus as a whole number, may be empty, with a default.
    n_minus: int | None = None
    # Store the i as a whole number, may be empty, with a default (EWMA only: points since the last restart (1-based)).
    i: int | None = None                # EWMA only: points since the last restart (1-based)
    # Store the run id as a whole number, may be empty, with a default (LEVEY_JENNINGS only: null (no run column in the data)).
    run_id: int | None = None           # LEVEY_JENNINGS only: null (no run column in the data)
    # Store the level as text, may be empty, with a default (LEVEY_JENNINGS only: the control level = the reading's PRODUCT_ID).
    level: str | None = None            # LEVEY_JENNINGS only: the control level = the reading's PRODUCT_ID
    # Store the product id as text, may be empty, with a default (ZMR only).
    product_id: str | None = None       # ZMR only
    # Store the target as a number, may be empty, with a default (ZMR only: T_p of the point's product).
    target: float | None = None         # ZMR only: T_p of the point's product
    # Store the sigma p as a number, may be empty, with a default (ZMR only).
    sigma_p: float | None = None        # ZMR only
    # Store the mr z as a number, may be empty, with a default (ZMR only: |Z - previous evaluated Z|).
    mr_z: float | None = None           # ZMR only: |Z - previous evaluated Z|
    # Store the evaluated as a true or false value, may be empty, with a default (ZMR only: false = shown hollow, not evaluated (no usable baseline, or sigma_p = 0)).
    evaluated: bool | None = None       # ZMR only: false = shown hollow, not evaluated (no usable baseline, or sigma_p = 0)
    # Store the predicted as a number, may be empty, with a default (RESIDUAL_AR1 only: c + phi x_(t-1), null for the first reading).
    predicted: float | None = None      # RESIDUAL_AR1 only: c + phi x_(t-1), null for the first reading
    # Store the t index as a whole number, may be empty, with a default (TREND only: readings since the last tool change (1-based)).
    t_index: int | None = None          # TREND only: readings since the last tool change (1-based)
    # Store the fitted as a number, may be empty, with a default (TREND only: a + b t_index).
    fitted: float | None = None         # TREND only: a + b t_index
    # Store the residual as a number, may be empty, with a default (TREND only: value - fitted).
    residual: float | None = None       # TREND only: value - fitted
    # Store the raw as a number, may be empty, with a default (MAMR only: the reading itself (value is the moving average)).
    raw: float | None = None            # MAMR only: the reading itself (value is the moving average)
    # Store the w eff as a whole number, may be empty, with a default (MAMR only: readings in the average, min(position, w)).
    w_eff: int | None = None            # MAMR only: readings in the average, min(position, w)
    # Store the range out of control as a true or false value, may be empty, with a default (MIDRANGE only: this subgroup's R exceeds the R-chart UCL).
    range_out_of_control: bool | None = None   # MIDRANGE only: this subgroup's R exceeds the R-chart UCL
    # Store the mr as a number, may be empty, with a default (I_MR only: |value - previous plotted value|, null for the first point).
    mr: float | None = None             # I_MR only: |value - previous plotted value|, null for the first point


# Define SeriesLimitOut, a set of named values built on BaseModel.
class SeriesLimitOut(BaseModel):
    # Store the limit id as a whole number, may be empty (null for trial limits).
    limit_id: int | None  # null for trial limits
    # Store the cl as a number, may be empty.
    cl: float | None
    # Store the ucl as a number, may be empty.
    ucl: float | None
    # Store the lcl as a number, may be empty.
    lcl: float | None
    # Store the zones as a dictionary, may be empty, with a default (zone charts: {u1, u2, l1, l2}; l1 / l2 null when the LCL is clamped).
    zones: dict[str, float | None] | None = None    # zone charts: {u1, u2, l1, l2}; l1 / l2 null when the LCL is clamped
    # Store the sigma as a number, may be empty.
    sigma: float | None
    # Store the sigma method as text, may be empty.
    sigma_method: str | None
    # Store the sigma basis as one of a fixed set of words, may be empty, with a default (MIDRANGE only: which sigma the limits use, so the two cannot be mixed).
    sigma_basis: Literal["within", "scatter of midranges"] | None = None   # MIDRANGE only: which sigma the limits use, so the two cannot be mixed
    # Store the is trial as a true or false value.
    is_trial: bool
    # Store the valid from as a date and time in UTC, may be empty.
    valid_from: UtcDatetime | None
    # Store the valid to as a date and time in UTC, may be empty.
    valid_to: UtcDatetime | None
    # Store the span as a whole number, may be empty, with a default (MAMR chart: the moving-average span w).
    span: int | None = None      # MAMR chart: the moving-average span w
    # Store the mu as a number, may be empty, with a default (XBAR_Z only: the baseline weighted grand mean (cl / ucl / lcl are then 0, +3, -3)).
    mu: float | None = None      # XBAR_Z only: the baseline weighted grand mean (cl / ucl / lcl are then 0, +3, -3)
    # Store the sigma within as a number, may be empty, with a default (XBAR_Z only: pooled within sigma).
    sigma_within: float | None = None   # XBAR_Z only: pooled within sigma
    # Store the pbar as a number, may be empty, with a default (P_CHART / NP_CHART only: the centre p-bar).
    pbar: float | None = None    # P_CHART / NP_CHART only: the centre p-bar
    # Store the ubar as a number, may be empty, with a default (U_CHART only: the centre u-bar).
    ubar: float | None = None    # U_CHART only: the centre u-bar
    # Store the median as a number, may be empty, with a default (G_CHART only).
    median: float | None = None  # G_CHART only
    # Store the p hat as a number, may be empty, with a default (G_CHART only: 1 / (g_bar + 1)).
    p_hat: float | None = None   # G_CHART only: 1 / (g_bar + 1)
    # Store the limit form as text, may be empty, with a default (G_CHART only: 'probability' | 'three_sigma').
    limit_form: str | None = None   # G_CHART only: 'probability' | 'three_sigma'
    # Store the cl time as a number, may be empty, with a default (T_CHART only: cl / ucl / lcl are in y = t^(1/3.6); these are y^3.6 (lcl_time 0 when lcl <= 0)).
    cl_time: float | None = None    # T_CHART only: cl / ucl / lcl are in y = t^(1/3.6); these are y^3.6 (lcl_time 0 when lcl <= 0)
    # Store the ucl time as a number, may be empty, with a default.
    ucl_time: float | None = None
    # Store the lcl time as a number, may be empty, with a default.
    lcl_time: float | None = None
    # Store the transform as text, may be empty, with a default (T_CHART only: 't^(1/3.6)').
    transform: str | None = None    # T_CHART only: 't^(1/3.6)'
    # Store the achieved alpha upper as a number, may be empty, with a default (limit_form=probability on P / NP / C / U: P(X > UCL) at the mean sample size).
    achieved_alpha_upper: float | None = None   # limit_form=probability on P / NP / C / U: P(X > UCL) at the mean sample size
    # Store the achieved alpha lower as a number, may be empty, with a default (P(X < LCL); null when there is no lower limit).
    achieved_alpha_lower: float | None = None   # P(X < LCL); null when there is no lower limit
    # Store the three sigma ucl as a number, may be empty, with a default (the 3-sigma UCL for comparison).
    three_sigma_ucl: float | None = None        # the 3-sigma UCL for comparison
    # Store the p0 as a number, may be empty, with a default (CCC_CHART only: in-control defective fraction).
    p0: float | None = None         # CCC_CHART only: in-control defective fraction
    # Store the low signal possible as a true or false value, may be empty, with a default (CCC_CHART only: LCL >= 1).
    low_signal_possible: bool | None = None   # CCC_CHART only: LCL >= 1
    # Store the var sum as a number, may be empty, with a default (D_CHART only: sum_j w_j^2 u_j (sigma_i = sqrt(var_sum / n_i))).
    var_sum: float | None = None    # D_CHART only: sum_j w_j^2 u_j (sigma_i = sqrt(var_sum / n_i))
    # Store the weights as a dictionary, may be empty, with a default (D_CHART only).
    weights: dict[str, float] | None = None   # D_CHART only
    # Store the center as a number, may be empty, with a default (LANEY_P / LANEY_U only: p-bar or u-bar).
    center: float | None = None  # LANEY_P / LANEY_U only: p-bar or u-bar
    # Store the center raw as a number, may be empty, with a default (Z_P / Z_U only: p-bar or u-bar (cl / ucl / lcl are then 0, 3, -3)).
    center_raw: float | None = None   # Z_P / Z_U only: p-bar or u-bar (cl / ucl / lcl are then 0, 3, -3)
    # Store the sigma z as a number, may be empty, with a default (LANEY_P / LANEY_U only: MR-bar(z) / d2(2)).
    sigma_z: float | None = None # LANEY_P / LANEY_U only: MR-bar(z) / d2(2)
    # Store the lcl is clamped as a true or false value, may be empty, with a default (NP_CHART only: the computed LCL was below 0 (no low-side signal)).
    lcl_is_clamped: bool | None = None   # NP_CHART only: the computed LCL was below 0 (no low-side signal)
    # Store the n as a whole number, may be empty, with a default (NP_CHART only: the constant sample size).
    n: int | None = None         # NP_CHART only: the constant sample size
    # Store the alpha as a number, may be empty, with a default (S2 chart: probability-limit alpha (0.0027)).
    alpha: float | None = None   # S2 chart: probability-limit alpha (0.0027)
    # Store the df as a number, may be empty, with a default (S2 chart: degrees of freedom of the limits (n - 1)).
    df: float | None = None      # S2 chart: degrees of freedom of the limits (n - 1)


# Define LimitPeriodOut, a set of named values built on BaseModel.
class LimitPeriodOut(BaseModel):
    # Store the limit id as a whole number.
    limit_id: int
    # Store the valid from as a date and time in UTC, may be empty.
    valid_from: UtcDatetime | None
    # Store the valid to as a date and time in UTC, may be empty.
    valid_to: UtcDatetime | None
    # Store the source as text, may be empty.
    source: str | None


# Define TrendModelOut, a set of named values built on BaseModel.
class TrendModelOut(BaseModel):
    # Store the intercept as a number.
    intercept: float
    # Store the slope as a number.
    slope: float
    # Store the s e as a number.
    s_e: float
    # Store the n as a whole number.
    n: int
    # Store the r squared as a number.
    r_squared: float


# Define ProductOut, a set of named values built on BaseModel.
class ProductOut(BaseModel):
    # Store the product id as text, may be empty.
    product_id: str | None
    # Store the target as a number, may be empty.
    target: float | None
    # Store the sigma as a number, may be empty.
    sigma: float | None
    # Store the n as a whole number.
    n: int
    # Store the sigma source as one of a fixed set of words, may be empty.
    sigma_source: Literal["by_product", "historical"] | None


# Define ZoneConfigOut, a set of named values built on BaseModel.
class ZoneConfigOut(BaseModel):
    # Store the weights as a list ([wC, wB, wA, wOUT]).
    weights: list[int]            # [wC, wB, wA, wOUT]
    # Store the threshold as a whole number.
    threshold: int
    # Store the arl in control as a number (exact in-control ARL for independent standard normal readings (Markov chain)).
    arl_in_control: float         # exact in-control ARL for independent standard normal readings (Markov chain)


# Define EwmaDesignOut, a set of named values built on BaseModel.
class EwmaDesignOut(BaseModel):
    # Allow the model to be filled by field name as well as by alias.
    model_config = ConfigDict(populate_by_name=True)

    # Store the lambda as a number, with a default.
    lambda_: float = Field(alias="lambda")
    # Store the L as a number.
    L: float
    # Store the mu0 as a number.
    mu0: float
    # Store the sigma as a number.
    sigma: float
    # Store the arl0 as a number, may be empty (in-control ARL of the steady-state design for normal data (Brook-Evans Markov chain)).
    arl0: float | None            # in-control ARL of the steady-state design for normal data (Brook-Evans Markov chain)
    # Store the mu0 source as one of a fixed set of words.
    mu0_source: Literal["target", "baseline_mean"]
    # Store the target source as one of a fixed set of words, with a default ('baseline' when TARGET is null and the baseline mean is used).
    target_source: Literal["target", "baseline"] = "target"   # 'baseline' when TARGET is null and the baseline mean is used
    # Store the steady state ucl as a number (mu0 + L sigma sqrt(lambda / (2 - lambda))).
    steady_state_ucl: float       # mu0 + L sigma sqrt(lambda / (2 - lambda))
    # Store the steady state lcl as a number.
    steady_state_lcl: float
    # Store the converged at i as a whole number (from this i the exact limits are within 1 % of the steady-state ones).
    converged_at_i: int           # from this i the exact limits are within 1 % of the steady-state ones
    # Store the limit form as one of a fixed set of words (the form the points' ucl / lcl use).
    limit_form: Literal["exact", "steady_state"]   # the form the points' ucl / lcl use


# Define CusumDesignOut, a set of named values built on BaseModel.
class CusumDesignOut(BaseModel):
    # Store the mu0 as a number.
    mu0: float
    # Store the sigma as a number.
    sigma: float
    # Store the k as a number.
    k: float
    # Store the h as a number.
    h: float
    # Store the K as a number (reference value k sigma).
    K: float                      # reference value k sigma
    # Store the H as a number (decision interval h sigma).
    H: float                      # decision interval h sigma
    # Store the arl0 as a number, may be empty (two-sided in-control ARL (Brook-Evans Markov chain)).
    arl0: float | None            # two-sided in-control ARL (Brook-Evans Markov chain)
    # Store the mu0 source as one of a fixed set of words.
    mu0_source: Literal["target", "baseline_mean"]
    # Store the target source as one of a fixed set of words, with a default ('baseline' when TARGET is null and the baseline mean is used (flagged)).
    target_source: Literal["target", "baseline"] = "target"   # 'baseline' when TARGET is null and the baseline mean is used (flagged)
    # Store the shewhart L as a number, may be empty, with a default (combined Shewhart-CUSUM: the Shewhart multiplier L_s; null = plain CUSUM).
    shewhart_L: float | None = None       # combined Shewhart-CUSUM: the Shewhart multiplier L_s; null = plain CUSUM
    # Store the arl0 combined as a number, may be empty, with a default (in-control ARL of the combined scheme (null when shewhart_L is null)).
    arl0_combined: float | None = None    # in-control ARL of the combined scheme (null when shewhart_L is null)


# Define OpenIntervalOut, a set of named values built on BaseModel.
class OpenIntervalOut(BaseModel):
    # Store the time since last as a number (T_CHART: time (configured unit) from the last event to the end of the window).
    time_since_last: float        # T_CHART: time (configured unit) from the last event to the end of the window
    # Store the above ucl as a true or false value.
    above_ucl: bool


# Define OpenCountOut, a set of named values built on BaseModel.
class OpenCountOut(BaseModel):
    # Store the since last defective as a whole number (CCC_CHART: items inspected since the last defective).
    since_last_defective: int     # CCC_CHART: items inspected since the last defective
    # Store the above ucl as a true or false value.
    above_ucl: bool


# Define OpenGapOut, a set of named values built on BaseModel.
class OpenGapOut(BaseModel):
    # Store the units since last event as a whole number (whole gap units from the last event to the end of the window).
    units_since_last_event: int   # whole gap units from the last event to the end of the window
    # Store the above ucl as a true or false value.
    above_ucl: bool


# Define VMaskOut, a set of named values built on BaseModel.
class VMaskOut(BaseModel):
    # Store the anchor i as a whole number (the latest point's sample number).
    anchor_i: int                 # the latest point's sample number
    # Store the anchor s as a number (its cumulative sum).
    anchor_s: float               # its cumulative sum
    # Store the lead d as a number (vertex distance ahead, d = H / K = h / k samples).
    lead_d: float                 # vertex distance ahead, d = H / K = h / k samples
    # Store the slope K as a number (arm slope per sample, K = k sigma).
    slope_K: float                # arm slope per sample, K = k sigma
    # Store the upper arm as a list ([sample j, S_anchor + H + K (anchor_i - j)] from j = anchor_i back (at most 500 samples)).
    upper_arm: list[tuple[int, float]]   # [sample j, S_anchor + H + K (anchor_i - j)] from j = anchor_i back (at most 500 samples)
    # Store the lower arm as a list ([sample j, S_anchor - H - K (anchor_i - j)]).
    lower_arm: list[tuple[int, float]]   # [sample j, S_anchor - H - K (anchor_i - j)]


# Define ModelFitOut, a set of named values built on BaseModel.
class ModelFitOut(BaseModel):
    # Allow the model to be filled by field name as well as by alias.
    model_config = ConfigDict(populate_by_name=True)

    # Store the lambda as a number, with a default.
    lambda_: float = Field(alias="lambda")
    # Store the sse as a number.
    sse: float
    # Store the sigma e as a number.
    sigma_e: float
    # Store the n as a whole number.
    n: int
    # Store the at bound as a true or false value.
    at_bound: bool
    # Store the bound as one of a fixed set of words, may be empty.
    bound: Literal["lower", "upper"] | None
    # Store the recommendation as one of a fixed set of words, may be empty (at the lower bound: the data are not positively autocorrelated).
    recommendation: Literal["I_MR"] | None     # at the lower bound: the data are not positively autocorrelated
    # Store the warnings as a list, with a default (RANDOM_WALK when lambda sits at the upper end (near 1)).
    warnings: list[str] = []                   # RANDOM_WALK when lambda sits at the upper end (near 1)


# Define MovingClModelOut, a set of named values built on BaseModel.
class MovingClModelOut(BaseModel):
    # Allow the model to be filled by field name as well as by alias.
    model_config = ConfigDict(populate_by_name=True)

    # Store the lambda as a number, with a default.
    lambda_: float = Field(alias="lambda")
    # Store the sigma e as a number.
    sigma_e: float


# Define DispersionOut, a set of named values built on BaseModel.
class DispersionOut(BaseModel):
    # Store the chi2 as a number.
    chi2: float
    # Store the df as a whole number.
    df: int
    # Store the sigma z as a number (sqrt(chi2 / df)).
    sigma_z: float                # sqrt(chi2 / df)
    # Store the chi2 low as a number, may be empty, with a default (LANEY charts: chi-square(0.05; df)).
    chi2_low: float | None = None         # LANEY charts: chi-square(0.05; df)
    # Store the chi2 high as a number, may be empty, with a default (LANEY charts: chi-square(0.95; df)).
    chi2_high: float | None = None        # LANEY charts: chi-square(0.95; df)
    # Store the recommended chart as one of a fixed set of words, may be empty, with a default (LANEY charts, from 20 samples).
    recommended_chart: Literal["P", "LANEY_P", "U", "LANEY_U"] | None = None   # LANEY charts, from 20 samples
    # Store the verdict as one of a fixed set of words.
    verdict: Literal["binomial_ok", "poisson_ok", "overdispersed", "underdispersed"]


# Define ChartConfigIn, a set of named values built on BaseModel.
class ChartConfigIn(BaseModel):
    # Allow the model to be filled by field name as well as by alias.
    model_config = ConfigDict(populate_by_name=True)

    # Store the lambda as a number, may be empty, with a default.
    lambda_: float | None = Field(default=None, alias="lambda", allow_inf_nan=False)
    # Store the L as a number, may be empty, with a default.
    L: float | None = Field(default=None, allow_inf_nan=False)

    # Run the next check after all fields are filled in.
    @model_validator(mode="after")
    # Define the check that the design settings are valid.
    def _valid(self):
        # Check whether neither lambda nor L was given.
        if self.lambda_ is None and self.L is None:
            # If so, raise an error asking for at least one.
            raise ValueError("give lambda and / or L")
        # Check whether lambda is outside 0.01 to 1.
        if self.lambda_ is not None and not 0.01 <= self.lambda_ <= 1.0:
            # If so, raise an error with the allowed range.
            raise ValueError("lambda must satisfy 0.01 <= lambda <= 1")
        # Check whether L is not above 0.
        if self.L is not None and not self.L > 0.0:
            # If so, raise an error saying L must be above 0.
            raise ValueError("L must be > 0")
        # Return the checked object.
        return self


# Define ChartConfigOut, a set of named values built on BaseModel.
class ChartConfigOut(BaseModel):
    # Allow the model to be filled by field name as well as by alias.
    model_config = ConfigDict(populate_by_name=True)

    # Store the chart id as a whole number.
    chart_id: int
    # Store the lambda as a number, may be empty, with a default.
    lambda_: float | None = Field(alias="lambda")
    # Store the L as a number, may be empty.
    L: float | None


# Define LjLinesOut, a set of named values built on BaseModel.
class LjLinesOut(BaseModel):
    # Store the mean as a number.
    mean: float
    # Store the s as a number.
    s: float
    # Store the minus3 as a number.
    minus3: float
    # Store the minus2 as a number.
    minus2: float
    # Store the minus1 as a number.
    minus1: float
    # Store the plus1 as a number.
    plus1: float
    # Store the plus2 as a number.
    plus2: float
    # Store the plus3 as a number.
    plus3: float


# Define LjLotOut, a set of named values built on BaseModel.
class LjLotOut(BaseModel):
    # Store the control lot id as text, may be empty (the limit period (frozen baseline) of this lot: its limit_id as text).
    control_lot_id: str | None      # the limit period (frozen baseline) of this lot: its limit_id as text
    # Store the valid from as a date and time in UTC, may be empty.
    valid_from: UtcDatetime | None


# Define Ar1ModelOut, a set of named values built on BaseModel.
class Ar1ModelOut(BaseModel):
    # Store the phi as a number.
    phi: float
    # Store the c as a number.
    c: float
    # Store the sigma e as a number.
    sigma_e: float
    # Store the n as a whole number.
    n: int
    # Store the residual mean as a number.
    residual_mean: float
    # Store the residual r1 as a number, may be empty.
    residual_r1: float | None
    # Store the stationary as a true or false value.
    stationary: bool


# Define SpecCrossingOut, a set of named values built on BaseModel.
class SpecCrossingOut(BaseModel):
    # Store the t index as a whole number, may be empty (first whole t_index at which the fitted line reaches the limit it is heading for).
    t_index: int | None      # first whole t_index at which the fitted line reaches the limit it is heading for
    # Store the limit as one of a fixed set of words, may be empty.
    limit: Literal["USL", "LSL"] | None
    # Store the extrapolation warning as a true or false value, with a default (the crossing lies beyond the configured multiple of the fitted t range: a forecast, not data).
    extrapolation_warning: bool = False   # the crossing lies beyond the configured multiple of the fitted t range: a forecast, not data


# Define LevelAlertOut, a set of named values built on BaseModel.
class LevelAlertOut(BaseModel):
    # Store the target as a number.
    target: float
    # Store the level as a number (the smoothed level (EWMA z) at the end of the window).
    level: float          # the smoothed level (EWMA z) at the end of the window
    # Store the deviation as a number (level - target).
    deviation: float      # level - target
    # Store the band as a number (3 sigma_e sqrt(lambda / (2 - lambda))).
    band: float           # 3 sigma_e sqrt(lambda / (2 - lambda))
    # Store the alert as a true or false value (|deviation| above the band: slow drift away from the TARGET (reported here, not as a signal)).
    alert: bool           # |deviation| above the band: slow drift away from the TARGET (reported here, not as a signal)


# Define TrendCheckOut, a set of named values built on BaseModel.
class TrendCheckOut(BaseModel):
    # Store the runs test failed as a true or false value, may be empty (Wald-Wolfowitz runs test about the median on the baseline; null when not testable).
    runs_test_failed: bool | None   # Wald-Wolfowitz runs test about the median on the baseline; null when not testable
    # Store the z as a number, may be empty.
    z: float | None
    # Store the s inflated as a true or false value (a step change or drift sits inside s, so the overall-sigma limits are too wide).
    s_inflated: bool                # a step change or drift sits inside s, so the overall-sigma limits are too wide
    # Store the note as text, may be empty, with a default.
    note: str | None = None


# Define AutocorrelationOut, a set of named values built on BaseModel.
class AutocorrelationOut(BaseModel):
    # Store the r1 as a number, may be empty (lag-1 autocorrelation of the baseline readings).
    r1: float | None        # lag-1 autocorrelation of the baseline readings
    # Store the warning as a true or false value (|r1| > 0.5 with at least 30 readings).
    warning: bool           # |r1| > 0.5 with at least 30 readings
    # Store the n as a whole number, may be empty, with a default.
    n: int | None = None
    # Store the classification as one of a fixed set of words, may be empty, with a default (fewer than 30 baseline points: not_assessed).
    classification: Literal["independent", "weak", "strong", "not_assessed"] | None = None   # fewer than 30 baseline points: not_assessed
    # Store the recommendation as text, may be empty, with a default (for 'strong': 'trend chart' or the ordered alternatives).
    recommendation: str | None = None      # for 'strong': 'trend chart' or the ordered alternatives
    # Store the warnings as a list, with a default (e.g. NEGATIVE_AUTOCORRELATION_OVER_ADJUSTMENT_OR_MIXED_STREAMS).
    warnings: list[str] = []               # e.g. NEGATIVE_AUTOCORRELATION_OVER_ADJUSTMENT_OR_MIXED_STREAMS


# Define SeriesOut, a set of named values built on BaseModel.
class SeriesOut(BaseModel):
    # Store the chart type as text.
    chart_type: str
    # Store the spread chart in control as a true or false value (true when the chart type has no range chart).
    spread_chart_in_control: bool         # true when the chart type has no range chart
    # Store the interpretation blocked as a true or false value, may be empty (= not spread_chart_in_control: the points' signals are then empty; null with a reason when no spread limits exist).
    interpretation_blocked: bool | None   # = not spread_chart_in_control: the points' signals are then empty; null with a reason when no spread limits exist
    # Store the interpretation blocked reason as text, may be empty (RANGE_OUT_OF_CONTROL).
    interpretation_blocked_reason: str | None   # RANGE_OUT_OF_CONTROL
    # Store the blocked reason as text, may be empty, with a default (the same value under the logic-sheet name).
    blocked_reason: str | None = None           # the same value under the logic-sheet name
    # Store the spec lines as a dictionary, may be empty, with a default ({lsl, usl, target} on charts of individual values; null on charts of subgroup statistics).
    spec_lines: dict[str, float | None] | None = None   # {lsl, usl, target} on charts of individual values; null on charts of subgroup statistics
    # Store the allows spec lines as a true or false value, with a default.
    allows_spec_lines: bool = False
    # Store the gates as a dictionary, may be empty, with a default ({msa_status}: the measurement system behind the parameter).
    gates: dict[str, str] | None = None                 # {msa_status}: the measurement system behind the parameter
    # Store the out of control subgroup ids as a list (subgroup_id of the ranges beyond their limits).
    out_of_control_subgroup_ids: list[int]      # subgroup_id of the ranges beyond their limits
    # Store the warnings as a list (USE_XBAR_S (n > 10); STANDARD_LIMITS_ADEQUATE, SIGMA_METHODS_DIFFER (XBAR_BETWEEN)).
    warnings: list[str]                   # USE_XBAR_S (n > 10); STANDARD_LIMITS_ADEQUATE, SIGMA_METHODS_DIFFER (XBAR_BETWEEN)
    # Store the autocorrelation as a AutocorrelationOut value, may be empty, with a default (I_MR and I_OVERALL only).
    autocorrelation: AutocorrelationOut | None = None   # I_MR and I_OVERALL only
    # Store the dispersion as a DispersionOut value, may be empty, with a default (P_CHART only: chi-square test of the baseline against the binomial model).
    dispersion: DispersionOut | None = None             # P_CHART only: chi-square test of the baseline against the binomial model
    # Store the dispersion ratio as a number, may be empty, with a default (C_CHART only: sample variance / mean of the baseline counts (1 = Poisson)).
    dispersion_ratio: float | None = None               # C_CHART only: sample variance / mean of the baseline counts (1 = Poisson)
    # Store the small count warning as a true or false value, may be empty, with a default (P_CHART only: an expected count n p-bar or n (1 - p-bar) below 5).
    small_count_warning: bool | None = None             # P_CHART only: an expected count n p-bar or n (1 - p-bar) below 5
    # Store the design as a EwmaDesignOut value, may be empty, with a default (EWMA / CUSUM only).
    design: EwmaDesignOut | CusumDesignOut | None = None   # EWMA / CUSUM only
    # Store the open gap as a OpenGapOut value, may be empty, with a default (G_CHART only).
    open_gap: OpenGapOut | None = None                  # G_CHART only
    # Store the open count as a OpenCountOut value, may be empty, with a default (CCC_CHART only).
    open_count: OpenCountOut | None = None              # CCC_CHART only
    # Store the open interval as a OpenIntervalOut value, may be empty, with a default (T_CHART only).
    open_interval: OpenIntervalOut | None = None        # T_CHART only
    # Store the mask as a VMaskOut value, may be empty, with a default (CUSUM view=vmask only).
    mask: VMaskOut | None = None                        # CUSUM view=vmask only
    # Store the shift estimate as a number, may be empty, with a default (CUSUM only: mu0 +/- (K + C / N) at the first signal of the latest run).
    shift_estimate: float | None = None                 # CUSUM only: mu0 +/- (K + C / N) at the first signal of the latest run
    # Store the lines as a LjLinesOut value, may be empty, with a default (LEVEY_JENNINGS only: lines of the latest lot in the window).
    lines: LjLinesOut | None = None                     # LEVEY_JENNINGS only: lines of the latest lot in the window
    # Store the lot as a LjLotOut value, may be empty, with a default (LEVEY_JENNINGS only).
    lot: LjLotOut | None = None                         # LEVEY_JENNINGS only
    # Store the provisional as a true or false value, may be empty, with a default (LEVEY_JENNINGS only: fewer than 20 baseline results).
    provisional: bool | None = None                     # LEVEY_JENNINGS only: fewer than 20 baseline results
    # Store the config as a ZoneConfigOut value, may be empty, with a default (ZONE only: weights and threshold in use).
    config: ZoneConfigOut | None = None                 # ZONE only: weights and threshold in use
    # Store the products as a list, may be empty, with a default (ZMR only).
    products: list[ProductOut] | None = None            # ZMR only
    # Store the products missing baseline as a list, may be empty, with a default (ZMR only).
    products_missing_baseline: list[str | None] | None = None   # ZMR only
    # Store the model as a TrendModelOut value, may be empty, with a default (TREND only: the OLS line fitted on the baseline).
    model: TrendModelOut | Ar1ModelOut | MovingClModelOut | None = None                  # TREND only: the OLS line fitted on the baseline
    # Store the projected spec crossing as a SpecCrossingOut value, may be empty, with a default (TREND only).
    projected_spec_crossing: SpecCrossingOut | None = None   # TREND only
    # Store the sigma mr as a number, may be empty, with a default (I_OVERALL only: MR_bar / d2(2) of the baseline).
    sigma_mr: float | None = None                       # I_OVERALL only: MR_bar / d2(2) of the baseline
    # Store the n rejected no product as a whole number, may be empty, with a default (ZMR only: readings with a NULL product_id (rejected, never standardised)).
    n_rejected_no_product: int | None = None            # ZMR only: readings with a NULL product_id (rejected, never standardised)
    # Store the level alert as a LevelAlertOut value, may be empty, with a default (EWMA_PRED only: level versus TARGET (null without a TARGET)).
    level_alert: LevelAlertOut | None = None             # EWMA_PRED only: level versus TARGET (null without a TARGET)
    # Store the suspect subgroups as a list, may be empty, with a default (MIDRANGE only: subgroups whose range is above the R-chart UCL (a range outlier skews the midrange)).
    suspect_subgroups: list[int] | None = None           # MIDRANGE only: subgroups whose range is above the R-chart UCL (a range outlier skews the midrange)
    # Store the trend check as a TrendCheckOut value, may be empty, with a default (I_OVERALL only: the mandatory drift / step check that goes with overall-sigma limits).
    trend_check: TrendCheckOut | None = None            # I_OVERALL only: the mandatory drift / step check that goes with overall-sigma limits
    # Store the ratio overall to mr as a number, may be empty, with a default (I_OVERALL only: s / sigma_mr; < 1.2 adds warning USE_I_MR).
    ratio_overall_to_mr: float | None = None            # I_OVERALL only: s / sigma_mr; < 1.2 adds warning USE_I_MR
    # Store the normality warning as a true or false value, may be empty (I_MR and S2 charts: baseline readings fail Shapiro-Wilk (p < 0.05); null otherwise).
    normality_warning: bool | None        # I_MR and S2 charts: baseline readings fail Shapiro-Wilk (p < 0.05); null otherwise
    # Store the ratio between to within as a number, may be empty (XBAR_BETWEEN only: sigma between subgroups / sigma of a mean from within-subgroup noise).
    ratio_between_to_within: float | None # XBAR_BETWEEN only: sigma between subgroups / sigma of a mean from within-subgroup noise
    # Store the ratio reason code as text, may be empty, with a default (XBAR_BETWEEN: why the ratio is null (UNEQUAL_N | ZERO_VARIANCE | INSUFFICIENT_DATA); the limits are still returned).
    ratio_reason_code: str | None = None  # XBAR_BETWEEN: why the ratio is null (UNEQUAL_N | ZERO_VARIANCE | INSUFFICIENT_DATA); the limits are still returned
    # Store the points as a list.
    points: list[PointOut]
    # Store the size ratio warning as a true or false value (largest / smallest subgroup size > 2: suggest the standardised chart).
    size_ratio_warning: bool              # largest / smallest subgroup size > 2: suggest the standardised chart
    # Store the limit periods as a list (frozen limit rows only (no trial limits)).
    limit_periods: list[LimitPeriodOut]   # frozen limit rows only (no trial limits)
    # Store the limits as a list (kept from the earlier contract; includes trial limits (is_trial)).
    limits: list[SeriesLimitOut]          # kept from the earlier contract; includes trial limits (is_trial)


# Define StoredSignalOut, a set of named values built on BaseModel.
class StoredSignalOut(BaseModel):
    # Store the signal id as a whole number.
    signal_id: int
    # Store the point id as an ID kept as text.
    point_id: IdStr
    # Store the t as a date and time in UTC.
    t: UtcDatetime
    # Store the rule code as text.
    rule_code: str
    # Store the rule name as text.
    rule_name: str
    # Store the side as one of a fixed set of words, may be empty.
    side: Literal["high", "low", "both"] | None
    # Store the severity as one of a fixed set of words.
    severity: Literal["high", "medium", "low"]
    # Store the pattern point ids as a list.
    pattern_point_ids: list[IdStr]
    # Store the limit id as a whole number, may be empty.
    limit_id: int | None
    # Store the acknowledged by as text, may be empty.
    acknowledged_by: str | None
    # Store the acknowledged at as a date and time in UTC, may be empty, with a default.
    acknowledged_at: UtcDatetime | None = None
    # Store the acknowledge note as text, may be empty, with a default.
    acknowledge_note: str | None = None


# Define AcknowledgeIn, a set of named values built on BaseModel.
class AcknowledgeIn(BaseModel):
    # Store the note as text, may be empty, with a default.
    note: str | None = Field(default=None, max_length=500)


# Define AcknowledgementOut, a set of named values built on BaseModel.
class AcknowledgementOut(BaseModel):
    # Store the signal id as a whole number.
    signal_id: int
    # Store the chart id as a whole number.
    chart_id: int
    # Store the point id as an ID kept as text.
    point_id: IdStr
    # Store the rule code as text.
    rule_code: str
    # Store the acknowledged by as text.
    acknowledged_by: str
    # Store the acknowledged at as a date and time in UTC.
    acknowledged_at: UtcDatetime
    # Store the acknowledge note as text, may be empty.
    acknowledge_note: str | None


# Define SignalsOut, a set of named values built on BaseModel.
class SignalsOut(BaseModel):
    # Store the signals as a list.
    signals: list[StoredSignalOut]


# Define SpreadPointOut, a set of named values built on BaseModel.
class SpreadPointOut(BaseModel):
    # Store the subgroup id as a whole number, may be empty (null on the MR chart (individuals)).
    subgroup_id: int | None  # null on the MR chart (individuals)
    # Store the point id as an ID kept as text (id of the subgroup's last reading (the reading itself on the MR chart)).
    point_id: IdStr         # id of the subgroup's last reading (the reading itself on the MR chart)
    # Store the measurement id as an ID kept as text, may be empty, with a default (MR chart: equals point_id).
    measurement_id: IdStr | None = None   # MR chart: equals point_id
    # Store the t as a date and time in UTC.
    t: UtcDatetime
    # Store the n as a whole number, may be empty (null on the MR chart).
    n: int | None           # null on the MR chart
    # Store the value as a number (the subgroup range R_j / standard deviation S_j / moving range MR_i).
    value: float            # the subgroup range R_j / standard deviation S_j / moving range MR_i
    # Store the signals as a list.
    signals: list[SignalOut]
    # Store the cl as a number, may be empty (the limits that apply to this point (null before the first frozen row)).
    cl: float | None        # the limits that apply to this point (null before the first frozen row)
    # Store the ucl as a number, may be empty.
    ucl: float | None
    # Store the lcl as a number, may be empty.
    lcl: float | None
    # Store the lcl is clamped as a true or false value.
    lcl_is_clamped: bool


# Define SpreadLimitOut, a set of named values built on BaseModel.
class SpreadLimitOut(BaseModel):
    # Store the limit id as a whole number, may be empty (null for trial limits).
    limit_id: int | None    # null for trial limits
    # Store the valid from as a date and time in UTC, may be empty.
    valid_from: UtcDatetime | None
    # Store the valid to as a date and time in UTC, may be empty.
    valid_to: UtcDatetime | None
    # Store the cl as a number.
    cl: float
    # Store the ucl as a number.
    ucl: float
    # Store the lcl as a number, with a default (a spread limit is never negative).
    lcl: float = Field(ge=0)   # a spread limit is never negative
    # Store the sigma as a number (sigma hat = R_bar / d2(n), held fixed).
    sigma: float            # sigma hat = R_bar / d2(n), held fixed
    # Store the lcl is clamped as a true or false value (LCL = 0 is a floor, not a statistical limit: no low-side signal).
    lcl_is_clamped: bool    # LCL = 0 is a floor, not a statistical limit: no low-side signal
    # Store the is trial as a true or false value.
    is_trial: bool


# Define SpreadSeriesOut, a set of named values built on BaseModel.
class SpreadSeriesOut(BaseModel):
    # Store the chart type as text.
    chart_type: str
    # Store the panel as one of a fixed set of words.
    panel: Literal["spread", "mr_of_means", "within"]
    # Store the in control as a true or false value.
    in_control: bool
    # Store the points as a list.
    points: list[SpreadPointOut]
    # Store the limits as a list.
    limits: list[SpreadLimitOut]
    # Store the warnings as a list (INADEQUATE_RESOLUTION).
    warnings: list[str]     # INADEQUATE_RESOLUTION
    # Store the n skipped as a whole number, with a default (subgroups of one reading: no range / S exists, so they are not plotted (never as 0)).
    n_skipped: int = 0      # subgroups of one reading: no range / S exists, so they are not plotted (never as 0)
    # Store the reason code as one of a fixed set of words, may be empty, with a default (THREE_WAY: the within sigma could not be estimated; the panel has no limits and no NaN).
    reason_code: Literal["SIGMA_W_UNAVAILABLE"] | None = None   # THREE_WAY: the within sigma could not be estimated; the panel has no limits and no NaN


# Define VarianceComponentsOut, a set of named values built on BaseModel.
class VarianceComponentsOut(BaseModel):
    # Store the sigma within as a number.
    sigma_within: float
    # Store the sigma between as a number.
    sigma_between: float
    # Store the sigma bw as a number (sqrt(sigma_between^2 + sigma_within^2): sigma for between / within capability).
    sigma_bw: float          # sqrt(sigma_between^2 + sigma_within^2): sigma for between / within capability
    # Store the pct between as a number (100 sigma_b^2 / (sigma_b^2 + sigma_w^2)).
    pct_between: float       # 100 sigma_b^2 / (sigma_b^2 + sigma_w^2)
    # Store the between clamped as a true or false value (no detectable between component: recommend the ordinary X-bar chart).
    between_clamped: bool    # no detectable between component: recommend the ordinary X-bar chart
    # Store the approximate as a true or false value (unequal n: harmonic mean of n in the subtraction).
    approximate: bool        # unequal n: harmonic mean of n in the subtraction
    # Store the within method as one of a fixed set of words.
    within_method: Literal["rbar", "sbar", "pooled"]
    # Store the sigma xbar as a number (MR_bar(xbar) / d2(2)).
    sigma_xbar: float        # MR_bar(xbar) / d2(2)
    # Store the n subgroups as a whole number.
    n_subgroups: int
