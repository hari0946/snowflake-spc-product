from typing import Annotated, Any, Literal

from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, model_validator

from app.models.schemas import UtcDatetime

def _id_str(v):
    """Ids of readings, points and inspections are 64-bit hashes that exceed JavaScript's safe integer range: they are always sent as strings."""
    return v if v is None or isinstance(v, str) else str(int(v))


IdStr = Annotated[str, BeforeValidator(_id_str)]

RuleSetName = Literal["WE", "NELSON", "AIAG", "WESTGARD", "CUSTOM"]
SubgroupMode = Literal["column", "size", "time"]


class ParameterOut(BaseModel):
    param_id: int
    machine_id: str | None
    tag: str | None
    uom: str | None
    lsl: float | None
    usl: float | None
    target: float | None
    resolution: float | None
    is_one_sided: bool | None
    is_control_material: bool | None = None
    expected_drift: bool | None = None
    is_customer_critical: bool | None = None


class ProductReadingsOut(BaseModel):
    product_id: str | None          # null: readings without a product (the statistics routes cannot select them)
    first_at: UtcDatetime
    last_at: UtcDatetime
    n_readings: int


class ParameterListItemOut(BaseModel):
    param_id: int
    machine_id: str | None
    tag: str | None                 # the readable parameter name
    uom: str | None
    products: list[ProductReadingsOut]   # empty when the parameter has no readings


class ChartListItemOut(BaseModel):
    chart_id: int
    param_id: int
    tag: str | None
    machine_id: str | None
    uom: str | None
    chart_type: str
    subgroup_mode: str | None
    subgroup_size: int | None
    rule_set: str | None
    chart_machine_id: str | None      # the chart's own stream, when it has one
    chart_product_id: str | None
    is_active: bool | None
    has_frozen_limits: bool
    source: Literal["measurements", "inspections", "events"] | None   # what the chart is drawn from; null for a chart type the backend does not know
    first_at: UtcDatetime | None      # first / last row of that source; null when it has none
    last_at: UtcDatetime | None
    n_rows: int


class PageResultOut(BaseModel):
    status: int                      # the HTTP status the result's own route answered
    body: dict[str, Any]             # that route's answer: {data, meta} or {code, detail, ...}


class PageStatisticsOut(BaseModel):
    group: Literal["quick", "slow"]
    results: dict[str, PageResultOut]


class ChartFields(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    param_id: int
    chart_type: str = Field(min_length=1, max_length=64)
    subgroup_mode: SubgroupMode
    subgroup_size: int | None = Field(default=None, ge=1)
    subgroup_seconds: int | None = Field(default=None, ge=1)
    rule_set: RuleSetName
    baseline_from: UtcDatetime | None = None
    baseline_to: UtcDatetime | None = None
    lambda_: float | None = Field(default=None, alias="lambda", allow_inf_nan=False)
    ewma_l: float | None = Field(default=None, allow_inf_nan=False)
    cusum_k: float | None = Field(default=None, allow_inf_nan=False)
    cusum_h: float | None = Field(default=None, allow_inf_nan=False)
    machine_id: str | None = Field(default=None, min_length=1, max_length=256, description="the stream the chart is bound to (required when the data hold several machines)")
    product_id: str | None = Field(default=None, min_length=1, max_length=256)


class ChartCreateIn(ChartFields):
    @model_validator(mode="after")
    def _consistent(self):
        if self.subgroup_mode == "size" and self.subgroup_size is None:
            raise ValueError("subgroup_size is required when subgroup_mode is 'size'")
        if self.subgroup_mode == "time" and self.subgroup_seconds is None:
            raise ValueError("subgroup_seconds is required when subgroup_mode is 'time'")
        if (self.baseline_from is None) != (self.baseline_to is None):
            raise ValueError("give both baseline_from and baseline_to, or neither")
        if self.baseline_from is not None and not self.baseline_from < self.baseline_to:
            raise ValueError("baseline_from must be before baseline_to")
        return self


class ChartOut(ChartFields):
    chart_id: int
    warnings: list[str] = []        # NATURAL_SUBGROUPS_AVAILABLE: n = 1 chosen although the data carry SUBGROUP_ID groups of n >= 2


class FreezeIn(BaseModel):
    locked_by: str = Field(min_length=1, max_length=256)


class LimitOut(BaseModel):
    limit_id: int
    chart_id: int
    cl: float | None
    ucl: float | None
    lcl: float | None
    sigma: float | None
    sigma_method: str | None
    n_points: int | None
    limit_source: str | None
    valid_from: UtcDatetime | None
    valid_to: UtcDatetime | None
    locked_by: str | None
    locked_at: UtcDatetime | None
    constants_version: str | None
    source_query_id: str | None
    baseline_from: UtcDatetime | None = None   # the window the limits were computed from
    baseline_to: UtcDatetime | None = None


class SignalOut(BaseModel):
    rule_code: str
    decision: Literal["reject", "warning"] | None = None   # Levey-Jennings rules only
    side: Literal["high", "low"] | None   # 'high' = above the centre line / UCL side
    severity: str
    pattern_point_ids: list[IdStr]


class PointOut(BaseModel):
    point_id: IdStr
    t: UtcDatetime
    value: float
    z: float | None
    z_reason_code: str | None  # NO_LIMITS | ZERO_SIGMA | Z_NOT_FINITE when z is null
    signals: list[SignalOut]
    id: IdStr                  # same value as point_id
    limit_id: int | None       # the limit row valid at t; null for trial limits or when none applies
    cl: float | None
    ucl: float | None
    lcl: float | None
    is_excluded: bool          # in CTRL_EXCLUSION: not evaluated, draw hollow
    subgroup_id: int | None    # subgroup charts only: 1-based number of the subgroup; point_id is its last reading
    n: int | None              # subgroup size (n = 1: widest limits, draw hollow)
    xbar: float | None         # subgroup mean (equals value)
    measurement_id: IdStr | None = None   # I_MR only: equals point_id
    hollow: bool = False       # subgroup charts: a one-reading subgroup (widest limits) is drawn hollow
    zone: Literal["C", "B", "A", "OUT"] | None = None   # zone charts: band of one sigma; on a boundary the outer zone (display only)
    side: Literal["above", "below", "on"] | None = None  # zone charts: which side of the centre line
    weight: int | None = None           # ZONE only: weight of the point's zone
    score: int | None = None            # ZONE only: cumulative score S_i
    signal: bool | None = None          # ZONE only: S_i >= threshold
    ucl_count: int | None = None     # limit_form=probability: exact UCL as a count (ucl is then in plotted units)
    lcl_count: int | None = None     # exact LCL as a count; null = no lower limit
    demerits_total: float | None = None   # D_CHART only: D_i = sum_j w_j c_ij (value is D_i / units)
    by_class: dict[str, int] | None = None   # D_CHART only: defects per class
    event_id: int | None = None         # G_CHART only (value is the gap before the event)
    count: int | None = None            # Z_P / Z_U only: defectives (P) or defects (U)
    raw_value: float | None = None      # Z_P / Z_U only: p_i or u_i
    expected_count: float | None = None # Z_P / Z_U only: n_i p_bar or n_i u_bar
    caution: bool | None = None         # Z_P / Z_U only: expected count below 5, no zone rules applied
    units: float | None = None          # U_CHART only: inspection units n_i
    defects: int | None = None          # U_CHART only: defects c_i (value is u_i = c_i / n_i)
    inspection_id: IdStr | None = None    # P_CHART only
    defectives: int | None = None       # P_CHART only (n is the sample size, value the proportion)
    forecast: float | None = None       # EWMA_PRED only: z_(t-1), the forecast of the reading
    error: float | None = None          # EWMA_PRED only: value - forecast (the plotted statistic)
    cusum: float | None = None          # CUSUM view=vmask only: the raw cumulative sum S_i of the segment
    c_plus: float | None = None         # CUSUM only
    c_minus: float | None = None
    n_plus: int | None = None           # CUSUM only: consecutive points with C+ > 0
    n_minus: int | None = None
    i: int | None = None                # EWMA only: points since the last restart (1-based)
    run_id: int | None = None           # LEVEY_JENNINGS only: null (no run column in the data)
    level: str | None = None            # LEVEY_JENNINGS only: the control level = the reading's PRODUCT_ID
    product_id: str | None = None       # ZMR only
    target: float | None = None         # ZMR only: T_p of the point's product
    sigma_p: float | None = None        # ZMR only
    mr_z: float | None = None           # ZMR only: |Z - previous evaluated Z|
    evaluated: bool | None = None       # ZMR only: false = shown hollow, not evaluated (no usable baseline, or sigma_p = 0)
    predicted: float | None = None      # RESIDUAL_AR1 only: c + phi x_(t-1), null for the first reading
    t_index: int | None = None          # TREND only: readings since the last tool change (1-based)
    fitted: float | None = None         # TREND only: a + b t_index
    residual: float | None = None       # TREND only: value - fitted
    raw: float | None = None            # MAMR only: the reading itself (value is the moving average)
    w_eff: int | None = None            # MAMR only: readings in the average, min(position, w)
    range_out_of_control: bool | None = None   # MIDRANGE only: this subgroup's R exceeds the R-chart UCL
    mr: float | None = None             # I_MR only: |value - previous plotted value|, null for the first point


class SeriesLimitOut(BaseModel):
    limit_id: int | None  # null for trial limits
    cl: float | None
    ucl: float | None
    lcl: float | None
    zones: dict[str, float | None] | None = None    # zone charts: {u1, u2, l1, l2}; l1 / l2 null when the LCL is clamped
    sigma: float | None
    sigma_method: str | None
    sigma_basis: Literal["within", "scatter of midranges"] | None = None   # MIDRANGE only: which sigma the limits use, so the two cannot be mixed
    is_trial: bool
    valid_from: UtcDatetime | None
    valid_to: UtcDatetime | None
    span: int | None = None      # MAMR chart: the moving-average span w
    mu: float | None = None      # XBAR_Z only: the baseline weighted grand mean (cl / ucl / lcl are then 0, +3, -3)
    sigma_within: float | None = None   # XBAR_Z only: pooled within sigma
    pbar: float | None = None    # P_CHART / NP_CHART only: the centre p-bar
    ubar: float | None = None    # U_CHART only: the centre u-bar
    median: float | None = None  # G_CHART only
    p_hat: float | None = None   # G_CHART only: 1 / (g_bar + 1)
    limit_form: str | None = None   # G_CHART only: 'probability' | 'three_sigma'
    cl_time: float | None = None    # T_CHART only: cl / ucl / lcl are in y = t^(1/3.6); these are y^3.6 (lcl_time 0 when lcl <= 0)
    ucl_time: float | None = None
    lcl_time: float | None = None
    transform: str | None = None    # T_CHART only: 't^(1/3.6)'
    achieved_alpha_upper: float | None = None   # limit_form=probability on P / NP / C / U: P(X > UCL) at the mean sample size
    achieved_alpha_lower: float | None = None   # P(X < LCL); null when there is no lower limit
    three_sigma_ucl: float | None = None        # the 3-sigma UCL for comparison
    p0: float | None = None         # CCC_CHART only: in-control defective fraction
    low_signal_possible: bool | None = None   # CCC_CHART only: LCL >= 1
    var_sum: float | None = None    # D_CHART only: sum_j w_j^2 u_j (sigma_i = sqrt(var_sum / n_i))
    weights: dict[str, float] | None = None   # D_CHART only
    center: float | None = None  # LANEY_P / LANEY_U only: p-bar or u-bar
    center_raw: float | None = None   # Z_P / Z_U only: p-bar or u-bar (cl / ucl / lcl are then 0, 3, -3)
    sigma_z: float | None = None # LANEY_P / LANEY_U only: MR-bar(z) / d2(2)
    lcl_is_clamped: bool | None = None   # NP_CHART only: the computed LCL was below 0 (no low-side signal)
    n: int | None = None         # NP_CHART only: the constant sample size
    alpha: float | None = None   # S2 chart: probability-limit alpha (0.0027)
    df: float | None = None      # S2 chart: degrees of freedom of the limits (n - 1)


class LimitPeriodOut(BaseModel):
    limit_id: int
    valid_from: UtcDatetime | None
    valid_to: UtcDatetime | None
    source: str | None


class TrendModelOut(BaseModel):
    intercept: float
    slope: float
    s_e: float
    n: int
    r_squared: float


class ProductOut(BaseModel):
    product_id: str | None
    target: float | None
    sigma: float | None
    n: int
    sigma_source: Literal["by_product", "historical"] | None


class ZoneConfigOut(BaseModel):
    weights: list[int]            # [wC, wB, wA, wOUT]
    threshold: int
    arl_in_control: float         # exact in-control ARL for independent standard normal readings (Markov chain)


class EwmaDesignOut(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    lambda_: float = Field(alias="lambda")
    L: float
    mu0: float
    sigma: float
    arl0: float | None            # in-control ARL of the steady-state design for normal data (Brook-Evans Markov chain)
    mu0_source: Literal["target", "baseline_mean"]
    target_source: Literal["target", "baseline"] = "target"   # 'baseline' when TARGET is null and the baseline mean is used
    steady_state_ucl: float       # mu0 + L sigma sqrt(lambda / (2 - lambda))
    steady_state_lcl: float
    converged_at_i: int           # from this i the exact limits are within 1 % of the steady-state ones
    limit_form: Literal["exact", "steady_state"]   # the form the points' ucl / lcl use


class CusumDesignOut(BaseModel):
    mu0: float
    sigma: float
    k: float
    h: float
    K: float                      # reference value k sigma
    H: float                      # decision interval h sigma
    arl0: float | None            # two-sided in-control ARL (Brook-Evans Markov chain)
    mu0_source: Literal["target", "baseline_mean"]
    target_source: Literal["target", "baseline"] = "target"   # 'baseline' when TARGET is null and the baseline mean is used (flagged)
    shewhart_L: float | None = None       # combined Shewhart-CUSUM: the Shewhart multiplier L_s; null = plain CUSUM
    arl0_combined: float | None = None    # in-control ARL of the combined scheme (null when shewhart_L is null)


class OpenIntervalOut(BaseModel):
    time_since_last: float        # T_CHART: time (configured unit) from the last event to the end of the window
    above_ucl: bool


class OpenCountOut(BaseModel):
    since_last_defective: int     # CCC_CHART: items inspected since the last defective
    above_ucl: bool


class OpenGapOut(BaseModel):
    units_since_last_event: int   # whole gap units from the last event to the end of the window
    above_ucl: bool


class VMaskOut(BaseModel):
    anchor_i: int                 # the latest point's sample number
    anchor_s: float               # its cumulative sum
    lead_d: float                 # vertex distance ahead, d = H / K = h / k samples
    slope_K: float                # arm slope per sample, K = k sigma
    upper_arm: list[tuple[int, float]]   # [sample j, S_anchor + H + K (anchor_i - j)] from j = anchor_i back (at most 500 samples)
    lower_arm: list[tuple[int, float]]   # [sample j, S_anchor - H - K (anchor_i - j)]


class ModelFitOut(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    lambda_: float = Field(alias="lambda")
    sse: float
    sigma_e: float
    n: int
    at_bound: bool
    bound: Literal["lower", "upper"] | None
    recommendation: Literal["I_MR"] | None     # at the lower bound: the data are not positively autocorrelated
    warnings: list[str] = []                   # RANDOM_WALK when lambda sits at the upper end (near 1)


class MovingClModelOut(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    lambda_: float = Field(alias="lambda")
    sigma_e: float


class DispersionOut(BaseModel):
    chi2: float
    df: int
    sigma_z: float                # sqrt(chi2 / df)
    chi2_low: float | None = None         # LANEY charts: chi-square(0.05; df)
    chi2_high: float | None = None        # LANEY charts: chi-square(0.95; df)
    recommended_chart: Literal["P", "LANEY_P", "U", "LANEY_U"] | None = None   # LANEY charts, from 20 samples
    verdict: Literal["binomial_ok", "poisson_ok", "overdispersed", "underdispersed"]


class ChartConfigIn(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    lambda_: float | None = Field(default=None, alias="lambda", allow_inf_nan=False)
    L: float | None = Field(default=None, allow_inf_nan=False)

    @model_validator(mode="after")
    def _valid(self):
        if self.lambda_ is None and self.L is None:
            raise ValueError("give lambda and / or L")
        if self.lambda_ is not None and not 0.01 <= self.lambda_ <= 1.0:
            raise ValueError("lambda must satisfy 0.01 <= lambda <= 1")
        if self.L is not None and not self.L > 0.0:
            raise ValueError("L must be > 0")
        return self


class ChartConfigOut(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    chart_id: int
    lambda_: float | None = Field(alias="lambda")
    L: float | None


class LjLinesOut(BaseModel):
    mean: float
    s: float
    minus3: float
    minus2: float
    minus1: float
    plus1: float
    plus2: float
    plus3: float


class LjLotOut(BaseModel):
    control_lot_id: str | None      # the limit period (frozen baseline) of this lot: its limit_id as text
    valid_from: UtcDatetime | None


class Ar1ModelOut(BaseModel):
    phi: float
    c: float
    sigma_e: float
    n: int
    residual_mean: float
    residual_r1: float | None
    stationary: bool


class SpecCrossingOut(BaseModel):
    t_index: int | None      # first whole t_index at which the fitted line reaches the limit it is heading for
    limit: Literal["USL", "LSL"] | None
    extrapolation_warning: bool = False   # the crossing lies beyond the configured multiple of the fitted t range: a forecast, not data


class LevelAlertOut(BaseModel):
    target: float
    level: float          # the smoothed level (EWMA z) at the end of the window
    deviation: float      # level - target
    band: float           # 3 sigma_e sqrt(lambda / (2 - lambda))
    alert: bool           # |deviation| above the band: slow drift away from the TARGET (reported here, not as a signal)


class TrendCheckOut(BaseModel):
    runs_test_failed: bool | None   # Wald-Wolfowitz runs test about the median on the baseline; null when not testable
    z: float | None
    s_inflated: bool                # a step change or drift sits inside s, so the overall-sigma limits are too wide
    note: str | None = None


class AutocorrelationOut(BaseModel):
    r1: float | None        # lag-1 autocorrelation of the baseline readings
    warning: bool           # |r1| > 0.5 with at least 30 readings
    n: int | None = None
    classification: Literal["independent", "weak", "strong", "not_assessed"] | None = None   # fewer than 30 baseline points: not_assessed
    recommendation: str | None = None      # for 'strong': 'trend chart' or the ordered alternatives
    warnings: list[str] = []               # e.g. NEGATIVE_AUTOCORRELATION_OVER_ADJUSTMENT_OR_MIXED_STREAMS


class SeriesOut(BaseModel):
    chart_type: str
    spread_chart_in_control: bool         # true when the chart type has no range chart
    interpretation_blocked: bool | None   # = not spread_chart_in_control: the points' signals are then empty; null with a reason when no spread limits exist
    interpretation_blocked_reason: str | None   # RANGE_OUT_OF_CONTROL
    blocked_reason: str | None = None           # the same value under the logic-sheet name
    spec_lines: dict[str, float | None] | None = None   # {lsl, usl, target} on charts of individual values; null on charts of subgroup statistics
    allows_spec_lines: bool = False
    gates: dict[str, str] | None = None                 # {msa_status}: the measurement system behind the parameter
    out_of_control_subgroup_ids: list[int]      # subgroup_id of the ranges beyond their limits
    warnings: list[str]                   # USE_XBAR_S (n > 10); STANDARD_LIMITS_ADEQUATE, SIGMA_METHODS_DIFFER (XBAR_BETWEEN)
    autocorrelation: AutocorrelationOut | None = None   # I_MR and I_OVERALL only
    dispersion: DispersionOut | None = None             # P_CHART only: chi-square test of the baseline against the binomial model
    dispersion_ratio: float | None = None               # C_CHART only: sample variance / mean of the baseline counts (1 = Poisson)
    small_count_warning: bool | None = None             # P_CHART only: an expected count n p-bar or n (1 - p-bar) below 5
    design: EwmaDesignOut | CusumDesignOut | None = None   # EWMA / CUSUM only
    open_gap: OpenGapOut | None = None                  # G_CHART only
    open_count: OpenCountOut | None = None              # CCC_CHART only
    open_interval: OpenIntervalOut | None = None        # T_CHART only
    mask: VMaskOut | None = None                        # CUSUM view=vmask only
    shift_estimate: float | None = None                 # CUSUM only: mu0 +/- (K + C / N) at the first signal of the latest run
    lines: LjLinesOut | None = None                     # LEVEY_JENNINGS only: lines of the latest lot in the window
    lot: LjLotOut | None = None                         # LEVEY_JENNINGS only
    provisional: bool | None = None                     # LEVEY_JENNINGS only: fewer than 20 baseline results
    config: ZoneConfigOut | None = None                 # ZONE only: weights and threshold in use
    products: list[ProductOut] | None = None            # ZMR only
    products_missing_baseline: list[str | None] | None = None   # ZMR only
    model: TrendModelOut | Ar1ModelOut | MovingClModelOut | None = None                  # TREND only: the OLS line fitted on the baseline
    projected_spec_crossing: SpecCrossingOut | None = None   # TREND only
    sigma_mr: float | None = None                       # I_OVERALL only: MR_bar / d2(2) of the baseline
    n_rejected_no_product: int | None = None            # ZMR only: readings with a NULL product_id (rejected, never standardised)
    level_alert: LevelAlertOut | None = None             # EWMA_PRED only: level versus TARGET (null without a TARGET)
    suspect_subgroups: list[int] | None = None           # MIDRANGE only: subgroups whose range is above the R-chart UCL (a range outlier skews the midrange)
    trend_check: TrendCheckOut | None = None            # I_OVERALL only: the mandatory drift / step check that goes with overall-sigma limits
    ratio_overall_to_mr: float | None = None            # I_OVERALL only: s / sigma_mr; < 1.2 adds warning USE_I_MR
    normality_warning: bool | None        # I_MR and S2 charts: baseline readings fail Shapiro-Wilk (p < 0.05); null otherwise
    ratio_between_to_within: float | None # XBAR_BETWEEN only: sigma between subgroups / sigma of a mean from within-subgroup noise
    ratio_reason_code: str | None = None  # XBAR_BETWEEN: why the ratio is null (UNEQUAL_N | ZERO_VARIANCE | INSUFFICIENT_DATA); the limits are still returned
    points: list[PointOut]
    size_ratio_warning: bool              # largest / smallest subgroup size > 2: suggest the standardised chart
    limit_periods: list[LimitPeriodOut]   # frozen limit rows only (no trial limits)
    limits: list[SeriesLimitOut]          # kept from the earlier contract; includes trial limits (is_trial)


class StoredSignalOut(BaseModel):
    signal_id: int
    point_id: IdStr
    t: UtcDatetime
    rule_code: str
    rule_name: str
    side: Literal["high", "low", "both"] | None
    severity: Literal["high", "medium", "low"]
    pattern_point_ids: list[IdStr]
    limit_id: int | None
    acknowledged_by: str | None
    acknowledged_at: UtcDatetime | None = None
    acknowledge_note: str | None = None


class AcknowledgeIn(BaseModel):
    note: str | None = Field(default=None, max_length=500)


class AcknowledgementOut(BaseModel):
    signal_id: int
    chart_id: int
    point_id: IdStr
    rule_code: str
    acknowledged_by: str
    acknowledged_at: UtcDatetime
    acknowledge_note: str | None


class SignalsOut(BaseModel):
    signals: list[StoredSignalOut]


class SpreadPointOut(BaseModel):
    subgroup_id: int | None  # null on the MR chart (individuals)
    point_id: IdStr         # id of the subgroup's last reading (the reading itself on the MR chart)
    measurement_id: IdStr | None = None   # MR chart: equals point_id
    t: UtcDatetime
    n: int | None           # null on the MR chart
    value: float            # the subgroup range R_j / standard deviation S_j / moving range MR_i
    signals: list[SignalOut]
    cl: float | None        # the limits that apply to this point (null before the first frozen row)
    ucl: float | None
    lcl: float | None
    lcl_is_clamped: bool


class SpreadLimitOut(BaseModel):
    limit_id: int | None    # null for trial limits
    valid_from: UtcDatetime | None
    valid_to: UtcDatetime | None
    cl: float
    ucl: float
    lcl: float = Field(ge=0)   # a spread limit is never negative
    sigma: float            # sigma hat = R_bar / d2(n), held fixed
    lcl_is_clamped: bool    # LCL = 0 is a floor, not a statistical limit: no low-side signal
    is_trial: bool


class SpreadSeriesOut(BaseModel):
    chart_type: str
    panel: Literal["spread", "mr_of_means", "within"]
    in_control: bool
    points: list[SpreadPointOut]
    limits: list[SpreadLimitOut]
    warnings: list[str]     # INADEQUATE_RESOLUTION
    n_skipped: int = 0      # subgroups of one reading: no range / S exists, so they are not plotted (never as 0)
    reason_code: Literal["SIGMA_W_UNAVAILABLE"] | None = None   # THREE_WAY: the within sigma could not be estimated; the panel has no limits and no NaN


class VarianceComponentsOut(BaseModel):
    sigma_within: float
    sigma_between: float
    sigma_bw: float          # sqrt(sigma_between^2 + sigma_within^2): sigma for between / within capability
    pct_between: float       # 100 sigma_b^2 / (sigma_b^2 + sigma_w^2)
    between_clamped: bool    # no detectable between component: recommend the ordinary X-bar chart
    approximate: bool        # unequal n: harmonic mean of n in the subtraction
    within_method: Literal["rbar", "sbar", "pooled"]
    sigma_xbar: float        # MR_bar(xbar) / d2(2)
    n_subgroups: int
