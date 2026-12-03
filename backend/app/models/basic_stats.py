from typing import Literal

from pydantic import BaseModel

from app.models.schemas import UtcDatetime


class MeanOut(BaseModel):
    param_id: int
    uom: str                              # empty string when the parameter has no unit
    n: int
    mean: float | None
    target: float | None
    deviation_from_target: float | None   # round(mean - TARGET, 6); null when TARGET is null
    hint: str | None                      # 'single reading' when n = 1, otherwise null


class MedianOut(BaseModel):
    n: int
    median: float | None
    mean: float | None
    mean_minus_median: float | None  # round(returned mean - returned median, 6)
    is_interpolated: bool = False    # True when an even-n median is the midpoint of two different readings


class ModeOut(BaseModel):
    n: int
    modes: list[float]                 # all tied values, ascending; [] when every value occurs once
    mode_count: int                    # 0 when there is no mode
    mode_share: float                  # mode_count / n; 0.0 when there is no mode
    n_distinct: int
    is_multimodal: bool
    display_mode: float | None         # smallest tied value (tie_rule); null when there is no mode
    tie_rule: Literal["smallest"]
    ties_truncated: bool = False       # True when more than 50 values tie and `modes` lists only the first 50
    hint: str | None                   # 'continuous data, mode not meaningful' when the parameter has no usable RESOLUTION


class RangeGroupOut(BaseModel):
    subgroup_id: int | None            # 1-based subgroup number in time order; null for by=all
    n: int
    range: float
    min: float
    max: float
    range_not_recommended: bool = False  # True when the subgroup has more than 10 readings: use S instead


class RangeOut(BaseModel):
    groups: list[RangeGroupOut]
    range_not_recommended: bool = False  # any subgroup above 10 readings
    recommended_statistic: Literal["S"] | None = None
    n_skipped: int                     # subgroups with a single reading, left out (0 for by=all)
    hint: str | None                   # 'resolution too coarse' when more than 25 % of subgroup ranges are 0


class VarianceOut(BaseModel):
    n: int
    df: int                            # degrees of freedom, n - 1
    variance: float | None
    reason_code: Literal["OVERFLOW"] | None = None   # OVERFLOW: readings so large the squared deviations overflow
    uom_squared: str                   # e.g. 'mm\u00b2'; '' when the parameter has no unit


class StdDevOut(BaseModel):
    n: int
    s: float | None
    six_s: float | None
    tolerance: float | None                           # USL - LSL; null for a one-sided or incomplete specification
    tolerance_reason_code: str | None                 # ONE_SIDED_SPEC | SPEC_LIMITS_MISSING | INVALID_SPEC_LIMITS
    six_s_over_tolerance: float | None
    six_s_over_tolerance_reason_code: str | None
    low_confidence: bool                              # n < 30
    unbiased: float | None = None                     # s / c4(n); present only with include_unbiased=true; the product's sigma is the plain s


class PopVarOut(BaseModel):
    n: int
    variance_pop: float                          # divisor N
    stddev_pop: float
    variance_sample: float | None                # s^2 (divisor N - 1); null for n = 1
    variance_sample_reason_code: str | None      # N_TOO_SMALL when variance_sample is null
    basis: Literal["population"] = "population"  # always 'population' (divisor N)
    hint: str | None = None                      # 'single reading' when N = 1


class SemOut(BaseModel):
    n: int
    s: float
    sem: float
    r1: float | None                       # lag-1 autocorrelation; null below 30 readings or with zero spread
    r1_reason_code: str | None             # AUTOCORR_NOT_ASSESSED (n < 3) | N_TOO_SMALL | ZERO_VARIANCE when r1 is null
    independence_warning: bool             # |r1| above APP_CONFIG.AUTOCORR_R1_LIMIT (default 0.5): SEM assumes independent readings
    hint: str | None = None                # 'zero spread' when s = 0 (SEM is then exactly 0)


class CvOut(BaseModel):
    n: int
    mean: float
    s: float
    cv: float | None                     # s / |mean|; null when undefined
    cv_pct: float | None                 # cv x 100
    reason_code: Literal["MEAN_NEAR_ZERO", "NOT_RATIO_SCALE", "NON_POSITIVE_DATA"] | None
    hint: str | None = None              # 'scale type unknown' when the parameter has no unit


class SkewOut(BaseModel):
    n: int
    skewness: float | None                                              # adjusted Fisher-Pearson G1
    std_error: float | None
    classification: Literal["symmetric", "moderate", "strong"] | None   # null when n < 30 or skewness is null
    hint: str | None                                                    # 'too few readings to judge shape' when n < 30
    reason_code: str | None                                             # ZERO_VARIANCE when skewness is null
    max_abs_z: float | None = None                                      # largest |z| beside G1: one outlier dominates the cubed term


class KurtOut(BaseModel):
    n: int
    excess_kurtosis: float | None                                  # G2 (Excel KURT / Minitab); normal data give 0
    classification: Literal["light", "normal", "heavy"] | None     # only for n >= 30; heavy G2 > 1, light G2 < -1
    max_abs_z: float | None                                        # largest |z| beside G2: an outlier dominates the 4th power
    reason_code: str | None                                        # ZERO_VARIANCE | OVERFLOW when excess_kurtosis is null
    hint: str | None = None                                        # 'too few readings to judge shape' when n < 30


class PercentileValueOut(BaseModel):
    p: float
    value: float
    is_extrapolation_risk: bool        # p < 100/(n-1) or p > 100 - 100/(n-1)


class PercentileOut(BaseModel):
    n: int
    method: Literal["linear_type7"]
    values: list[PercentileValueOut]   # same order as the requested p values


class QuartileOut(BaseModel):
    n: int
    q1: float
    median: float                       # 50th percentile, type 7
    q3: float
    iqr: float                          # Q3 - Q1, >= 0
    robust_sigma_iqr: float | None      # IQR / 1.349 (normal data only); null when the IQR is 0
    method: Literal["linear_type7"]
    iqr_zero: bool = False              # True when Q3 = Q1: fences and bin width fall back, they never divide by the IQR
    robust_sigma_reason_code: Literal["IQR_ZERO"] | None = None


class MadOut(BaseModel):
    n: int
    median: float
    mad: float                          # median(|x_i - median|)
    robust_sigma: float                 # 1.4826 x MAD
    s: float                            # sample standard deviation, for comparison
    ratio_s_to_robust: float | None     # s / robust_sigma; null when MAD = 0
    reason_code: Literal["MAD_ZERO"] | None = None   # MAD_ZERO when the ratio is null (outlier tests use the mean-AD form)


class ZPointOut(BaseModel):
    measurement_id: int
    measured_at: UtcDatetime
    value: float
    z: float | None


class ZOut(BaseModel):
    mode: str                         # 'baseline' | 'descriptive'
    mean: float                       # baseline: CL of the frozen limit row; descriptive: mean of the window
    sigma: float                      # baseline: SIGMA of the frozen limit row; descriptive: s of the window
    points: list[ZPointOut]
    reason_code: str | None           # ZERO_VARIANCE when sigma = 0 (every z is null)
    hint: str | None = None           # 'not valid for outlier testing' in descriptive mode


class MrPointOut(BaseModel):
    measurement_id: int
    measured_at: UtcDatetime
    mr: float | None                  # |x_i - x_(i-1)|; null for the first reading


class MrOut(BaseModel):
    n: int
    n_mr: int                         # n - 1
    mr_bar: float
    sigma_mr: float                   # MR_bar / d2(2)
    points: list[MrPointOut]          # one per reading, time order
    hint: str | None                  # 'resolution too coarse' when more than half the MRs are 0
    n_gaps: int = 0                   # pairs of readings split by a changeover / tool change event (no MR across them)


class PooledOut(BaseModel):
    k: int                            # subgroups used (n_i >= 2)
    df: int                           # nu = sum (n_i - 1)
    s_pooled: float
    c4: float                         # c4(nu + 1)
    sigma_unbiased: float             # s_pooled / c4
    n_subgroups_skipped: int          # subgroups with a single reading
    reason_code: Literal["ZERO_VARIANCE"] | None = None   # every subgroup variance is 0: s_pooled = sigma = 0


class GrandMeanOut(BaseModel):
    k: int                                   # subgroups (size-1 subgroups included)
    n_total: int
    grand_mean: float                        # sum n_i x_bar_i / sum n_i
    unweighted_mean_of_means: float          # mean of the subgroup means, for contrast
    n_subgroups_dropped: int = 0             # subgroups dropped for a NaN / Inf mean


class MeanCiOut(BaseModel):
    n: int
    df: int                              # n - 1
    mean: float
    s: float
    t_crit: float | None                 # t(1 - alpha/2; n - 1); null with reason_code QUANTILE_UNDEFINED
    half_width: float | None
    lower: float | None
    upper: float | None
    target: float | None                 # the parameter's TARGET
    target_inside: bool | None           # lower <= target <= upper; null without a target
    independence_warning: bool           # |r1| above APP_CONFIG.AUTOCORR_R1_LIMIT; the interval value is never changed
    note: str | None = None              # 'zero spread: the interval has zero width' when s = 0
    reason_code: Literal["QUANTILE_UNDEFINED"] | None = None


class SigmaCiOut(BaseModel):
    n: int
    df: int                             # n - 1
    s: float
    chi2_upper: float | None            # chi2(1 - alpha/2; n - 1)
    chi2_lower: float | None            # chi2(alpha/2; n - 1)
    lower: float | None
    upper: float | None                 # null with QUANTILE_UNDEFINED when the quantile is 0 / not finite (no infinity is returned)
    upper_over_lower: float | None      # null when lower = 0 (s = 0)
    normality_warning: bool             # Shapiro-Wilk p < 0.05
    reason_code: Literal["ZERO_VARIANCE", "QUANTILE_UNDEFINED"] | None
    note: str | None = None             # 'zero variance: the interval is [0, 0]' when s = 0


class TolOut(BaseModel):
    n: int
    mean: float
    s: float
    k: float | None                           # the factor used for lower and upper; null for the distribution-free interval
    k_method: str                             # 'howe' | 'exact_iso16269_6' | 'one_sided_noncentral_t' | 'distribution_free'
    k_howe: float                             # Howe's factor is always returned
    k_exact: float | None                     # null when the exact integration failed (method_fallback true)
    lower: float | None                       # one-sided specification: only the side that has a limit
    upper: float | None
    lsl: float | None
    usl: float | None
    inside_spec: bool | None                  # lower >= LSL and upper <= USL
    reason_code: str | None                   # why inside_spec is null: ONE_SIDED_SPEC | SPEC_LIMITS_MISSING | INVALID_SPEC_LIMITS
    normality_warning: bool                   # Shapiro-Wilk p < 0.05
    distribution_free_available: bool         # non-normal data and n large enough for the distribution-free interval
    method_fallback: bool = False             # the exact factor failed or timed out: Howe's value was used
    distribution_free_min_n: int | None = None   # n needed for the distribution-free interval at this coverage and confidence


class PredOut(BaseModel):
    n: int
    df: int                              # n - 1
    mean: float
    s: float
    t_crit: float | None                 # t(1 - alpha/2; n - 1); null with reason_code QUANTILE_UNDEFINED
    half_width: float | None             # t_crit * s * sqrt(1 + 1/n)
    lower: float | None
    upper: float | None
    inside_spec: bool | None             # the interval lies within [LSL, USL]
    reason_code: str | None              # why inside_spec is null: ONE_SIDED_SPEC | SPEC_LIMITS_MISSING | INVALID_SPEC_LIMITS | QUANTILE_UNDEFINED
    normality_warning: bool              # Shapiro-Wilk p < 0.05
    stability_gate: str | None           # 'stable' | 'unstable' | 'unknown'
    label: Literal["single future observation"] = "single future observation"   # one next reading, not a share of product
    stability_result: dict | None = None  # {stability, stability_ok, n_signals, signal_ids, capability_flag}: unless 'stable' this band is not a forecast


class RunPointOut(BaseModel):
    measurement_id: int
    t: UtcDatetime
    value: float
    side: Literal[-1, 0, 1]           # +1 above the median, -1 below, 0 on it (omitted from run counting)


class RunChartOut(BaseModel):
    points: list[RunPointOut]
    median: float
    n_above: int
    n_below: int
    n_on_median: int
    runs: int
    expected_runs: float
    longest_run: int
    z: float | None
    p_value: float | None             # two-sided; exact when n1, n2 <= 20
    p_method: Literal["exact", "normal"] | None
    verdict: Literal["random", "too_few_runs", "too_many_runs"] | None
    verdict_reason: str | None        # why verdict is null, e.g. 'too few readings to judge'
    verdict_reason_code: Literal["ALL_EQUAL", "ONE_SIDED", "TOO_FEW_READINGS", "TEST_UNDEFINED"] | None = None


class PreControlPointOut(BaseModel):
    measurement_id: int
    t: UtcDatetime
    value: float
    colour: Literal["green", "yellow", "red"]
    side: Literal["low", "high"] | None     # for yellow and red readings


class PreControlDecisionOut(BaseModel):
    subgroup_id: int                        # 1-based number of the decision
    t: UtcDatetime                          # time of the reading the decision is made at
    decision: Literal["continue", "adjust", "stop_variation", "stop_red", "qualifying", "qualified"]


class PreControlOut(BaseModel):
    lsl: float | None
    usl: float | None
    pc_low: float | None
    pc_high: float | None
    one_sided: bool
    label: str = "not a control chart"      # pre-control judges readings against the specification: it has no statistical control limits
    points: list[PreControlPointOut]
    decisions: list[PreControlDecisionOut]
    n_logged: int | None = None             # POST .../pre-control/log only: decisions written to the pre-control decision log
