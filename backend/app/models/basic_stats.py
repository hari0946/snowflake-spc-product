# Import Literal, which limits a setting to a short list of allowed words.
from typing import Literal

# Import the base model class.
from pydantic import BaseModel

# Import the UTC datetime type used for times.
from app.models.schemas import UtcDatetime


# Define the answer of the mean.
class MeanOut(BaseModel):
    # The parameter id.
    param_id: int
    # The unit; empty when there is none.
    uom: str                              # empty string when the parameter has no unit
    # The number of readings.
    n: int
    # The mean; it can be empty.
    mean: float | None
    # The target; it can be empty.
    target: float | None
    # How far the mean is from the target; empty without a target.
    deviation_from_target: float | None   # round(mean - TARGET, 6); null when TARGET is null
    # A hint such as "single reading", or empty.
    hint: str | None                      # 'single reading' when n = 1, otherwise null


# Define the answer of the median.
class MedianOut(BaseModel):
    # The number of readings.
    n: int
    # The median; it can be empty.
    median: float | None
    # The mean; it can be empty.
    mean: float | None
    # The mean minus the median.
    mean_minus_median: float | None  # round(returned mean - returned median, 6)
    # Whether the median is the midpoint of two different readings.
    is_interpolated: bool = False    # True when an even-n median is the midpoint of two different readings


# Define the answer of the mode.
class ModeOut(BaseModel):
    # The number of readings.
    n: int
    # All tied values, smallest first.
    modes: list[float]                 # all tied values, ascending; [] when every value occurs once
    # How many times the mode occurs.
    mode_count: int                    # 0 when there is no mode
    # The share of readings that equal the mode.
    mode_share: float                  # mode_count / n; 0.0 when there is no mode
    # The number of different values.
    n_distinct: int
    # Whether there is more than one mode.
    is_multimodal: bool
    # The mode to show, which is the smallest tied value.
    display_mode: float | None         # smallest tied value (tie_rule); null when there is no mode
    # The tie rule used; always the smallest.
    tie_rule: Literal["smallest"]
    # Whether the list of modes was cut to 50.
    ties_truncated: bool = False       # True when more than 50 values tie and `modes` lists only the first 50
    # A hint such as "continuous data", or empty.
    hint: str | None                   # 'continuous data, mode not meaningful' when the parameter has no usable RESOLUTION


# Define one group in the range answer.
class RangeGroupOut(BaseModel):
    # The subgroup number; empty when all readings are one group.
    subgroup_id: int | None            # 1-based subgroup number in time order; null for by=all
    # The number of readings.
    n: int
    # The range of the group.
    range: float
    # The smallest value.
    min: float
    # The largest value.
    max: float
    # Whether the range is not recommended because the group has more than 10 readings.
    range_not_recommended: bool = False  # True when the subgroup has more than 10 readings: use S instead


# Define the range answer.
class RangeOut(BaseModel):
    # The groups.
    groups: list[RangeGroupOut]
    # Whether any group is above 10 readings.
    range_not_recommended: bool = False  # any subgroup above 10 readings
    # The recommended statistic, S, when the range is not recommended.
    recommended_statistic: Literal["S"] | None = None
    # How many subgroups with a single reading were left out.
    n_skipped: int                     # subgroups with a single reading, left out (0 for by=all)
    # A hint such as "resolution too coarse", or empty.
    hint: str | None                   # 'resolution too coarse' when more than 25 % of subgroup ranges are 0


# Define the variance answer.
class VarianceOut(BaseModel):
    # The number of readings.
    n: int
    # The degrees of freedom.
    df: int                            # degrees of freedom, n - 1
    # The variance; it can be empty.
    variance: float | None
    # A reason code when the variance overflowed.
    reason_code: Literal["OVERFLOW"] | None = None   # OVERFLOW: readings so large the squared deviations overflow
    # The unit squared; empty when there is no unit.
    uom_squared: str                   # e.g. 'mm\u00b2'; '' when the parameter has no unit


# Define the standard deviation answer.
class StdDevOut(BaseModel):
    # The number of readings.
    n: int
    # The standard deviation; it can be empty.
    s: float | None
    # Six times the standard deviation; it can be empty.
    six_s: float | None
    # The tolerance (upper minus lower limit); empty for one-sided limits.
    tolerance: float | None                           # USL - LSL; null for a one-sided or incomplete specification
    # The reason code when the tolerance is empty.
    tolerance_reason_code: str | None                 # ONE_SIDED_SPEC | SPEC_LIMITS_MISSING | INVALID_SPEC_LIMITS
    # Six times s divided by the tolerance; it can be empty.
    six_s_over_tolerance: float | None
    # The reason code when that ratio is empty.
    six_s_over_tolerance_reason_code: str | None
    # Whether the confidence is low because there are fewer than 30 readings.
    low_confidence: bool                              # n < 30
    # The unbiased standard deviation, shown only when asked for.
    unbiased: float | None = None                     # s / c4(n); present only with include_unbiased=true; the product's sigma is the plain s


# Define the answer of the population variance.
class PopVarOut(BaseModel):
    # The number of readings.
    n: int
    # The population variance (divisor N).
    variance_pop: float                          # divisor N
    # The population standard deviation.
    stddev_pop: float
    # The sample variance; empty for one reading.
    variance_sample: float | None                # s^2 (divisor N - 1); null for n = 1
    # The reason code when the sample variance is empty.
    variance_sample_reason_code: str | None      # N_TOO_SMALL when variance_sample is null
    # The basis; always population.
    basis: Literal["population"] = "population"  # always 'population' (divisor N)
    # A hint such as "single reading", or empty.
    hint: str | None = None                      # 'single reading' when N = 1


# Define the answer of the standard error of the mean.
class SemOut(BaseModel):
    # The number of readings.
    n: int
    # The standard deviation.
    s: float
    # The standard error of the mean.
    sem: float
    # The lag-1 autocorrelation; it can be empty.
    r1: float | None                       # lag-1 autocorrelation; null below 30 readings or with zero spread
    # The reason code when it is empty.
    r1_reason_code: str | None             # AUTOCORR_NOT_ASSESSED (n < 3) | N_TOO_SMALL | ZERO_VARIANCE when r1 is null
    # Whether readings look dependent, so the standard error assumes too much.
    independence_warning: bool             # |r1| above APP_CONFIG.AUTOCORR_R1_LIMIT (default 0.5): SEM assumes independent readings
    # A hint such as "zero spread", or empty.
    hint: str | None = None                # 'zero spread' when s = 0 (SEM is then exactly 0)


# Define the answer of the coefficient of variation.
class CvOut(BaseModel):
    # The number of readings.
    n: int
    # The mean.
    mean: float
    # The standard deviation.
    s: float
    # The coefficient of variation; it can be empty.
    cv: float | None                     # s / |mean|; null when undefined
    # The same as a percent; it can be empty.
    cv_pct: float | None                 # cv x 100
    # The reason code when it is empty.
    reason_code: Literal["MEAN_NEAR_ZERO", "NOT_RATIO_SCALE", "NON_POSITIVE_DATA"] | None
    # A hint such as "scale type unknown", or empty.
    hint: str | None = None              # 'scale type unknown' when the parameter has no unit


# Define the answer of the skewness.
class SkewOut(BaseModel):
    # The number of readings.
    n: int
    # The skewness; it can be empty.
    skewness: float | None                                              # adjusted Fisher-Pearson G1
    # The standard error of the skewness; it can be empty.
    std_error: float | None
    # The class: symmetric, moderate or strong.
    classification: Literal["symmetric", "moderate", "strong"] | None   # null when n < 30 or skewness is null
    # A hint such as "too few readings", or empty.
    hint: str | None                                                    # 'too few readings to judge shape' when n < 30
    # The reason code when the skewness is empty.
    reason_code: str | None                                             # ZERO_VARIANCE when skewness is null
    # The largest z value; one outlier can dominate the skewness.
    max_abs_z: float | None = None                                      # largest |z| beside G1: one outlier dominates the cubed term


# Define the answer of the kurtosis.
class KurtOut(BaseModel):
    # The number of readings.
    n: int
    # The excess kurtosis; it can be empty.
    excess_kurtosis: float | None                                  # G2 (Excel KURT / Minitab); normal data give 0
    # The class: light, normal or heavy.
    classification: Literal["light", "normal", "heavy"] | None     # only for n >= 30; heavy G2 > 1, light G2 < -1
    # The largest z value; an outlier can dominate the kurtosis.
    max_abs_z: float | None                                        # largest |z| beside G2: an outlier dominates the 4th power
    # The reason code when the kurtosis is empty.
    reason_code: str | None                                        # ZERO_VARIANCE | OVERFLOW when excess_kurtosis is null
    # A hint such as "too few readings", or empty.
    hint: str | None = None                                        # 'too few readings to judge shape' when n < 30


# Define one percentile value.
class PercentileValueOut(BaseModel):
    # The percentile.
    p: float
    # The value.
    value: float
    # Whether the percentile is close to the ends, so the value may be extrapolated.
    is_extrapolation_risk: bool        # p < 100/(n-1) or p > 100 - 100/(n-1)


# Define the percentile answer.
class PercentileOut(BaseModel):
    # The number of readings.
    n: int
    # The method used; linear type 7.
    method: Literal["linear_type7"]
    # The values, in the order asked for.
    values: list[PercentileValueOut]   # same order as the requested p values


# Define the quartile answer.
class QuartileOut(BaseModel):
    # The number of readings.
    n: int
    # The first quartile.
    q1: float
    # The median.
    median: float                       # 50th percentile, type 7
    # The third quartile.
    q3: float
    # The interquartile range.
    iqr: float                          # Q3 - Q1, >= 0
    # A robust sigma from the IQR; empty when the IQR is zero.
    robust_sigma_iqr: float | None      # IQR / 1.349 (normal data only); null when the IQR is 0
    # The method used; linear type 7.
    method: Literal["linear_type7"]
    # Whether the IQR is zero.
    iqr_zero: bool = False              # True when Q3 = Q1: fences and bin width fall back, they never divide by the IQR
    # The reason code when the robust sigma is empty.
    robust_sigma_reason_code: Literal["IQR_ZERO"] | None = None


# Define the answer of the median absolute deviation.
class MadOut(BaseModel):
    # The number of readings.
    n: int
    # The median.
    median: float
    # The median absolute deviation.
    mad: float                          # median(|x_i - median|)
    # The robust sigma, 1.4826 times the MAD.
    robust_sigma: float                 # 1.4826 x MAD
    # The sample standard deviation, for comparison.
    s: float                            # sample standard deviation, for comparison
    # The ratio of s to the robust sigma; empty when the MAD is zero.
    ratio_s_to_robust: float | None     # s / robust_sigma; null when MAD = 0
    # The reason code when the ratio is empty.
    reason_code: Literal["MAD_ZERO"] | None = None   # MAD_ZERO when the ratio is null (outlier tests use the mean-AD form)


# Define one point of the z-score answer.
class ZPointOut(BaseModel):
    # The reading id.
    measurement_id: int
    # The time of the reading.
    measured_at: UtcDatetime
    # The value.
    value: float
    # The z-score; it can be empty.
    z: float | None


# Define the z-score answer.
class ZOut(BaseModel):
    # The mode: baseline or descriptive.
    mode: str                         # 'baseline' | 'descriptive'
    # The mean used.
    mean: float                       # baseline: CL of the frozen limit row; descriptive: mean of the window
    # The sigma used.
    sigma: float                      # baseline: SIGMA of the frozen limit row; descriptive: s of the window
    # The points.
    points: list[ZPointOut]
    # The reason code when sigma is zero.
    reason_code: str | None           # ZERO_VARIANCE when sigma = 0 (every z is null)
    # A hint, empty unless given.
    hint: str | None = None           # 'not valid for outlier testing' in descriptive mode


# Define one point of the moving range answer.
class MrPointOut(BaseModel):
    # The reading id.
    measurement_id: int
    # The time of the reading.
    measured_at: UtcDatetime
    # The moving range; empty for the first reading.
    mr: float | None                  # |x_i - x_(i-1)|; null for the first reading


# Define the moving range answer.
class MrOut(BaseModel):
    # The number of readings.
    n: int
    # The number of moving ranges.
    n_mr: int                         # n - 1
    # The average moving range.
    mr_bar: float
    # The sigma estimated from the moving range.
    sigma_mr: float                   # MR_bar / d2(2)
    # The points, in time order.
    points: list[MrPointOut]          # one per reading, time order
    # A hint such as "resolution too coarse", or empty.
    hint: str | None                  # 'resolution too coarse' when more than half the MRs are 0
    # The number of pairs split by a changeover event.
    n_gaps: int = 0                   # pairs of readings split by a changeover / tool change event (no MR across them)


# Define the pooled standard deviation answer.
class PooledOut(BaseModel):
    # The number of subgroups used.
    k: int                            # subgroups used (n_i >= 2)
    # The degrees of freedom.
    df: int                           # nu = sum (n_i - 1)
    # The pooled standard deviation.
    s_pooled: float
    # The c4 constant.
    c4: float                         # c4(nu + 1)
    # The unbiased sigma.
    sigma_unbiased: float             # s_pooled / c4
    # The number of subgroups skipped.
    n_subgroups_skipped: int          # subgroups with a single reading
    # The reason code when every subgroup has zero variance.
    reason_code: Literal["ZERO_VARIANCE"] | None = None   # every subgroup variance is 0: s_pooled = sigma = 0


# Define the grand mean answer.
class GrandMeanOut(BaseModel):
    # The number of subgroups.
    k: int                                   # subgroups (size-1 subgroups included)
    # The total number of readings.
    n_total: int
    # The grand mean, weighted by subgroup size.
    grand_mean: float                        # sum n_i x_bar_i / sum n_i
    # The plain mean of the subgroup means.
    unweighted_mean_of_means: float          # mean of the subgroup means, for contrast
    # The number of subgroups dropped for a bad mean.
    n_subgroups_dropped: int = 0             # subgroups dropped for a NaN / Inf mean


# Define the answer of the confidence interval of the mean.
class MeanCiOut(BaseModel):
    # The number of readings.
    n: int
    # The degrees of freedom.
    df: int                              # n - 1
    # The mean.
    mean: float
    # The standard deviation.
    s: float
    # The t value; it can be empty.
    t_crit: float | None                 # t(1 - alpha/2; n - 1); null with reason_code QUANTILE_UNDEFINED
    # The half width of the interval.
    half_width: float | None
    # The lower end.
    lower: float | None
    # The upper end.
    upper: float | None
    # The target of the parameter.
    target: float | None                 # the parameter's TARGET
    # Whether the target is inside the interval.
    target_inside: bool | None           # lower <= target <= upper; null without a target
    # Whether readings look dependent.
    independence_warning: bool           # |r1| above APP_CONFIG.AUTOCORR_R1_LIMIT; the interval value is never changed
    # A note, empty unless given.
    note: str | None = None              # 'zero spread: the interval has zero width' when s = 0
    # The reason code when the quantile is undefined.
    reason_code: Literal["QUANTILE_UNDEFINED"] | None = None


# Define the answer of the confidence interval of sigma.
class SigmaCiOut(BaseModel):
    # The number of readings.
    n: int
    # The degrees of freedom.
    df: int                             # n - 1
    # The standard deviation.
    s: float
    # The upper chi-square value.
    chi2_upper: float | None            # chi2(1 - alpha/2; n - 1)
    # The lower chi-square value.
    chi2_lower: float | None            # chi2(alpha/2; n - 1)
    # The lower end.
    lower: float | None
    # The upper end.
    upper: float | None                 # null with QUANTILE_UNDEFINED when the quantile is 0 / not finite (no infinity is returned)
    # The ratio of the upper to the lower end.
    upper_over_lower: float | None      # null when lower = 0 (s = 0)
    # Whether normality is doubtful.
    normality_warning: bool             # Shapiro-Wilk p < 0.05
    # The reason code when a value is empty.
    reason_code: Literal["ZERO_VARIANCE", "QUANTILE_UNDEFINED"] | None
    # A note, empty unless given.
    note: str | None = None             # 'zero variance: the interval is [0, 0]' when s = 0


# Define the answer of the tolerance interval.
class TolOut(BaseModel):
    # The number of readings.
    n: int
    # The mean.
    mean: float
    # The standard deviation.
    s: float
    # The factor used; empty for the distribution-free interval.
    k: float | None                           # the factor used for lower and upper; null for the distribution-free interval
    # The method used for the factor.
    k_method: str                             # 'howe' | 'exact_iso16269_6' | 'one_sided_noncentral_t' | 'distribution_free'
    # Howe's factor, always given.
    k_howe: float                             # Howe's factor is always returned
    # The exact factor; empty when the calculation failed.
    k_exact: float | None                     # null when the exact integration failed (method_fallback true)
    # The lower end.
    lower: float | None                       # one-sided specification: only the side that has a limit
    # The upper end.
    upper: float | None
    # The lower specification limit.
    lsl: float | None
    # The upper specification limit.
    usl: float | None
    # Whether the interval is inside the specification.
    inside_spec: bool | None                  # lower >= LSL and upper <= USL
    # The reason code when that is empty.
    reason_code: str | None                   # why inside_spec is null: ONE_SIDED_SPEC | SPEC_LIMITS_MISSING | INVALID_SPEC_LIMITS
    # Whether normality is doubtful.
    normality_warning: bool                   # Shapiro-Wilk p < 0.05
    # Whether the distribution-free interval is possible.
    distribution_free_available: bool         # non-normal data and n large enough for the distribution-free interval
    # Whether Howe's value was used because the exact factor failed.
    method_fallback: bool = False             # the exact factor failed or timed out: Howe's value was used
    # The number of readings needed for the distribution-free interval.
    distribution_free_min_n: int | None = None   # n needed for the distribution-free interval at this coverage and confidence


# Define the answer of the prediction interval.
class PredOut(BaseModel):
    # The number of readings.
    n: int
    # The degrees of freedom.
    df: int                              # n - 1
    # The mean.
    mean: float
    # The standard deviation.
    s: float
    # The t value; it can be empty.
    t_crit: float | None                 # t(1 - alpha/2; n - 1); null with reason_code QUANTILE_UNDEFINED
    # The half width of the interval.
    half_width: float | None             # t_crit * s * sqrt(1 + 1/n)
    # The lower end.
    lower: float | None
    # The upper end.
    upper: float | None
    # Whether the interval is inside the specification.
    inside_spec: bool | None             # the interval lies within [LSL, USL]
    # The reason code when that is empty.
    reason_code: str | None              # why inside_spec is null: ONE_SIDED_SPEC | SPEC_LIMITS_MISSING | INVALID_SPEC_LIMITS | QUANTILE_UNDEFINED
    # Whether normality is doubtful.
    normality_warning: bool              # Shapiro-Wilk p < 0.05
    # The stability gate: stable, unstable or unknown.
    stability_gate: str | None           # 'stable' | 'unstable' | 'unknown'
    # A label saying this is for one future reading, not a share of product.
    label: Literal["single future observation"] = "single future observation"   # one next reading, not a share of product
    # The stability result; unless it is stable, the band is not a forecast.
    stability_result: dict | None = None  # {stability, stability_ok, n_signals, signal_ids, capability_flag}: unless 'stable' this band is not a forecast


# Define one point of the run chart.
class RunPointOut(BaseModel):
    # The reading id.
    measurement_id: int
    # The time of the reading.
    t: UtcDatetime
    # The value.
    value: float
    # The side: above, below or on the median.
    side: Literal[-1, 0, 1]           # +1 above the median, -1 below, 0 on it (omitted from run counting)


# Define the run chart answer.
class RunChartOut(BaseModel):
    # The points.
    points: list[RunPointOut]
    # The median.
    median: float
    # How many are above the median.
    n_above: int
    # How many are below the median.
    n_below: int
    # How many are on the median.
    n_on_median: int
    # The number of runs.
    runs: int
    # The expected number of runs.
    expected_runs: float
    # The longest run.
    longest_run: int
    # The z value; it can be empty.
    z: float | None
    # The p value; it can be empty.
    p_value: float | None             # two-sided; exact when n1, n2 <= 20
    # The method used for the p value.
    p_method: Literal["exact", "normal"] | None
    # The verdict: random, too few runs or too many runs.
    verdict: Literal["random", "too_few_runs", "too_many_runs"] | None
    # Why the verdict is empty, if it is.
    verdict_reason: str | None        # why verdict is null, e.g. 'too few readings to judge'
    # The reason code when the verdict is empty.
    verdict_reason_code: Literal["ALL_EQUAL", "ONE_SIDED", "TOO_FEW_READINGS", "TEST_UNDEFINED"] | None = None


# Define one point of the pre-control chart.
class PreControlPointOut(BaseModel):
    # The reading id.
    measurement_id: int
    # The time of the reading.
    t: UtcDatetime
    # The value.
    value: float
    # The colour: green, yellow or red.
    colour: Literal["green", "yellow", "red"]
    # The side for yellow and red readings.
    side: Literal["low", "high"] | None     # for yellow and red readings


# Define one decision of the pre-control chart.
class PreControlDecisionOut(BaseModel):
    # The number of the decision.
    subgroup_id: int                        # 1-based number of the decision
    # The time of the reading the decision is made at.
    t: UtcDatetime                          # time of the reading the decision is made at
    # The decision: continue, adjust, stop or a qualifying step.
    decision: Literal["continue", "adjust", "stop_variation", "stop_red", "qualifying", "qualified"]


# Define the pre-control answer.
class PreControlOut(BaseModel):
    # The lower specification limit.
    lsl: float | None
    # The upper specification limit.
    usl: float | None
    # The lower pre-control line.
    pc_low: float | None
    # The upper pre-control line.
    pc_high: float | None
    # Whether only one side has a limit.
    one_sided: bool
    # A label saying this is not a control chart.
    label: str = "not a control chart"      # pre-control judges readings against the specification: it has no statistical control limits
    # The points.
    points: list[PreControlPointOut]
    # The decisions.
    decisions: list[PreControlDecisionOut]
    # How many decisions were written to the log.
    n_logged: int | None = None             # POST .../pre-control/log only: decisions written to the pre-control decision log
