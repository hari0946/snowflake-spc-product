from typing import Any, Literal

from pydantic import BaseModel, Field

from app.models.multivariate import WindowIn
from app.models.schemas import UtcDatetime


class BinOut(BaseModel):
    lo: float
    hi: float
    count: int
    expected_overall: float | None = None
    expected_within: float | None = None


class CurveOut(BaseModel):
    x: list[float]
    y_overall: list[float]
    y_within: list[float] | None


class HistogramOut(BaseModel):
    n: int
    method: Literal["freedman_diaconis", "sturges", "manual"]
    bin_width: float
    origin: float
    bins: list[BinOut]
    lsl: float | None
    usl: float | None
    target: float | None
    mean: float
    sigma_overall: float | None
    sigma_within: float | None
    curve: CurveOut | None
    expected_outside_bins: float | None


class OutlierOut(BaseModel):
    measurement_id: int
    value: float
    far: bool


class BoxGroupOut(BaseModel):
    key: str
    n: int
    q1: float
    median: float
    q3: float
    iqr: float
    lower_fence: float | None
    upper_fence: float | None
    whisker_low: float
    whisker_high: float
    outliers: list[OutlierOut]
    n_outliers_total: int
    points_only: bool
    spread_too_small: bool


class BoxplotOut(BaseModel):
    groups: list[BoxGroupOut]


class NormalityTestOut(BaseModel):
    name: str
    statistic: float | None = None
    statistic_adjusted: float | None = None
    p_value: float | None = None
    critical_value: float | None = None
    critical_value_5pct: float | None = None
    components: dict[str, float | None] | None = None
    approximate: bool | None = None
    plotting_position: str | None = None
    reject: bool
    valid: bool
    note: str | None = None


class NormalityOverallOut(BaseModel):
    normality_ok: bool | None
    rule: str


class NormalityOut(BaseModel):
    n: int
    tests: list[NormalityTestOut]
    overall: NormalityOverallOut
    skewness: float
    excess_kurtosis: float


class PlotPointOut(BaseModel):
    q: float
    value: float


class ProbPlotOut(BaseModel):
    n: int
    plotting_position: Literal["filliben"]
    points: list[PlotPointOut]
    slope: float
    intercept: float
    r: float
    r_squared: float
    ad_statistic: float | None
    ad_p: float | None
    confidence_band: list[dict[str, float]] | None


class CandidateOut(BaseModel):
    dist: str
    k: int
    loglik: float | None
    aic: float | None
    aicc: float | None
    bic: float | None
    ad_p: float | None
    eligible: bool
    reason: str | None


class DistFitOut(BaseModel):
    n: int
    candidates: list[CandidateOut]
    selected: str | None
    selection_rule: str


class ModZPointOut(BaseModel):
    measurement_id: int
    measured_at: UtcDatetime
    value: float
    m: float
    flagged: bool


class ModZOut(BaseModel):
    n: int
    median: float
    mad: float
    scale_used: Literal["mad", "mean_ad"] | None
    points: list[ModZPointOut]
    n_flagged: int
    skewness: float
    reason_code: str | None = None


class LagOut(BaseModel):
    k: int
    r: float
    significant: bool


class LjungBoxOut(BaseModel):
    n: int
    h: int
    df: int
    q: float
    p_value: float
    reject: bool
    r: list[float]
    r1: float
    trend_detected: bool = False
    note: str | None = None


class AcfOut(BaseModel):
    n: int
    mean: float
    lags: list[LagOut]
    bound_95: float
    r1: float | None
    verdict: Literal["independent", "weak", "strong"] | None
    sampling_regular: bool
    trend_detected: bool
    ljung_box: LjungBoxOut | None
    note: str | None = None
    valid: bool = True
    reason_code: str | None = None


class RunsOut(BaseModel):
    n: int
    n_above: int
    n_below: int
    n_on_median: int
    runs: int | None
    expected_runs: float | None
    variance: float | None
    z: float | None
    p_value: float | None
    p_method: Literal["exact", "normal"] | None
    direction: Literal["too_few", "too_many", "as_expected"] | None
    reject: bool
    valid: bool
    reason_code: str | None = None


class TrendOut(BaseModel):
    n: int
    s: int
    var_s: float
    z: float
    p_value: float
    tau: float
    sen_slope_per_reading: float
    sen_slope_per_day: float | None
    direction: Literal["rising", "falling", "none"]
    tie_corrected: bool
    autocorrelation_corrected: bool
    p_method: str
    sampling_regular: bool = True
    sen_approximate: bool = False
    note: str | None = None


class KsIn(BaseModel):
    param_id: int
    window: WindowIn
    distribution: str = "normal"
    params: list[float]
    params_source: Literal["fixed", "estimated_from_same_data"] = "fixed"


class KsOut(BaseModel):
    d: float
    p_value: float | None
    n: int
    valid: bool
    note: str | None


class ChiSquareIn(BaseModel):
    observed: list[int] = Field(min_length=2)
    expected: list[float] | None = None
    expected_proportions: list[float] | None = None
    n_estimated_params: int = Field(default=0, ge=0)
    labels: list[str] | None = None


class ChiCellOut(BaseModel):
    label: str
    observed: int
    expected: float
    contribution: float


class ChiSquareOut(BaseModel):
    chi2: float
    df: int
    p_value: float
    valid: bool
    min_expected: float
    note: str | None
    cells: list[ChiCellOut]


class OutlierIn(BaseModel):
    param_id: int
    window: WindowIn
    alpha: float = Field(default=0.05, gt=0, lt=1)
    sides: Literal["two", "upper", "lower"] = "two"


class SuspectOut(BaseModel):
    measurement_id: int
    value: float
    measured_at: UtcDatetime


class GrubbsOut(BaseModel):
    n: int
    mean: float
    s: float
    g: float | None
    g_critical: float | None
    p_value: float | None
    suspect: SuspectOut | None
    is_outlier: bool
    valid: bool
    note: str | None
    sides: Literal["two", "upper", "lower"] = "two"
    reason_code: str | None = None


class DixonIn(BaseModel):
    values: list[float] | None = None
    param_id: int | None = None
    window: WindowIn | None = None
    alpha: float = 0.05


class DixonOut(BaseModel):
    n: int
    ratio_type: Literal["r10", "r11", "r21", "r22"]
    q_high: float | None
    q_low: float | None
    q: float | None
    q_critical: float
    suspect_value: float | None
    side: Literal["high", "low"] | None
    is_outlier: bool
    valid: bool
    note: str | None
