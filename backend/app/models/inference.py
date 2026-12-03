from typing import Any, Literal

from pydantic import BaseModel, Field

from app.models.multivariate import WindowIn

Alt = Literal["two-sided", "greater", "less"]
GroupBy = Literal["machine", "product", "subgroup", "day"]


class GroupDef(BaseModel):
    window: WindowIn
    machine_id: str | None = Field(default=None, min_length=1)
    product_id: str | None = Field(default=None, min_length=1)


class OneSampleIn(BaseModel):
    param_id: int
    window: WindowIn
    mu0: float | None = Field(default=None, allow_inf_nan=False)
    alternative: Alt = "two-sided"
    alpha: float = Field(default=0.05, gt=0, lt=1)


class TTestOut(BaseModel):
    n: int
    df: float
    mean: float
    s: float
    mu0: float
    t: float | None
    p_value: float | None
    ci_lower: float | None
    ci_upper: float | None
    effect_size_d: float | None
    reject: bool | None
    note: str | None
    warnings: list[str]


class TwoSampleIn(BaseModel):
    param_id: int
    group_a: GroupDef
    group_b: GroupDef
    equal_var: bool = False
    alternative: Alt = "two-sided"
    alpha: float = Field(default=0.05, gt=0, lt=1)


class WelchSubOut(BaseModel):
    t: float | None
    df: float
    p_value: float | None
    ci_lower: float | None
    ci_upper: float | None
    reject: bool | None


class TwoSampleOut(BaseModel):
    method: Literal["pooled", "welch"]
    n1: int
    n2: int
    mean1: float
    mean2: float
    s1: float
    s2: float
    s_pooled: float | None
    diff: float
    t: float | None
    df: float
    p_value: float | None
    ci_lower: float | None
    ci_upper: float | None
    levene_p: float | None
    reject: bool | None
    warnings: list[str]
    welch_promoted: bool = False
    welch: WelchSubOut | None = None


class PairIn(BaseModel):
    a_measurement_id: int
    b_measurement_id: int


class PairedIn(BaseModel):
    param_id: int
    condition_a: GroupDef
    condition_b: GroupDef
    pairs: list[PairIn] | None = Field(default=None, description="explicit MEASUREMENT_ID pairs; without it both conditions must have the same number of readings")
    alternative: Alt = "two-sided"
    alpha: float = Field(default=0.05, gt=0, lt=1)


class PairedOut(BaseModel):
    n_pairs: int
    n_unmatched_a: int
    n_unmatched_b: int
    mean_diff: float
    s_diff: float
    t: float | None
    df: int
    p_value: float | None
    ci_lower: float | None
    ci_upper: float | None
    direction: Literal["a_minus_b"]
    reject: bool | None
    note: str | None
    n_pairs_dropped: int = 0
    pairing: Literal["explicit", "position"] = "position"
    warnings: list[str] = []


class VarianceTestIn(BaseModel):
    param_id: int
    group_a: GroupDef
    group_b: GroupDef
    alpha: float = Field(default=0.05, gt=0, lt=1)


class FTestOut(BaseModel):
    n1: int
    n2: int
    var1: float
    var2: float
    f: float | None
    df1: int
    df2: int
    p_value: float | None
    ratio_ci_lower: float | None
    ratio_ci_upper: float | None
    reject: bool | None
    levene_p: float | None
    normality_warning: bool
    note: str | None
    highlight_levene: bool = False
    gate_note: str | None = None


class GroupedIn(BaseModel):
    param_id: int
    group_by: GroupBy = "machine"
    window: WindowIn
    machine_id: str | None = Field(default=None, min_length=1)
    product_id: str | None = Field(default=None, min_length=1)
    alpha: float = Field(default=0.05, gt=0, lt=1)


class LeveneGroupOut(BaseModel):
    key: str
    n: int
    median: float
    s: float
    mean_abs_dev: float


class LeveneOut(BaseModel):
    k: int
    n_total: int
    groups: list[LeveneGroupOut]
    excluded: list[str]
    w: float | None
    df1: int
    df2: int
    p_value: float | None
    reject: bool | None
    note: str | None


class BartlettGroupOut(BaseModel):
    key: str
    n: int
    variance: float


class BartlettOut(BaseModel):
    k: int
    n_total: int
    groups: list[BartlettGroupOut]
    excluded: list[str]
    pooled_variance: float | None
    chi2: float | None
    correction_c: float | None
    df: int
    p_value: float | None
    reject: bool | None
    valid: bool
    reason: str | None
    normality_warning: bool


class AnovaGroupOut(BaseModel):
    key: str
    n: int
    mean: float
    s: float | None


class WelchOut(BaseModel):
    f: float
    df1: int
    df2: float
    p_value: float


class AnovaOut(BaseModel):
    k: int
    n_total: int
    groups: list[AnovaGroupOut]
    ssb: float
    ssw: float
    df_between: int
    df_within: int
    msb: float
    msw: float
    f: float | None
    p_value: float | None
    eta_squared: float | None
    levene_p: float | None
    welch: WelchOut | None
    welch_promoted: bool
    reject: bool | None
    warnings: list[str]


class TukeyPairOut(BaseModel):
    a: str
    b: str
    diff: float
    q: float
    p_adjusted: float
    ci_lower: float
    ci_upper: float
    significant: bool


class TukeyGroupingOut(BaseModel):
    key: str
    letters: str


class TukeyOut(BaseModel):
    k: int
    df_error: int
    mse: float
    q_critical: float | None
    pairs: list[TukeyPairOut]
    groupings: list[TukeyGroupingOut]
    n_comparisons: int
    valid: bool
    games_howell_suggested: bool = False
    max_groups: int = 50
    note: str | None = None


class KruskalGroupOut(BaseModel):
    key: str
    n: int
    median: float
    mean_rank: float


class DunnPairOut(BaseModel):
    a: str
    b: str
    z: float
    p: float
    p_adjusted: float


class DunnOut(BaseModel):
    adjustment: Literal["bonferroni", "holm"]
    pairs: list[DunnPairOut]


class KruskalOut(BaseModel):
    k: int
    n_total: int
    groups: list[KruskalGroupOut]
    h: float | None
    h_tie_corrected: float | None
    tie_correction: float
    df: int
    p_value: float | None
    p_method: Literal["chi2", "permutation"] | None
    seed: int | None = None
    reject: bool | None
    permutations_run: int | None = None
    time_capped: bool = False
    follow_up: Literal["dunn"] = "dunn"
    dunn: DunnOut | None = None


class MannWhitneyIn(BaseModel):
    param_id: int
    group_a: GroupDef
    group_b: GroupDef
    alternative: Alt = "two-sided"
    alpha: float = Field(default=0.05, gt=0, lt=1)


class MannWhitneyOut(BaseModel):
    n1: int
    n2: int
    rank_sum_1: float
    u1: float
    u2: float
    z: float | None
    p_value: float | None
    p_method: Literal["exact", "normal_cc", "permutation"] | None
    prob_superiority: float
    median_1: float
    median_2: float
    reject: bool | None
    interpretation: str | None = None
    spreads: str | None = None


class InspGroup(BaseModel):
    param_id: int | None = None
    window: WindowIn | None = None
    defectives: int | None = Field(default=None, ge=0)
    n: int | None = Field(default=None, ge=0)


class ProportionIn(BaseModel):
    mode: Literal["one", "two"]
    group_a: InspGroup
    group_b: InspGroup | None = None
    p0: float | None = None
    alternative: Alt = "two-sided"
    alpha: float = Field(default=0.05, gt=0, lt=1)


class ProportionOut(BaseModel):
    mode: str
    d1: int
    n1: int
    p1: float
    d2: int | None
    n2: int | None
    p2: float | None
    p_pooled: float | None
    z: float | None
    p_value: float | None
    method: Literal["z", "exact_binomial", "fisher"]
    warnings: list[str] = []
    dispersion_verdict: str | None = None
    diff: float
    diff_ci_lower: float
    diff_ci_upper: float
    reject: bool | None
    note: str | None


class IndependenceIn(BaseModel):
    table: list[list[int]] = Field(min_length=2)
    yates: bool = False
    alpha: float = Field(default=0.05, gt=0, lt=1)


class IndepCellOut(BaseModel):
    row: int
    col: int
    observed: float
    expected: float
    std_residual: float


class IndependenceOut(BaseModel):
    r: int
    c: int
    n: float
    chi2: float
    df: int
    p_value: float
    cramers_v: float
    method: str
    cells: list[IndepCellOut]
    valid: bool
    min_expected: float
    reject: bool
    dropped: dict[str, list[int]]
    note: str | None
    independence_note: str | None = None


class CorrelationIn(BaseModel):
    param_x: int
    param_y: int
    pairing: Literal["unit", "time"] = "time"
    time_tolerance_s: int | None = Field(default=None, ge=0)
    window: WindowIn
    method: Literal["pearson", "spearman"] = "pearson"
    alpha: float = Field(default=0.05, gt=0, lt=1)


class CorrelationOut(BaseModel):
    method: Literal["pearson", "spearman"]
    n_pairs: int
    n_unpaired: int
    r: float | None = None
    r_squared: float | None = None
    rho: float | None = None
    t: float | None
    df: int
    p_value: float | None
    p_method: str | None = None
    ci_lower: float | None = None
    ci_upper: float | None = None
    ties_x: int | None = None
    ties_y: int | None = None
    warnings: list[str]
    valid: bool = True
    reason_code: str | None = None
    spearman_rho: float | None = None
    high_leverage: bool = False


class MatrixCellOut(BaseModel):
    param_x: int
    param_y: int
    n_pairs: int
    r: float | None


class CorrelationMatrixOut(BaseModel):
    param_ids: list[int]
    cells: list[MatrixCellOut]


class SimpleRegIn(BaseModel):
    param_x: int
    param_y: int
    pairing: Literal["unit", "time"] = "time"
    time_tolerance_s: int | None = Field(default=None, ge=0)
    window: WindowIn
    predict_at: list[float] | None = None


class RegDiagOut(BaseModel):
    durbin_watson: float | None
    residual_normality_p: float | None
    max_leverage: float
    x_range: list[float]
    leverage_threshold: float | None = None
    high_leverage_points: list[int] = []


class PredictionOut(BaseModel):
    x0: float
    y_hat: float
    pi_lower: float | None
    pi_upper: float | None
    extrapolated: bool = False


class SimpleRegOut(BaseModel):
    n: int
    slope: float
    intercept: float
    r_squared: float | None
    s_e: float | None
    slope_se: float | None
    slope_t: float | None
    slope_p: float | None
    slope_ci: list[float | None]
    predictions: list[PredictionOut]
    diagnostics: RegDiagOut
    high_leverage: bool
    n_unpaired: int
    note: str | None = None
    attenuation_note: str | None = None


class MultipleRegIn(BaseModel):
    param_y: int
    params_x: list[int] = Field(min_length=1)
    vif_threshold: float = Field(default=5.0, gt=1, allow_inf_nan=False)
    pairing: Literal["unit", "time"] = "time"
    time_tolerance_s: int | None = Field(default=None, ge=0)
    window: WindowIn


class CoefOut(BaseModel):
    term: str
    estimate: float
    std_error: float
    t: float | None
    p_value: float | None
    vif: float | None


class MultipleRegOut(BaseModel):
    n: int
    p: int
    coefficients: list[CoefOut]
    r_squared: float | None
    adj_r_squared: float | None
    s_e: float
    f: float | None
    f_p_value: float | None
    condition_number: float
    collinearity_warning: bool
    vif_threshold: float = 5.0
    n_dropped: int
    caption: str = "Observational process data: coefficients are associations, not effects of a deliberate change"


class SampleSizeIn(BaseModel):
    design: Literal["two_sample", "one_sample", "paired"] = "two_sample"
    sigma: float = Field(allow_inf_nan=False)
    delta: float = Field(allow_inf_nan=False)
    alpha: float = Field(default=0.05, allow_inf_nan=False)
    power: float = Field(default=0.8, allow_inf_nan=False)


class SampleSizeOut(BaseModel):
    n_per_group_raw: float
    n_per_group_normal: int
    n_per_group_exact: int
    achieved_power: float
    total_n: int
    note: str | None


class PowerIn(BaseModel):
    design: Literal["two_sample", "one_sample", "paired"] = "two_sample"
    sigma: float = Field(allow_inf_nan=False)
    delta: float = Field(allow_inf_nan=False)
    alpha: float = Field(default=0.05, allow_inf_nan=False)
    n: int = Field(ge=2)


class PowerOut(BaseModel):
    power: float


class VarianceComponentsIn(BaseModel):
    param_id: int
    nesting: list[Literal["day", "subgroup", "machine"]] = Field(min_length=1, max_length=2)
    window: WindowIn


class VcComponentOut(BaseModel):
    source: str
    df: int
    mean_square: float | None
    variance: float
    std_dev: float
    pct_contribution: float
    clamped_at_zero: bool
    imprecise: bool


class VarianceComponentsOut(BaseModel):
    balanced: bool
    method: Literal["anova", "reml"]
    components: list[VcComponentOut]
    total_variance: float


class ParetoRowOut(BaseModel):
    category: str
    value: float
    pct: float
    cum_pct: float
    is_other: bool


class ParetoOut(BaseModel):
    total: float
    weight: str
    rows: list[ParetoRowOut]
    vital_few: list[str]
    empty: bool
    message: str | None = None
    other_larger_than_top: bool = False
    volume: float | None = None
    volume_missing: bool = False
    per_unit_rates: dict[str, float] | None = None
    volume_note: str | None = None
    refine_categories: bool = False
    suggestion: str | None = None
    warnings: list[str] = []
    other_share: float | None = None
    other_share_warning: bool = False
