from typing import Any, Literal

from pydantic import BaseModel, Field

from app.models.multivariate import WindowIn
from app.models.schemas import UtcDatetime


class OcIn(BaseModel):
    n: int = Field(ge=1)
    c: int = Field(ge=0)
    lot_size: int | None = Field(default=None, ge=1)
    p_max: float | None = Field(default=None, gt=0, le=1, allow_inf_nan=False)
    hypergeometric: bool | None = None
    points: int = Field(default=101, ge=2, le=2000, description="grid points of the curve (capped at 2 000)")


class OcPointOut(BaseModel):
    p: float
    pa: float


class OcOut(BaseModel):
    model: Literal["binomial", "hypergeometric"]
    curve: list[OcPointOut]
    p_at_95: float
    p_at_50: float
    p_at_10: float
    note: str | None


class AoqIn(BaseModel):
    lot_size: int = Field(ge=2)
    n: int = Field(ge=1)
    c: int = Field(ge=0)
    p: float | None = Field(default=None, ge=0, le=1, allow_inf_nan=False)
    policy: Literal["replace", "remove"] = "replace"
    rectifying: bool = True


class AoqPointOut(BaseModel):
    p: float
    pa: float
    aoq: float
    ati: float


class AoqOut(BaseModel):
    pa: float | None = None
    aoq: float | None = None
    ati: float | None = None
    aoql: float
    p_at_aoql: float
    aoql_method: Literal["optimiser", "grid"] = "optimiser"
    curve: list[AoqPointOut]
    note: str


class VarDecideIn(BaseModel):
    values: list[float] | None = None
    param_id: int | None = None
    window: WindowIn | None = None
    k: float | None = Field(default=None, gt=0, allow_inf_nan=False, description="acceptability constant; omit it when aql and code_letter select a stored plan")
    n: int | None = Field(default=None, ge=2, description="the plan's sample size; the sample must match")
    lsl: float | None = Field(default=None, allow_inf_nan=False)
    usl: float | None = Field(default=None, allow_inf_nan=False)
    aql: str | None = Field(default=None, max_length=20)
    code_letter: str | None = Field(default=None, max_length=5)
    side: Literal["upper", "lower", "both"] | None = Field(default=None, description="the limit side being tested; its limit must be given")


class VarDecideOut(BaseModel):
    n: int
    mean: float
    s: float
    q_upper: float | None
    q_lower: float | None
    k: float
    decision: Literal["accept", "reject"]
    limiting_side: Literal["upper", "lower"] | None
    normality_p: float | None
    warnings: list[str]
    plan_table_version: str | None = None


class VarDesignIn(BaseModel):
    p1: float = Field(gt=0, lt=1)
    alpha: float = Field(gt=0, lt=0.5)
    p2: float = Field(gt=0, lt=1)
    beta: float = Field(gt=0, lt=0.5)


class VarDesignOut(BaseModel):
    n: int
    n_raw: float
    k: float
    pa_at_p1: float
    pa_at_p2: float
    oc_curve: list[OcPointOut]


class SprtDesignIn(BaseModel):
    p0: float = Field(gt=0, lt=1)
    p1: float = Field(gt=0, lt=1)
    alpha: float = Field(gt=0, lt=0.5)
    beta: float = Field(gt=0, lt=0.5)
    truncation: int | None = Field(default=None, ge=1, description="maximum items; absent -> a multiple of the fixed-sample size from APP_CONFIG SPRT_TRUNCATION_MULTIPLE (3)")


class SprtDesignOut(BaseModel):
    p0: float
    p1: float
    alpha: float
    beta: float
    ln_a: float
    ln_b: float
    a: float
    b: float
    h1: float
    h2: float
    slope: float
    g_defective: float
    g_good: float
    min_items_to_accept: int
    min_defectives_to_reject: int
    asn_at_p0: float
    asn_at_p1: float
    n_fixed: float
    m_max: int
    truncation_source: Literal["request", "config"] = "config"


class SprtEvalIn(BaseModel):
    design: SprtDesignIn
    results: list[int] | None = Field(default=None, description="0/1 per item in inspection order; or give param_id and window to read the inspections")
    param_id: int | None = None
    window: WindowIn | None = None


class SprtPointOut(BaseModel):
    m: int
    d: int
    llr: float


class SprtEvalOut(BaseModel):
    m: int
    d: int
    llr: float
    state: Literal["continue", "accept", "reject"]
    decided_at_item: int | None
    path: list[SprtPointOut]
    ignored_after_decision: int
    truncated: bool
    source: Literal["request", "inspections"] = "request"
    ordered_by: str | None = None


class WeibullObsIn(BaseModel):
    time: float = Field(allow_inf_nan=False)
    status: Literal["failed", "suspended"]


class WeibullFitIn(BaseModel):
    failures: list[float] | None = None
    suspensions: list[float] = []
    observations: list[WeibullObsIn] | None = Field(default=None, description="times each paired with a status flag (failed or suspended); instead of failures / suspensions")


class McOut(BaseModel):
    beta: float
    eta: float


class WeibullFitOut(BaseModel):
    n_failures: int
    n_suspensions: int
    beta: float
    eta: float
    loglik: float
    beta_ci: list[float]
    eta_ci: list[float]
    method: str
    median_rank_regression: McOut | None
    reliability: float
    unreliability: float
    hazard: float | None
    mttf: float
    b10: float
    b50: float
    mttf_note: str | None = None
    plot_r2: float | None = None
    mixed_modes_suspected: bool = False
    advice: str | None = None
    note: str | None = None


class WeibullEvalIn(BaseModel):
    beta: float = Field(allow_inf_nan=False)
    eta: float = Field(allow_inf_nan=False)
    t: float = Field(ge=0, allow_inf_nan=False)


class WeibullEvalOut(BaseModel):
    reliability: float
    unreliability: float
    hazard: float | None
    mttf: float
    b10: float
    b50: float
    note: str | None
    mttf_note: str | None = None


class ReliabilityOut(BaseModel):
    scheduled_h: float
    planned_down_h: float
    unplanned_down_h: float
    operating_h: float
    failures: int
    micro_stops: int
    mtbf_h: float | None
    mtbf_lower_95_h: float | None
    mttr_h: float | None
    availability: float | None
    failure_rate_per_h: float | None
    open_event: bool
    n_events: int = 0
    n_merged: int = 0


class OeeRowIn(BaseModel):
    key: str | None = Field(default=None, max_length=50)
    planned_min: float = Field(allow_inf_nan=False)
    run_min: float = Field(allow_inf_nan=False)
    total_count: float = Field(ge=0, allow_inf_nan=False)
    good_count: float = Field(ge=0, allow_inf_nan=False)
    ideal_cycle_min: float | None = Field(default=None, allow_inf_nan=False, description="missing or zero -> 409 CYCLE_TIME_REQUIRED")
    count_from: UtcDatetime | None = None
    count_to: UtcDatetime | None = None
    stops_from: UtcDatetime | None = None
    stops_to: UtcDatetime | None = None


class OeeIn(BaseModel):
    rows: list[OeeRowIn] = Field(min_length=1)


class OeeRowOut(BaseModel):
    key: str
    planned_min: float
    run_min: float
    total_count: float
    good_count: float
    availability: float
    performance: float | None
    performance_uncapped: float | None
    quality: float | None
    oee: float
    performance_capped: bool


class OeeTotalsOut(BaseModel):
    planned_min: float
    run_min: float
    total_count: float
    good_count: float
    availability: float
    performance: float | None
    performance_uncapped: float | None
    quality: float | None
    oee: float
    performance_capped: bool


class OeeLossesOut(BaseModel):
    availability_min: float
    performance_min: float
    quality_min: float


class OeeOut(BaseModel):
    rows: list[OeeRowOut]
    totals: OeeTotalsOut
    losses: OeeLossesOut


class CopqEntryIn(BaseModel):
    period: str
    category: Literal["prevention", "appraisal", "internal_failure", "external_failure"]
    amount: float = Field(allow_inf_nan=False)
    currency: str = Field(default="USD", min_length=1, max_length=10)


class CopqIn(BaseModel):
    entries: list[CopqEntryIn]
    sales: dict[str, float] | None = None


class CopqRowOut(BaseModel):
    period: str
    prevention: float
    appraisal: float
    internal_failure: float
    external_failure: float
    copq: float
    coq: float
    copq_pct_sales: float | None
    coq_pct_sales: float | None
    not_recorded: list[str]


class CopqOut(BaseModel):
    rows: list[CopqRowOut]
    currency: str | None
    copq_definition: str
    empty: bool
    message: str | None = None


class FactorialIn(BaseModel):
    levels: list[list[int]] = Field(min_length=2)
    responses: list[list[float]] = Field(min_length=2)
    names: list[str] | None = None
    centre: list[float] | None = None
    alpha: float = Field(default=0.05, gt=0, lt=1)


class EffectOut(BaseModel):
    term: str
    effect: float
    coefficient: float
    std_error: float | None
    t: float | None
    p_value: float | None
    significant: bool
    method: Literal["replicate_t", "lenth"]


class CurvatureOut(BaseModel):
    curvature: float
    n_centre: int
    t: float | None
    p_value: float | None


class FactorialOut(BaseModel):
    n_runs: int
    replicates: int
    effects: list[EffectOut]
    aliases: dict[str, Any] | None
    grand_mean: float
    error_variance: float | None = None
    error_df: int | None = None
    pse: float | None = None
    lenth_df: float | None = None
    note: str | None = None
    curvature: CurvatureOut | None = None
    design: Literal["full", "fractional"] = "full"


class RsmIn(BaseModel):
    x: list[list[float]] = Field(min_length=3)
    y: list[float] = Field(min_length=3)
    centre: list[float] | None = None
    half_range: list[float] | None = Field(default=None, description="every value above 0")


class RsmCoefOut(BaseModel):
    term: str
    estimate: float
    std_error: float | None
    p_value: float | None


class RsmOut(BaseModel):
    coefficients: list[RsmCoefOut]
    r_squared: float | None
    adj_r_squared: float | None
    saturated: bool
    lack_of_fit_p: float | None
    stationary_point_coded: list[float] | None
    stationary_point_natural: list[float] | None
    predicted_at_stationary: float | None
    nature: Literal["maximum", "minimum", "saddle"] | None
    inside_region: bool | None
    extrapolation: bool | None = None
    eigenvalues: list[float]
    steepest_ascent: list[float] | None
    note: str | None
    recommendation: str = "Run confirmation experiments at the predicted optimum"


class SnIn(BaseModel):
    levels: list[list[float]] = Field(min_length=1)
    responses: list[list[float]] = Field(min_length=1)
    type: Literal["larger", "smaller", "nominal", "nominal_target"]
    target: float | None = None
    names: list[str] | None = None


class SnRunOut(BaseModel):
    run_no: int
    n: int
    mean: float
    s: float | None
    sn_db: float | None
    reason: str | None
    reason_code: str | None = None
    note: str | None = None


class SnEffectOut(BaseModel):
    factor: str
    level: float
    mean_sn: float | None


class SnOut(BaseModel):
    runs: list[SnRunOut]
    factor_effects: list[SnEffectOut]
    best_levels: dict[str, float]


class PlanIn(BaseModel):
    aql: float = Field(allow_inf_nan=False, description="acceptable quality level (fraction defective), strictly between 0 and 1")
    ltpd: float = Field(allow_inf_nan=False, description="lot tolerance percent defective (fraction), above the AQL")
    alpha: float = Field(default=0.05, allow_inf_nan=False)
    beta: float = Field(default=0.10, allow_inf_nan=False)
    lot_size: int | None = Field(default=None, ge=2)
    max_n: int = Field(default=2000, ge=2, le=100000)


class PlanOut(BaseModel):
    n: int
    c: int
    pa_at_aql: float
    pa_at_ltpd: float
    producer_risk: float
    consumer_risk: float
    model: Literal["binomial", "hypergeometric"]
    meets_conditions: bool
    max_n: int


class DesignIn(BaseModel):
    factor_names: list[str] = Field(min_length=2, max_length=20)
    replicates: int = Field(default=1, ge=1, le=20)
    centre_points: int = Field(default=0, ge=0, le=20)
    seed: int = Field(default=12345, ge=0, lt=2 ** 32)
    randomise: bool = True
    fraction: int | None = Field(default=None, description="fractional designs wait for their generators: any value is refused")
    param_id: int | None = Field(default=None, description="when given, the gauge status of the parameter is a precondition (409 when unacceptable)")


class DesignRunOut(BaseModel):
    run_no: int
    standard_order: int | None
    replicate: int | None
    is_centre: bool
    levels: dict[str, int]


class DesignOut(BaseModel):
    factors: list[str]
    n_runs: int
    replicates: int
    centre_points: int
    randomised: bool
    seed: int
    design: str
    runs: list[DesignRunOut]
    notes: list[str]
    warnings: list[str] = []
