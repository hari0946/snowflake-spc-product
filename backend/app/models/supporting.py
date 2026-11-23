from typing import Any, Literal

from pydantic import BaseModel, Field

from app.models.multivariate import WindowIn
from app.models.schemas import UtcDatetime


class OcIn(BaseModel):
    n: int = Field(ge=1)
    c: int = Field(ge=0)
    lot_size: int | None = Field(default=None, ge=1)
    p_max: float | None = Field(default=None, gt=0, le=1)
    hypergeometric: bool | None = None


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
    p: float | None = Field(default=None, ge=0, le=1)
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
    curve: list[AoqPointOut]
    note: str


class VarDecideIn(BaseModel):
    values: list[float] | None = None
    param_id: int | None = None
    window: WindowIn | None = None
    k: float = Field(gt=0)
    n: int | None = Field(default=None, ge=2, description="the plan's sample size; the sample must match")
    lsl: float | None = None
    usl: float | None = None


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


class SprtEvalIn(BaseModel):
    design: SprtDesignIn
    results: list[int]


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


class WeibullFitIn(BaseModel):
    failures: list[float] = Field(min_length=1)
    suspensions: list[float] = []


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


class WeibullEvalIn(BaseModel):
    beta: float
    eta: float
    t: float = Field(ge=0)


class WeibullEvalOut(BaseModel):
    reliability: float
    unreliability: float
    hazard: float | None
    mttf: float
    b10: float
    b50: float
    note: str | None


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


class OeeRowIn(BaseModel):
    key: str | None = None
    planned_min: float
    run_min: float
    total_count: float = Field(ge=0)
    good_count: float = Field(ge=0)
    ideal_cycle_min: float = Field(ge=0)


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
    amount: float
    currency: str = "USD"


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


class RsmIn(BaseModel):
    x: list[list[float]] = Field(min_length=3)
    y: list[float] = Field(min_length=3)
    centre: list[float] | None = None
    half_range: list[float] | None = None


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


class SnEffectOut(BaseModel):
    factor: str
    level: float
    mean_sn: float | None


class SnOut(BaseModel):
    runs: list[SnRunOut]
    factor_effects: list[SnEffectOut]
    best_levels: dict[str, float]
