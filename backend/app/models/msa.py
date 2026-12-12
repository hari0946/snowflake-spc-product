from app.models.schemas import UtcDatetime
from datetime import date
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, create_model

_GRR_F = ("ev av interaction grr pv tv pct_grr_tv pct_grr_tol pct_contribution spread_multiplier tolerance interaction_p reproducibility_operator "
          "r_bar xbar_diff r_p k1 k2 k3 pct_ev pct_av pct_pv").split()


class AnovaRowOut(BaseModel):
    source: str
    df: int
    ss: float
    ms: float
    f: float | None
    p_value: float | None


class RangeCellOut(BaseModel):
    part_no: int
    operator_index: int
    range: float


GrrOut = create_model(
    "GrrOut", method=(Literal["anova", "xbar_r"], ...), p=(int | None, None), o=(int | None, None), r=(int, ...), n=(int | None, None), k=(int | None, None),
    pooled=(bool | None, None), ndc=(int | None, None), verdict=(Literal["acceptable", "conditional", "unacceptable"] | None, None),
    verdict_basis=(Literal["tv", "tolerance"], "tv"), tolerance_one_sided=(bool, False), tolerance_reason=(str | None, None), pv_zero=(bool, False), k_constants_version=(str | None, None), process_variation_judgement=(Literal["available", "unable"] | None, None),
    clamped_components=(list[str], []), av_clamped=(bool | None, None), provisional=(bool | None, None), note=(str | None, None),
    anova=(list[AnovaRowOut] | None, None), range_out_of_control=(list[RangeCellOut] | None, None),
    **{f: (float | None, None) for f in _GRR_F}, __doc__="Gauge R&R result (ANOVA or average-and-range).")


class BiasOut(BaseModel):
    n: int
    reference: float
    mean: float
    bias: float
    s: float
    df: int
    t: float | None
    p_value: float | None
    ci_lower: float
    ci_upper: float
    pct_bias_tolerance: float | None
    significant: bool
    low_n: bool
    note: str | None
    reference_uncertainty: float | None = None
    conclusion_limited: bool = False


class ByRefOut(BaseModel):
    reference: float
    n: int
    mean_bias: float
    pct_bias: float


class BandOut(BaseModel):
    x: float
    lo: float
    hi: float


class LinearityOut(BaseModel):
    g: int
    n_total: int
    slope: float
    intercept: float
    r_squared: float | None
    slope_p: float | None
    intercept_p: float | None
    linearity: float
    pct_linearity: float
    basis: Literal["process_variation", "tolerance"]
    by_reference: list[ByRefOut]
    band: list[BandOut]
    acceptable: bool
    averages_only: bool
    note: str | None
    few_references: bool = False
    low_n: bool = False


class Type1Out(BaseModel):
    model_config = ConfigDict(populate_by_name=True)
    n: int
    reference: float
    tolerance: float
    mean: float
    s: float
    bias: float
    cg: float | None
    cgk: float | None
    k_pct: float
    l_sigma: float
    bias_t: float | None
    bias_p: float | None
    resolution_pct_tol: float | None
    pass_: bool = Field(alias="pass")
    low_n: bool
    note: str | None


class VsStdOut(BaseModel):
    kappa: float | None
    ci: list[float] | None
    effectiveness: float
    miss_rate: float | None
    false_alarm_rate: float | None
    note: str | None


class WithinOut(BaseModel):
    kappa: float | None
    pct_agreement: float


class AppraiserOut(BaseModel):
    id: str
    vs_standard: VsStdOut | None
    within: WithinOut | None


class BetweenOut(BaseModel):
    fleiss_kappa: float | None
    ci: list[float] | None
    note: str | None = None


class AgreementOut(BaseModel):
    n_parts: int
    appraisers: list[AppraiserOut]
    between: BetweenOut | None
    verdict: Literal["good", "marginal", "poor"] | None
    few_parts: bool
    weights: str | None = None


class UncSourceIn(BaseModel):
    source: str
    type: Literal["A", "B"]
    value: float
    distribution: Literal["standard", "rectangular", "triangular", "normal"] | None = None
    sensitivity: float = Field(default=1.0, allow_inf_nan=False)
    n: int | None = None
    k: float | None = Field(default=None, allow_inf_nan=False)
    df: float | None = Field(default=None, allow_inf_nan=False)
    correlated: bool = False
    includes_repeatability: bool = False


class UncertaintyIn(BaseModel):
    sources: list[UncSourceIn] = Field(min_length=1)
    tolerance: float | None = Field(default=None, gt=0, allow_inf_nan=False)
    coverage_factor: float | None = Field(default=None, allow_inf_nan=False, description="k; at least 1 (default 2, or t for few degrees of freedom)")


class UncSourceOut(BaseModel):
    source: str
    type: str
    value: float
    distribution: str
    divisor: float
    sensitivity: float
    standard_uncertainty: float
    contribution_pct: float


class UncertaintyOut(BaseModel):
    sources: list[UncSourceOut]
    u_combined: float
    nu_eff: float | None
    k: float
    u_expanded: float
    pct_of_tolerance: float | None
    warnings: list[str] = []
    correlated_sources: list[str] = []


class StabPointOut(BaseModel):
    index: int
    value: float
    mr: float | None
    signals: list[str]


class StabLimitsOut(BaseModel):
    cl: float
    ucl: float
    lcl: float
    sigma: float
    mr_bar: float
    mr_ucl: float
    is_trial: bool


class DriftOut(BaseModel):
    mann_kendall_p: float | None
    sen_slope_per_day: float | None
    sen_slope_per_reading: float | None
    s: int | None


class StabilityOut(BaseModel):
    points: list[StabPointOut]
    limits: StabLimitsOut
    reference: float | None
    bias_estimate: float | None
    drift: DriftOut
    status: Literal["stable", "drifting", "signal"]
    can_freeze: bool


class ReadingsStabilityOut(StabilityOut):
    """The stability of the readings of a parameter, treated as repeated readings of one master: the stability answer plus the time of each reading."""
    times: list[UtcDatetime]
    wide: bool = False      # widen_drift was applied: wide lines for drifting readings, not a gauge check


class MsaReadingIn(BaseModel):
    part_no: int = Field(ge=1, le=100000)
    operator_id: str = Field(min_length=1, max_length=50)
    trial_no: int = Field(ge=1, le=1000)
    value: float | None = Field(default=None, allow_inf_nan=False)
    rating: float | None = Field(default=None, allow_inf_nan=False)
    reference_value: float | None = Field(default=None, allow_inf_nan=False)


class StudyIn(BaseModel):
    param_id: int
    study_type: str = Field(min_length=1, max_length=20)
    study_date: date | None = None
    readings: list[MsaReadingIn] = Field(min_length=1, max_length=5000)


class StudyOut(BaseModel):
    study_id: int
    param_id: int
    study_type: str
    n_parts: int
    n_operators: int
    n_trials: int
    n_readings: int
    created_by: str
