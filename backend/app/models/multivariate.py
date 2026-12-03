from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from app.models.schemas import UtcDatetime


class WindowIn(BaseModel):
    model_config = ConfigDict(populate_by_name=True)
    from_: UtcDatetime = Field(alias="from")
    to: UtcDatetime

    @model_validator(mode="after")
    def _order(self):
        if not self.from_ < self.to:
            raise ValueError("'from' must be before 'to'")
        return self


class MvIn(BaseModel):
    param_ids: list[int] = Field(min_length=2)
    baseline: WindowIn
    score: WindowIn | None = None
    alpha: float = Field(default=0.0027, gt=0, lt=1)


class T2In(MvIn):
    cov_method: Literal["sample", "successive_differences"] = "sample"


class T2SubgroupsIn(MvIn):
    subgroup_size: int = Field(ge=2)
    target: list[float] | None = None


class MewmaIn(MvIn):
    lambda_: float = Field(default=0.2, alias="lambda")
    arl0: int = 200
    restart_event_types: list[str] | None = None
    model_config = ConfigDict(populate_by_name=True)


class McusumIn(MvIn):
    k: float = 0.5
    arl0: int = 200


class PcaIn(MvIn):
    scaling: Literal["correlation", "covariance"] = "correlation"
    a: int | None = Field(default=None, ge=1)
    var_target: float = Field(default=0.9, gt=0, le=1)


class GvIn(BaseModel):
    param_ids: list[int] = Field(min_length=2)
    baseline: WindowIn
    subgroup_size: int = Field(ge=2)
    alpha: float = Field(default=0.0027, gt=0, lt=1)
    limit_form: Literal["three_sigma", "probability"] = "three_sigma"


class ContributionOut(BaseModel):
    param_id: int
    d: float | None
    share: float | None          # d / T2


class MvBaselineOut(BaseModel):
    m: int
    p: int
    mean: list[float]
    cov: list[list[float]]
    cond_number: float
    ucl_phase1: float
    ucl_phase2: float
    dropped_units: int           # units missing a parameter (not aligned in time)
    cov_method: str


class MvPointOut(BaseModel):
    unit_id: int
    t: UtcDatetime
    values: list[float]
    t2: float
    phase: Literal["I", "II"]
    ucl: float
    signal: bool
    contributions: list[ContributionOut]


class T2Out(BaseModel):
    baseline: MvBaselineOut
    points: list[MvPointOut]


class SubBaselineOut(BaseModel):
    m: int
    n: float
    p: int
    df2: int
    ucl_phase1: float
    ucl_phase2: float
    cond_number: float
    approximate: bool
    dropped_units: int


class SubPointOut(BaseModel):
    subgroup_id: int
    t: UtcDatetime
    n: int
    mean_vec: list[float]
    t2: float
    phase: Literal["I", "II"]
    ucl: float
    signal: bool
    contributions: list[ContributionOut]


class T2SubgroupsOut(BaseModel):
    baseline: SubBaselineOut
    points: list[SubPointOut]


class MewmaDesignOut(BaseModel):
    p: int
    lambda_: float = Field(alias="lambda")
    H: float
    arl0: int
    h_source: Literal["table", "given", "simulation"]
    model_config = ConfigDict(populate_by_name=True)


class MewmaPointOut(BaseModel):
    unit_id: int
    t: UtcDatetime
    values: list[float]
    z: list[float]
    t2: float
    signal: bool


class MewmaOut(BaseModel):
    design: MewmaDesignOut
    points: list[MewmaPointOut]
    dropped_units: int


class McusumDesignOut(BaseModel):
    p: int
    k: float
    h: float
    arl0: int


class McusumPointOut(BaseModel):
    unit_id: int
    t: UtcDatetime
    values: list[float]
    c: float
    s: list[float]
    y: float
    signal: bool


class McusumOut(BaseModel):
    design: McusumDesignOut
    points: list[McusumPointOut]
    direction_estimate: list[float] | None
    dropped_units: int


class SpeContribOut(BaseModel):
    param_id: int
    value: float


class PcaPointOut(BaseModel):
    unit_id: int
    t: UtcDatetime
    t2: float
    spe: float | None
    t2_signal: bool
    spe_signal: bool
    scores: list[float]
    spe_contrib: list[SpeContribOut]


class PcaOut(BaseModel):
    a: int
    explained_variance: list[float]
    t2_ucl: float
    spe_ucl: float | None        # null when A = p: the SPE panel is hidden
    m: int
    p: int
    scaling: str
    excluded_param_ids: list[int]
    warnings: list[str]
    points: list[PcaPointOut]
    dropped_units: int


class GvPointOut(BaseModel):
    subgroup_id: int
    t: UtcDatetime
    n: int
    det_s: float
    signals: list[str]


class GvLimitsOut(BaseModel):
    cl: float
    ucl: float
    lcl: float
    lcl_is_clamped: bool
    det_sigma: float
    b1: float
    b2: float
    n: int
    p: int
    limit_form: str


class GvOut(BaseModel):
    points: list[GvPointOut]
    limits: GvLimitsOut
    in_control: bool             # gates the paired T2 chart
    dropped_units: int


class MahalanobisIn(BaseModel):
    param_ids: list[int] = Field(min_length=2)
    reference: WindowIn
    score: WindowIn | list[list[float]] | None = None
    alpha: float = Field(default=0.0027, gt=0, lt=1)
    robust: bool = False
    cutoff: Literal["auto", "chi2"] = "auto"


class MahalanobisPointOut(BaseModel):
    unit_id: int | None
    d2: float
    in_reference: bool
    cutoff: float
    cutoff_type: Literal["beta", "f", "chi2"]
    is_outlier: bool


class MahalanobisOut(BaseModel):
    m: int
    p: int
    mean: list[float]
    cov: list[list[float]]
    cond_number: float
    dropped_units: int
    points: list[MahalanobisPointOut]


class McpLimitIn(BaseModel):
    param_id: int
    lsl: float | None = Field(default=None, allow_inf_nan=False)
    usl: float | None = Field(default=None, allow_inf_nan=False)


class McpIn(BaseModel):
    limits: list[McpLimitIn] | None = Field(default=None, description="specification limits typed for this request only; they are not saved")
    param_ids: list[int] = Field(min_length=2)
    window: WindowIn
    sigma_kind: Literal["overall"] = "overall"


class McpParamOut(BaseModel):
    param_id: int
    pp: float | None
    ppk: float


class McpOut(BaseModel):
    m: int
    p: int
    mcp: float | None
    mcpm: float | None
    expected_ppm_joint: float
    per_param: list[McpParamOut]
    method: str
    stability_ok: bool | None    # not assessed here: always null
    normality_warning: bool
    warnings: list[str]
    dropped_units: int
