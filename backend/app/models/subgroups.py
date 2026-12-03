from typing import Literal

from pydantic import BaseModel, Field

from app.models.schemas import UtcDatetime


class SubgroupOut(BaseModel):
    key: int                                  # 1-based subgroup number, running across segments
    start_at: UtcDatetime                     # time of the first reading
    end_at: UtcDatetime                       # time of the last reading
    values: list[float]


class SubgroupsOut(BaseModel):
    subgroup_size: int
    source: Literal["recorded", "derived"]
    k: int
    n_readings: int
    n_leftover: int                           # the newest readings that do not fill a subgroup
    leftover_measurement_ids: list[int]
    subgroups: list[SubgroupOut]
    n_partial_discarded: int                  # partial subgroups dropped because a changeover / tool change cut them
    n_readings_discarded: int                 # the readings in those partial subgroups
    n_discarded: int = 0                      # = n_partial_discarded
    above_constants_table: bool = False       # n > 25: the constants table stops there, use the S-based sigma


class SubgroupStatPointOut(BaseModel):
    subgroup_id: int                  # 1-based, in order of first appearance
    t: UtcDatetime                    # time of the subgroup's last reading
    n: int
    xbar: float
    r: float | None                   # null when n = 1 (absent from the R chart)
    s: float | None                   # null when n = 1 (absent from the S chart)
    median: float
    hollow: bool = False              # shorter than the usual subgroup (n = 1 or missing parts): plotted hollow
    range_not_recommended: bool = False   # n > 10: use S instead of R


class SubgroupStatsOut(BaseModel):
    points: list[SubgroupStatPointOut]
    has_unequal_n: bool               # sizes differ: the chart switches to per-point limits


class CentreOut(BaseModel):
    k: int                            # baseline subgroups
    n: int | None                     # common subgroup size; null when sizes differ
    equal_n: bool
    xbarbar: float                    # grand mean (weighted for unequal sizes)
    rbar: float | None                # null for unequal sizes
    sbar: float | None                # mean S_j for equal sizes; the pooled s_p for unequal sizes
    is_trial: bool                    # k < 20
    rbar_reason_code: Literal["UNEQUAL_N"] | None = None   # why rbar is null


class ConstantsOut(BaseModel):
    n: int
    version: str
    d2: float
    d3: float
    c4: float
    A2: float
    A3: float
    D3: float = Field(ge=0)           # never negative: a floor of 0
    D4: float
    lcl_is_clamped: bool              # D3 is a floor of 0 (n <= 6), not a statistical limit: no low-side signal below it
    B3: float = Field(ge=0)           # never negative: a floor of 0
    B4: float
    s_lcl_is_clamped: bool            # B3 is a floor of 0 (n <= 5), not a statistical limit (S chart)
    E2: float
    A2_median: float | None           # not defined yet: always null


class C4Out(BaseModel):
    n: int
    version: str
    c4: float                         # in (0.79, 1)


class SigmaEstimateOut(BaseModel):
    method: str
    kind: Literal["within", "overall"]
    sigma: float | None
    df: float                          # nominal degrees of freedom (0.0 when there is no estimate)
    reason_code: str | None            # UNEQUAL_N | ZERO_VARIANCE | INSUFFICIENT_DATA | NOT_APPLICABLE
    hint: str | None = None            # 'pooled' when the sizes differ and rbar / sbar are therefore not available


class SigmaOut(BaseModel):
    estimates: list[SigmaEstimateOut]
    overall_over_within: float | None  # only for method=all


class OutOfLimitOut(BaseModel):
    point_id: int
    value: float
    has_cause: bool                    # a documented cause (CTRL_EXCLUSION reason) exists for this point


class TrialLimitsOut(BaseModel):
    pass_no: int                       # number of the final pass (1..3)
    cl: float
    ucl: float
    lcl: float
    sigma: float
    sigma_method: str
    n_used: int                        # points behind the returned limits
    n_excluded: int                    # points excluded by the procedure (never automatic without a cause)
    out_of_limit: list[OutOfLimitOut]  # points beyond the returned limits
    baseline_status: Literal["clean", "unstable", "rejected"]
    n_points: int | None = None             # points (subgroups) behind the limits
    n_readings: int | None = None           # readings behind them, after exclusions
    limit_status: Literal["trial", "provisional", "established"] | None = None   # by baseline size: < 20 subgroups trial, 20-24 provisional, >= 25 and 100 readings established
    review_proposed: bool | None = None     # the baseline reached 100 subgroups: a recalculation is proposed
    warnings: list[str] = []                # e.g. MEASUREMENT_RESOLUTION
