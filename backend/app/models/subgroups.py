# Import Literal, a type that allows only some given values.
from typing import Literal

# Import the base class for data shapes and Field.
from pydantic import BaseModel, Field

# Import the shape of a UTC date and time.
from app.models.schemas import UtcDatetime


# Define the shape of one subgroup.
class SubgroupOut(BaseModel):
    # The number of the subgroup.
    key: int                                  # 1-based subgroup number, running across segments
    # The time of its first reading.
    start_at: UtcDatetime                     # time of the first reading
    # The time of its last reading.
    end_at: UtcDatetime                       # time of the last reading
    # The values of its readings.
    values: list[float]


# Define the shape of the list of subgroups.
class SubgroupsOut(BaseModel):
    # The subgroup size.
    subgroup_size: int
    # Whether the subgroups were recorded or worked out.
    source: Literal["recorded", "derived"]
    # The number of subgroups.
    k: int
    # The number of readings.
    n_readings: int
    # The number of newest readings that do not fill a subgroup.
    n_leftover: int                           # the newest readings that do not fill a subgroup
    # The ids of those readings.
    leftover_measurement_ids: list[int]
    # The subgroups.
    subgroups: list[SubgroupOut]
    # The partial subgroups dropped because of a changeover.
    n_partial_discarded: int                  # partial subgroups dropped because a changeover / tool change cut them
    # The readings in those partial subgroups.
    n_readings_discarded: int                 # the readings in those partial subgroups
    # The same as the partial subgroups dropped.
    n_discarded: int = 0                      # = n_partial_discarded
    # Whether the size is above the 25 of the constants table.
    above_constants_table: bool = False       # n > 25: the constants table stops there, use the S-based sigma


# Define the shape of the statistics of one subgroup.
class SubgroupStatPointOut(BaseModel):
    # The number of the subgroup.
    subgroup_id: int                  # 1-based, in order of first appearance
    # The time of its last reading.
    t: UtcDatetime                    # time of the subgroup's last reading
    # The number of readings.
    n: int
    # The average.
    xbar: float
    # The range; empty when there is only one reading.
    r: float | None                   # null when n = 1 (absent from the R chart)
    # The standard deviation; empty when there is only one reading.
    s: float | None                   # null when n = 1 (absent from the S chart)
    # The median.
    median: float
    # Whether the subgroup is shorter than usual and drawn hollow.
    hollow: bool = False              # shorter than the usual subgroup (n = 1 or missing parts): plotted hollow
    # Whether the range is not recommended because the subgroup is large.
    range_not_recommended: bool = False   # n > 10: use S instead of R


# Define the shape of the subgroup statistics.
class SubgroupStatsOut(BaseModel):
    # The statistics of each subgroup.
    points: list[SubgroupStatPointOut]
    # Whether the subgroup sizes differ.
    has_unequal_n: bool               # sizes differ: the chart switches to per-point limits


# Define the shape of the centre lines of a chart.
class CentreOut(BaseModel):
    # The number of baseline subgroups.
    k: int                            # baseline subgroups
    # The common size, or empty when sizes differ.
    n: int | None                     # common subgroup size; null when sizes differ
    # Whether all sizes are equal.
    equal_n: bool
    # The grand mean.
    xbarbar: float                    # grand mean (weighted for unequal sizes)
    # The average range; empty when sizes differ.
    rbar: float | None                # null for unequal sizes
    # The average standard deviation, or the pooled one for unequal sizes.
    sbar: float | None                # mean S_j for equal sizes; the pooled s_p for unequal sizes
    # Whether there are fewer than 20 subgroups, so the limits are trial limits.
    is_trial: bool                    # k < 20
    # The reason the average range is empty.
    rbar_reason_code: Literal["UNEQUAL_N"] | None = None   # why rbar is null


# Define the shape of the constants of a subgroup size.
class ConstantsOut(BaseModel):
    # The subgroup size.
    n: int
    # The version of the constants.
    version: str
    # The constant d2.
    d2: float
    # The constant d3.
    d3: float
    # The constant c4.
    c4: float
    # The constant A2.
    A2: float
    # The constant A3.
    A3: float
    # The constant D3, never below 0.
    D3: float = Field(ge=0)           # never negative: a floor of 0
    # The constant D4.
    D4: float
    # Whether the lower limit is only a floor of 0.
    lcl_is_clamped: bool              # D3 is a floor of 0 (n <= 6), not a statistical limit: no low-side signal below it
    # The constant B3, never below 0.
    B3: float = Field(ge=0)           # never negative: a floor of 0
    # The constant B4.
    B4: float
    # Whether the lower limit of the S chart is only a floor of 0.
    s_lcl_is_clamped: bool            # B3 is a floor of 0 (n <= 5), not a statistical limit (S chart)
    # The constant E2.
    E2: float
    # The median constant, not defined yet, so always empty.
    A2_median: float | None           # not defined yet: always null


# Define the shape of the c4 answer.
class C4Out(BaseModel):
    # The subgroup size.
    n: int
    # The version of the constants.
    version: str
    # The constant c4, between 0.79 and 1.
    c4: float                         # in (0.79, 1)


# Define the shape of one sigma estimate.
class SigmaEstimateOut(BaseModel):
    # The method.
    method: str
    # Whether it is short term (within) or long term (overall).
    kind: Literal["within", "overall"]
    # The sigma, or empty.
    sigma: float | None
    # The degrees of freedom.
    df: float                          # nominal degrees of freedom (0.0 when there is no estimate)
    # The reason code when there is no estimate.
    reason_code: str | None            # UNEQUAL_N | ZERO_VARIANCE | INSUFFICIENT_DATA | NOT_APPLICABLE
    # A hint, for example to use the pooled method.
    hint: str | None = None            # 'pooled' when the sizes differ and rbar / sbar are therefore not available


# Define the shape of the sigma answer.
class SigmaOut(BaseModel):
    # The estimates.
    estimates: list[SigmaEstimateOut]
    # The overall sigma divided by the within sigma, only for "all".
    overall_over_within: float | None  # only for method=all


# Define the shape of a point outside the limits.
class OutOfLimitOut(BaseModel):
    # The point number.
    point_id: int
    # Its value.
    value: float
    # Whether a cause was documented for it.
    has_cause: bool                    # a documented cause (CTRL_EXCLUSION reason) exists for this point


# Define the shape of the trial limits answer.
class TrialLimitsOut(BaseModel):
    # The number of the final pass.
    pass_no: int                       # number of the final pass (1..3)
    # The centre line.
    cl: float
    # The upper limit.
    ucl: float
    # The lower limit.
    lcl: float
    # The sigma.
    sigma: float
    # The method used for sigma.
    sigma_method: str
    # How many points are behind the limits.
    n_used: int                        # points behind the returned limits
    # How many points were excluded.
    n_excluded: int                    # points excluded by the procedure (never automatic without a cause)
    # The points outside the limits.
    out_of_limit: list[OutOfLimitOut]  # points beyond the returned limits
    # Whether the baseline is clean, unstable or rejected.
    baseline_status: Literal["clean", "unstable", "rejected"]
    # The number of points behind the limits.
    n_points: int | None = None             # points (subgroups) behind the limits
    # The number of readings behind them.
    n_readings: int | None = None           # readings behind them, after exclusions
    # The status of the limits, which depends on the size of the baseline.
    limit_status: Literal["trial", "provisional", "established"] | None = None   # by baseline size: < 20 subgroups trial, 20-24 provisional, >= 25 and 100 readings established
    # Whether a new calculation is proposed because the baseline is large.
    review_proposed: bool | None = None     # the baseline reached 100 subgroups: a recalculation is proposed
    # Warnings, empty by default.
    warnings: list[str] = []                # e.g. MEASUREMENT_RESOLUTION
