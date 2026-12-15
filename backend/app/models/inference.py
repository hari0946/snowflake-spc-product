# Import Any and Literal to describe flexible values and fixed choices.
from typing import Any, Literal

# Import the base model class and Field to describe each input and output value.
from pydantic import BaseModel, Field

# Import the time window shape from the multivariate models.
from app.models.multivariate import WindowIn

# Define the allowed choices for the direction of a test: two-sided, greater or less.
Alt = Literal["two-sided", "greater", "less"]
# Define the allowed ways to group readings: by machine, product, subgroup or day.
GroupBy = Literal["machine", "product", "subgroup", "day"]


# Define GroupDef, a set of named values built on BaseModel.
class GroupDef(BaseModel):
    # The window field holds a WindowIn value.
    window: WindowIn
    # The machine id field holds text, may be empty, with a default.
    machine_id: str | None = Field(default=None, min_length=1)
    # The product id field holds text, may be empty, with a default.
    product_id: str | None = Field(default=None, min_length=1)


# Define OneSampleIn, a set of named values built on BaseModel.
class OneSampleIn(BaseModel):
    # The param id field holds a whole number.
    param_id: int
    # The window field holds a WindowIn value.
    window: WindowIn
    # The mu0 field holds a number, may be empty, with a default.
    mu0: float | None = Field(default=None, allow_inf_nan=False)
    # The alternative field holds a Alt value, with a default.
    alternative: Alt = "two-sided"
    # The alpha field holds a number, with a default.
    alpha: float = Field(default=0.05, gt=0, lt=1)


# Define TTestOut, a set of named values built on BaseModel.
class TTestOut(BaseModel):
    # The n field holds a whole number.
    n: int
    # The df field holds a number.
    df: float
    # The mean field holds a number.
    mean: float
    # The s field holds a number.
    s: float
    # The mu0 field holds a number.
    mu0: float
    # The t field holds a number, may be empty.
    t: float | None
    # The p value field holds a number, may be empty.
    p_value: float | None
    # The ci lower field holds a number, may be empty.
    ci_lower: float | None
    # The ci upper field holds a number, may be empty.
    ci_upper: float | None
    # The effect size d field holds a number, may be empty.
    effect_size_d: float | None
    # The reject field holds a true or false value, may be empty.
    reject: bool | None
    # The note field holds text, may be empty.
    note: str | None
    # The warnings field holds a list.
    warnings: list[str]


# Define TwoSampleIn, a set of named values built on BaseModel.
class TwoSampleIn(BaseModel):
    # The param id field holds a whole number.
    param_id: int
    # The group a field holds a GroupDef value.
    group_a: GroupDef
    # The group b field holds a GroupDef value.
    group_b: GroupDef
    # The equal var field holds a true or false value, with a default.
    equal_var: bool = False
    # The alternative field holds a Alt value, with a default.
    alternative: Alt = "two-sided"
    # The alpha field holds a number, with a default.
    alpha: float = Field(default=0.05, gt=0, lt=1)


# Define WelchSubOut, a set of named values built on BaseModel.
class WelchSubOut(BaseModel):
    # The t field holds a number, may be empty.
    t: float | None
    # The df field holds a number.
    df: float
    # The p value field holds a number, may be empty.
    p_value: float | None
    # The ci lower field holds a number, may be empty.
    ci_lower: float | None
    # The ci upper field holds a number, may be empty.
    ci_upper: float | None
    # The reject field holds a true or false value, may be empty.
    reject: bool | None


# Define TwoSampleOut, a set of named values built on BaseModel.
class TwoSampleOut(BaseModel):
    # The method field holds one of a fixed set of words.
    method: Literal["pooled", "welch"]
    # The n1 field holds a whole number.
    n1: int
    # The n2 field holds a whole number.
    n2: int
    # The mean1 field holds a number.
    mean1: float
    # The mean2 field holds a number.
    mean2: float
    # The s1 field holds a number.
    s1: float
    # The s2 field holds a number.
    s2: float
    # The s pooled field holds a number, may be empty.
    s_pooled: float | None
    # The diff field holds a number.
    diff: float
    # The t field holds a number, may be empty.
    t: float | None
    # The df field holds a number.
    df: float
    # The p value field holds a number, may be empty.
    p_value: float | None
    # The ci lower field holds a number, may be empty.
    ci_lower: float | None
    # The ci upper field holds a number, may be empty.
    ci_upper: float | None
    # The levene p field holds a number, may be empty.
    levene_p: float | None
    # The reject field holds a true or false value, may be empty.
    reject: bool | None
    # The warnings field holds a list.
    warnings: list[str]
    # The welch promoted field holds a true or false value, with a default.
    welch_promoted: bool = False
    # The welch field holds a WelchSubOut value, may be empty, with a default.
    welch: WelchSubOut | None = None


# Define PairIn, a set of named values built on BaseModel.
class PairIn(BaseModel):
    # The a measurement id field holds a whole number.
    a_measurement_id: int
    # The b measurement id field holds a whole number.
    b_measurement_id: int


# Define PairedIn, a set of named values built on BaseModel.
class PairedIn(BaseModel):
    # The param id field holds a whole number.
    param_id: int
    # The condition a field holds a GroupDef value.
    condition_a: GroupDef
    # The condition b field holds a GroupDef value.
    condition_b: GroupDef
    # The pairs field holds a list, may be empty, with a default.
    pairs: list[PairIn] | None = Field(default=None, description="explicit MEASUREMENT_ID pairs; without it both conditions must have the same number of readings")
    # The alternative field holds a Alt value, with a default.
    alternative: Alt = "two-sided"
    # The alpha field holds a number, with a default.
    alpha: float = Field(default=0.05, gt=0, lt=1)


# Define PairedOut, a set of named values built on BaseModel.
class PairedOut(BaseModel):
    # The n pairs field holds a whole number.
    n_pairs: int
    # The n unmatched a field holds a whole number.
    n_unmatched_a: int
    # The n unmatched b field holds a whole number.
    n_unmatched_b: int
    # The mean diff field holds a number.
    mean_diff: float
    # The s diff field holds a number.
    s_diff: float
    # The t field holds a number, may be empty.
    t: float | None
    # The df field holds a whole number.
    df: int
    # The p value field holds a number, may be empty.
    p_value: float | None
    # The ci lower field holds a number, may be empty.
    ci_lower: float | None
    # The ci upper field holds a number, may be empty.
    ci_upper: float | None
    # The direction field holds one of a fixed set of words.
    direction: Literal["a_minus_b"]
    # The reject field holds a true or false value, may be empty.
    reject: bool | None
    # The note field holds text, may be empty.
    note: str | None
    # The n pairs dropped field holds a whole number, with a default.
    n_pairs_dropped: int = 0
    # The pairing field holds one of a fixed set of words, with a default.
    pairing: Literal["explicit", "position"] = "position"
    # The warnings field holds a list, with a default.
    warnings: list[str] = []


# Define VarianceTestIn, a set of named values built on BaseModel.
class VarianceTestIn(BaseModel):
    # The param id field holds a whole number.
    param_id: int
    # The group a field holds a GroupDef value.
    group_a: GroupDef
    # The group b field holds a GroupDef value.
    group_b: GroupDef
    # The alpha field holds a number, with a default.
    alpha: float = Field(default=0.05, gt=0, lt=1)


# Define FTestOut, a set of named values built on BaseModel.
class FTestOut(BaseModel):
    # The n1 field holds a whole number.
    n1: int
    # The n2 field holds a whole number.
    n2: int
    # The var1 field holds a number.
    var1: float
    # The var2 field holds a number.
    var2: float
    # The f field holds a number, may be empty.
    f: float | None
    # The df1 field holds a whole number.
    df1: int
    # The df2 field holds a whole number.
    df2: int
    # The p value field holds a number, may be empty.
    p_value: float | None
    # The ratio ci lower field holds a number, may be empty.
    ratio_ci_lower: float | None
    # The ratio ci upper field holds a number, may be empty.
    ratio_ci_upper: float | None
    # The reject field holds a true or false value, may be empty.
    reject: bool | None
    # The levene p field holds a number, may be empty.
    levene_p: float | None
    # The normality warning field holds a true or false value.
    normality_warning: bool
    # The note field holds text, may be empty.
    note: str | None
    # The highlight levene field holds a true or false value, with a default.
    highlight_levene: bool = False
    # The gate note field holds text, may be empty, with a default.
    gate_note: str | None = None


# Define GroupedIn, a set of named values built on BaseModel.
class GroupedIn(BaseModel):
    # The param id field holds a whole number.
    param_id: int
    # The group by field holds a GroupBy value, with a default.
    group_by: GroupBy = "machine"
    # The window field holds a WindowIn value.
    window: WindowIn
    # The machine id field holds text, may be empty, with a default.
    machine_id: str | None = Field(default=None, min_length=1)
    # The product id field holds text, may be empty, with a default.
    product_id: str | None = Field(default=None, min_length=1)
    # The alpha field holds a number, with a default.
    alpha: float = Field(default=0.05, gt=0, lt=1)


# Define LeveneGroupOut, a set of named values built on BaseModel.
class LeveneGroupOut(BaseModel):
    # The key field holds text.
    key: str
    # The n field holds a whole number.
    n: int
    # The median field holds a number.
    median: float
    # The s field holds a number.
    s: float
    # The mean abs dev field holds a number.
    mean_abs_dev: float


# Define LeveneOut, a set of named values built on BaseModel.
class LeveneOut(BaseModel):
    # The k field holds a whole number.
    k: int
    # The n total field holds a whole number.
    n_total: int
    # The groups field holds a list.
    groups: list[LeveneGroupOut]
    # The excluded field holds a list.
    excluded: list[str]
    # The w field holds a number, may be empty.
    w: float | None
    # The df1 field holds a whole number.
    df1: int
    # The df2 field holds a whole number.
    df2: int
    # The p value field holds a number, may be empty.
    p_value: float | None
    # The reject field holds a true or false value, may be empty.
    reject: bool | None
    # The note field holds text, may be empty.
    note: str | None


# Define BartlettGroupOut, a set of named values built on BaseModel.
class BartlettGroupOut(BaseModel):
    # The key field holds text.
    key: str
    # The n field holds a whole number.
    n: int
    # The variance field holds a number.
    variance: float


# Define BartlettOut, a set of named values built on BaseModel.
class BartlettOut(BaseModel):
    # The k field holds a whole number.
    k: int
    # The n total field holds a whole number.
    n_total: int
    # The groups field holds a list.
    groups: list[BartlettGroupOut]
    # The excluded field holds a list.
    excluded: list[str]
    # The pooled variance field holds a number, may be empty.
    pooled_variance: float | None
    # The chi2 field holds a number, may be empty.
    chi2: float | None
    # The correction c field holds a number, may be empty.
    correction_c: float | None
    # The df field holds a whole number.
    df: int
    # The p value field holds a number, may be empty.
    p_value: float | None
    # The reject field holds a true or false value, may be empty.
    reject: bool | None
    # The valid field holds a true or false value.
    valid: bool
    # The reason field holds text, may be empty.
    reason: str | None
    # The normality warning field holds a true or false value.
    normality_warning: bool


# Define AnovaGroupOut, a set of named values built on BaseModel.
class AnovaGroupOut(BaseModel):
    # The key field holds text.
    key: str
    # The n field holds a whole number.
    n: int
    # The mean field holds a number.
    mean: float
    # The s field holds a number, may be empty.
    s: float | None


# Define WelchOut, a set of named values built on BaseModel.
class WelchOut(BaseModel):
    # The f field holds a number.
    f: float
    # The df1 field holds a whole number.
    df1: int
    # The df2 field holds a number.
    df2: float
    # The p value field holds a number.
    p_value: float


# Define AnovaOut, a set of named values built on BaseModel.
class AnovaOut(BaseModel):
    # The k field holds a whole number.
    k: int
    # The n total field holds a whole number.
    n_total: int
    # The groups field holds a list.
    groups: list[AnovaGroupOut]
    # The ssb field holds a number.
    ssb: float
    # The ssw field holds a number.
    ssw: float
    # The df between field holds a whole number.
    df_between: int
    # The df within field holds a whole number.
    df_within: int
    # The msb field holds a number.
    msb: float
    # The msw field holds a number.
    msw: float
    # The f field holds a number, may be empty.
    f: float | None
    # The p value field holds a number, may be empty.
    p_value: float | None
    # The eta squared field holds a number, may be empty.
    eta_squared: float | None
    # The levene p field holds a number, may be empty.
    levene_p: float | None
    # The welch field holds a WelchOut value, may be empty.
    welch: WelchOut | None
    # The welch promoted field holds a true or false value.
    welch_promoted: bool
    # The reject field holds a true or false value, may be empty.
    reject: bool | None
    # The warnings field holds a list.
    warnings: list[str]


# Define TukeyPairOut, a set of named values built on BaseModel.
class TukeyPairOut(BaseModel):
    # The a field holds text.
    a: str
    # The b field holds text.
    b: str
    # The diff field holds a number.
    diff: float
    # The q field holds a number.
    q: float
    # The p adjusted field holds a number.
    p_adjusted: float
    # The ci lower field holds a number.
    ci_lower: float
    # The ci upper field holds a number.
    ci_upper: float
    # The significant field holds a true or false value.
    significant: bool


# Define TukeyGroupingOut, a set of named values built on BaseModel.
class TukeyGroupingOut(BaseModel):
    # The key field holds text.
    key: str
    # The letters field holds text.
    letters: str


# Define TukeyOut, a set of named values built on BaseModel.
class TukeyOut(BaseModel):
    # The k field holds a whole number.
    k: int
    # The df error field holds a whole number.
    df_error: int
    # The mse field holds a number.
    mse: float
    # The q critical field holds a number, may be empty.
    q_critical: float | None
    # The pairs field holds a list.
    pairs: list[TukeyPairOut]
    # The groupings field holds a list.
    groupings: list[TukeyGroupingOut]
    # The n comparisons field holds a whole number.
    n_comparisons: int
    # The valid field holds a true or false value.
    valid: bool
    # The games howell suggested field holds a true or false value, with a default.
    games_howell_suggested: bool = False
    # The max groups field holds a whole number, with a default.
    max_groups: int = 50
    # The note field holds text, may be empty, with a default.
    note: str | None = None


# Define KruskalGroupOut, a set of named values built on BaseModel.
class KruskalGroupOut(BaseModel):
    # The key field holds text.
    key: str
    # The n field holds a whole number.
    n: int
    # The median field holds a number.
    median: float
    # The mean rank field holds a number.
    mean_rank: float


# Define DunnPairOut, a set of named values built on BaseModel.
class DunnPairOut(BaseModel):
    # The a field holds text.
    a: str
    # The b field holds text.
    b: str
    # The z field holds a number.
    z: float
    # The p field holds a number.
    p: float
    # The p adjusted field holds a number.
    p_adjusted: float


# Define DunnOut, a set of named values built on BaseModel.
class DunnOut(BaseModel):
    # The adjustment field holds one of a fixed set of words.
    adjustment: Literal["bonferroni", "holm"]
    # The pairs field holds a list.
    pairs: list[DunnPairOut]


# Define KruskalOut, a set of named values built on BaseModel.
class KruskalOut(BaseModel):
    # The k field holds a whole number.
    k: int
    # The n total field holds a whole number.
    n_total: int
    # The groups field holds a list.
    groups: list[KruskalGroupOut]
    # The h field holds a number, may be empty.
    h: float | None
    # The h tie corrected field holds a number, may be empty.
    h_tie_corrected: float | None
    # The tie correction field holds a number.
    tie_correction: float
    # The df field holds a whole number.
    df: int
    # The p value field holds a number, may be empty.
    p_value: float | None
    # The p method field holds one of a fixed set of words, may be empty.
    p_method: Literal["chi2", "permutation"] | None
    # The seed field holds a whole number, may be empty, with a default.
    seed: int | None = None
    # The reject field holds a true or false value, may be empty.
    reject: bool | None
    # The permutations run field holds a whole number, may be empty, with a default.
    permutations_run: int | None = None
    # The time capped field holds a true or false value, with a default.
    time_capped: bool = False
    # The follow up field holds one of a fixed set of words, with a default.
    follow_up: Literal["dunn"] = "dunn"
    # The dunn field holds a DunnOut value, may be empty, with a default.
    dunn: DunnOut | None = None


# Define MannWhitneyIn, a set of named values built on BaseModel.
class MannWhitneyIn(BaseModel):
    # The param id field holds a whole number.
    param_id: int
    # The group a field holds a GroupDef value.
    group_a: GroupDef
    # The group b field holds a GroupDef value.
    group_b: GroupDef
    # The alternative field holds a Alt value, with a default.
    alternative: Alt = "two-sided"
    # The alpha field holds a number, with a default.
    alpha: float = Field(default=0.05, gt=0, lt=1)


# Define MannWhitneyOut, a set of named values built on BaseModel.
class MannWhitneyOut(BaseModel):
    # The n1 field holds a whole number.
    n1: int
    # The n2 field holds a whole number.
    n2: int
    # The rank sum 1 field holds a number.
    rank_sum_1: float
    # The u1 field holds a number.
    u1: float
    # The u2 field holds a number.
    u2: float
    # The z field holds a number, may be empty.
    z: float | None
    # The p value field holds a number, may be empty.
    p_value: float | None
    # The p method field holds one of a fixed set of words, may be empty.
    p_method: Literal["exact", "normal_cc", "permutation"] | None
    # The prob superiority field holds a number.
    prob_superiority: float
    # The median 1 field holds a number.
    median_1: float
    # The median 2 field holds a number.
    median_2: float
    # The reject field holds a true or false value, may be empty.
    reject: bool | None
    # The interpretation field holds text, may be empty, with a default.
    interpretation: str | None = None
    # The spreads field holds text, may be empty, with a default.
    spreads: str | None = None


# Define InspGroup, a set of named values built on BaseModel.
class InspGroup(BaseModel):
    # The param id field holds a whole number, may be empty, with a default.
    param_id: int | None = None
    # The window field holds a WindowIn value, may be empty, with a default.
    window: WindowIn | None = None
    # The defectives field holds a whole number, may be empty, with a default.
    defectives: int | None = Field(default=None, ge=0)
    # The n field holds a whole number, may be empty, with a default.
    n: int | None = Field(default=None, ge=0)


# Define ProportionIn, a set of named values built on BaseModel.
class ProportionIn(BaseModel):
    # The mode field holds one of a fixed set of words.
    mode: Literal["one", "two"]
    # The group a field holds a InspGroup value.
    group_a: InspGroup
    # The group b field holds a InspGroup value, may be empty, with a default.
    group_b: InspGroup | None = None
    # The p0 field holds a number, may be empty, with a default.
    p0: float | None = None
    # The alternative field holds a Alt value, with a default.
    alternative: Alt = "two-sided"
    # The alpha field holds a number, with a default.
    alpha: float = Field(default=0.05, gt=0, lt=1)


# Define ProportionOut, a set of named values built on BaseModel.
class ProportionOut(BaseModel):
    # The mode field holds text.
    mode: str
    # The d1 field holds a whole number.
    d1: int
    # The n1 field holds a whole number.
    n1: int
    # The p1 field holds a number.
    p1: float
    # The d2 field holds a whole number, may be empty.
    d2: int | None
    # The n2 field holds a whole number, may be empty.
    n2: int | None
    # The p2 field holds a number, may be empty.
    p2: float | None
    # The p pooled field holds a number, may be empty.
    p_pooled: float | None
    # The z field holds a number, may be empty.
    z: float | None
    # The p value field holds a number, may be empty.
    p_value: float | None
    # The method field holds one of a fixed set of words.
    method: Literal["z", "exact_binomial", "fisher"]
    # The warnings field holds a list, with a default.
    warnings: list[str] = []
    # The dispersion verdict field holds text, may be empty, with a default.
    dispersion_verdict: str | None = None
    # The diff field holds a number.
    diff: float
    # The diff ci lower field holds a number.
    diff_ci_lower: float
    # The diff ci upper field holds a number.
    diff_ci_upper: float
    # The reject field holds a true or false value, may be empty.
    reject: bool | None
    # The note field holds text, may be empty.
    note: str | None


# Define IndependenceIn, a set of named values built on BaseModel.
class IndependenceIn(BaseModel):
    # The table field holds a list, with a default.
    table: list[list[int]] = Field(min_length=2)
    # The yates field holds a true or false value, with a default.
    yates: bool = False
    # The alpha field holds a number, with a default.
    alpha: float = Field(default=0.05, gt=0, lt=1)


# Define IndepCellOut, a set of named values built on BaseModel.
class IndepCellOut(BaseModel):
    # The row field holds a whole number.
    row: int
    # The col field holds a whole number.
    col: int
    # The observed field holds a number.
    observed: float
    # The expected field holds a number.
    expected: float
    # The std residual field holds a number.
    std_residual: float


# Define IndependenceOut, a set of named values built on BaseModel.
class IndependenceOut(BaseModel):
    # The r field holds a whole number.
    r: int
    # The c field holds a whole number.
    c: int
    # The n field holds a number.
    n: float
    # The chi2 field holds a number.
    chi2: float
    # The df field holds a whole number.
    df: int
    # The p value field holds a number.
    p_value: float
    # The cramers v field holds a number.
    cramers_v: float
    # The method field holds text.
    method: str
    # The cells field holds a list.
    cells: list[IndepCellOut]
    # The valid field holds a true or false value.
    valid: bool
    # The min expected field holds a number.
    min_expected: float
    # The reject field holds a true or false value.
    reject: bool
    # The dropped field holds a dictionary.
    dropped: dict[str, list[int]]
    # The note field holds text, may be empty.
    note: str | None
    # The independence note field holds text, may be empty, with a default.
    independence_note: str | None = None


# Define CorrelationIn, a set of named values built on BaseModel.
class CorrelationIn(BaseModel):
    # The param x field holds a whole number.
    param_x: int
    # The param y field holds a whole number.
    param_y: int
    # The pairing field holds one of a fixed set of words, with a default.
    pairing: Literal["unit", "time"] = "time"
    # The time tolerance s field holds a whole number, may be empty, with a default.
    time_tolerance_s: int | None = Field(default=None, ge=0)
    # The window field holds a WindowIn value.
    window: WindowIn
    # The method field holds one of a fixed set of words, with a default.
    method: Literal["pearson", "spearman"] = "pearson"
    # The alpha field holds a number, with a default.
    alpha: float = Field(default=0.05, gt=0, lt=1)


# Define CorrelationOut, a set of named values built on BaseModel.
class CorrelationOut(BaseModel):
    # The method field holds one of a fixed set of words.
    method: Literal["pearson", "spearman"]
    # The n pairs field holds a whole number.
    n_pairs: int
    # The n unpaired field holds a whole number.
    n_unpaired: int
    # The r field holds a number, may be empty, with a default.
    r: float | None = None
    # The r squared field holds a number, may be empty, with a default.
    r_squared: float | None = None
    # The rho field holds a number, may be empty, with a default.
    rho: float | None = None
    # The t field holds a number, may be empty.
    t: float | None
    # The df field holds a whole number.
    df: int
    # The p value field holds a number, may be empty.
    p_value: float | None
    # The p method field holds text, may be empty, with a default.
    p_method: str | None = None
    # The ci lower field holds a number, may be empty, with a default.
    ci_lower: float | None = None
    # The ci upper field holds a number, may be empty, with a default.
    ci_upper: float | None = None
    # The ties x field holds a whole number, may be empty, with a default.
    ties_x: int | None = None
    # The ties y field holds a whole number, may be empty, with a default.
    ties_y: int | None = None
    # The warnings field holds a list.
    warnings: list[str]
    # The valid field holds a true or false value, with a default.
    valid: bool = True
    # The reason code field holds text, may be empty, with a default.
    reason_code: str | None = None
    # The spearman rho field holds a number, may be empty, with a default.
    spearman_rho: float | None = None
    # The high leverage field holds a true or false value, with a default.
    high_leverage: bool = False


# Define MatrixCellOut, a set of named values built on BaseModel.
class MatrixCellOut(BaseModel):
    # The param x field holds a whole number.
    param_x: int
    # The param y field holds a whole number.
    param_y: int
    # The n pairs field holds a whole number.
    n_pairs: int
    # The r field holds a number, may be empty.
    r: float | None


# Define CorrelationMatrixOut, a set of named values built on BaseModel.
class CorrelationMatrixOut(BaseModel):
    # The param ids field holds a list.
    param_ids: list[int]
    # The cells field holds a list.
    cells: list[MatrixCellOut]


# Define SimpleRegIn, a set of named values built on BaseModel.
class SimpleRegIn(BaseModel):
    # The param x field holds a whole number.
    param_x: int
    # The param y field holds a whole number.
    param_y: int
    # The pairing field holds one of a fixed set of words, with a default.
    pairing: Literal["unit", "time"] = "time"
    # The time tolerance s field holds a whole number, may be empty, with a default.
    time_tolerance_s: int | None = Field(default=None, ge=0)
    # The window field holds a WindowIn value.
    window: WindowIn
    # The predict at field holds a list, may be empty, with a default.
    predict_at: list[float] | None = None


# Define RegDiagOut, a set of named values built on BaseModel.
class RegDiagOut(BaseModel):
    # The durbin watson field holds a number, may be empty.
    durbin_watson: float | None
    # The residual normality p field holds a number, may be empty.
    residual_normality_p: float | None
    # The max leverage field holds a number.
    max_leverage: float
    # The x range field holds a list.
    x_range: list[float]
    # The leverage threshold field holds a number, may be empty, with a default.
    leverage_threshold: float | None = None
    # The high leverage points field holds a list, with a default.
    high_leverage_points: list[int] = []


# Define PredictionOut, a set of named values built on BaseModel.
class PredictionOut(BaseModel):
    # The x0 field holds a number.
    x0: float
    # The y hat field holds a number.
    y_hat: float
    # The pi lower field holds a number, may be empty.
    pi_lower: float | None
    # The pi upper field holds a number, may be empty.
    pi_upper: float | None
    # The extrapolated field holds a true or false value, with a default.
    extrapolated: bool = False


# Define SimpleRegOut, a set of named values built on BaseModel.
class SimpleRegOut(BaseModel):
    # The n field holds a whole number.
    n: int
    # The slope field holds a number.
    slope: float
    # The intercept field holds a number.
    intercept: float
    # The r squared field holds a number, may be empty.
    r_squared: float | None
    # The s e field holds a number, may be empty.
    s_e: float | None
    # The slope se field holds a number, may be empty.
    slope_se: float | None
    # The slope t field holds a number, may be empty.
    slope_t: float | None
    # The slope p field holds a number, may be empty.
    slope_p: float | None
    # The slope ci field holds a list, may be empty.
    slope_ci: list[float | None]
    # The predictions field holds a list.
    predictions: list[PredictionOut]
    # The diagnostics field holds a RegDiagOut value.
    diagnostics: RegDiagOut
    # The high leverage field holds a true or false value.
    high_leverage: bool
    # The n unpaired field holds a whole number.
    n_unpaired: int
    # The note field holds text, may be empty, with a default.
    note: str | None = None
    # The attenuation note field holds text, may be empty, with a default.
    attenuation_note: str | None = None


# Define MultipleRegIn, a set of named values built on BaseModel.
class MultipleRegIn(BaseModel):
    # The param y field holds a whole number.
    param_y: int
    # The params x field holds a list, with a default.
    params_x: list[int] = Field(min_length=1)
    # The vif threshold field holds a number, with a default.
    vif_threshold: float = Field(default=5.0, gt=1, allow_inf_nan=False)
    # The pairing field holds one of a fixed set of words, with a default.
    pairing: Literal["unit", "time"] = "time"
    # The time tolerance s field holds a whole number, may be empty, with a default.
    time_tolerance_s: int | None = Field(default=None, ge=0)
    # The window field holds a WindowIn value.
    window: WindowIn


# Define CoefOut, a set of named values built on BaseModel.
class CoefOut(BaseModel):
    # The term field holds text.
    term: str
    # The estimate field holds a number.
    estimate: float
    # The std error field holds a number.
    std_error: float
    # The t field holds a number, may be empty.
    t: float | None
    # The p value field holds a number, may be empty.
    p_value: float | None
    # The vif field holds a number, may be empty.
    vif: float | None


# Define MultipleRegOut, a set of named values built on BaseModel.
class MultipleRegOut(BaseModel):
    # The n field holds a whole number.
    n: int
    # The p field holds a whole number.
    p: int
    # The coefficients field holds a list.
    coefficients: list[CoefOut]
    # The r squared field holds a number, may be empty.
    r_squared: float | None
    # The adj r squared field holds a number, may be empty.
    adj_r_squared: float | None
    # The s e field holds a number.
    s_e: float
    # The f field holds a number, may be empty.
    f: float | None
    # The f p value field holds a number, may be empty.
    f_p_value: float | None
    # The condition number field holds a number.
    condition_number: float
    # The collinearity warning field holds a true or false value.
    collinearity_warning: bool
    # The vif threshold field holds a number, with a default.
    vif_threshold: float = 5.0
    # The n dropped field holds a whole number.
    n_dropped: int
    # The caption field holds text, with a default.
    caption: str = "Observational process data: coefficients are associations, not effects of a deliberate change"


# Define SampleSizeIn, a set of named values built on BaseModel.
class SampleSizeIn(BaseModel):
    # The design field holds one of a fixed set of words, with a default.
    design: Literal["two_sample", "one_sample", "paired"] = "two_sample"
    # The sigma field holds a number, with a default.
    sigma: float = Field(allow_inf_nan=False)
    # The delta field holds a number, with a default.
    delta: float = Field(allow_inf_nan=False)
    # The alpha field holds a number, with a default.
    alpha: float = Field(default=0.05, allow_inf_nan=False)
    # The power field holds a number, with a default.
    power: float = Field(default=0.8, allow_inf_nan=False)


# Define SampleSizeOut, a set of named values built on BaseModel.
class SampleSizeOut(BaseModel):
    # The n per group raw field holds a number.
    n_per_group_raw: float
    # The n per group normal field holds a whole number.
    n_per_group_normal: int
    # The n per group exact field holds a whole number.
    n_per_group_exact: int
    # The achieved power field holds a number.
    achieved_power: float
    # The total n field holds a whole number.
    total_n: int
    # The note field holds text, may be empty.
    note: str | None


# Define PowerIn, a set of named values built on BaseModel.
class PowerIn(BaseModel):
    # The design field holds one of a fixed set of words, with a default.
    design: Literal["two_sample", "one_sample", "paired"] = "two_sample"
    # The sigma field holds a number, with a default.
    sigma: float = Field(allow_inf_nan=False)
    # The delta field holds a number, with a default.
    delta: float = Field(allow_inf_nan=False)
    # The alpha field holds a number, with a default.
    alpha: float = Field(default=0.05, allow_inf_nan=False)
    # The n field holds a whole number, with a default.
    n: int = Field(ge=2)


# Define PowerOut, a set of named values built on BaseModel.
class PowerOut(BaseModel):
    # The power field holds a number.
    power: float


# Define VarianceComponentsIn, a set of named values built on BaseModel.
class VarianceComponentsIn(BaseModel):
    # The param id field holds a whole number.
    param_id: int
    # The nesting field holds a list, with a default.
    nesting: list[Literal["day", "subgroup", "machine"]] = Field(min_length=1, max_length=2)
    # The window field holds a WindowIn value.
    window: WindowIn


# Define VcComponentOut, a set of named values built on BaseModel.
class VcComponentOut(BaseModel):
    # The source field holds text.
    source: str
    # The df field holds a whole number.
    df: int
    # The mean square field holds a number, may be empty.
    mean_square: float | None
    # The variance field holds a number.
    variance: float
    # The std dev field holds a number.
    std_dev: float
    # The pct contribution field holds a number.
    pct_contribution: float
    # The clamped at zero field holds a true or false value.
    clamped_at_zero: bool
    # The imprecise field holds a true or false value.
    imprecise: bool


# Define VarianceComponentsOut, a set of named values built on BaseModel.
class VarianceComponentsOut(BaseModel):
    # The balanced field holds a true or false value.
    balanced: bool
    # The method field holds one of a fixed set of words.
    method: Literal["anova", "reml"]
    # The components field holds a list.
    components: list[VcComponentOut]
    # The total variance field holds a number.
    total_variance: float


# Define ParetoRowOut, a set of named values built on BaseModel.
class ParetoRowOut(BaseModel):
    # The category field holds text.
    category: str
    # The value field holds a number.
    value: float
    # The pct field holds a number.
    pct: float
    # The cum pct field holds a number.
    cum_pct: float
    # The is other field holds a true or false value.
    is_other: bool


# Define ParetoOut, a set of named values built on BaseModel.
class ParetoOut(BaseModel):
    # The total field holds a number.
    total: float
    # The weight field holds text.
    weight: str
    # The rows field holds a list.
    rows: list[ParetoRowOut]
    # The vital few field holds a list.
    vital_few: list[str]
    # The empty field holds a true or false value.
    empty: bool
    # The message field holds text, may be empty, with a default.
    message: str | None = None
    # The other larger than top field holds a true or false value, with a default.
    other_larger_than_top: bool = False
    # The volume field holds a number, may be empty, with a default.
    volume: float | None = None
    # The volume missing field holds a true or false value, with a default.
    volume_missing: bool = False
    # The per unit rates field holds a dictionary, may be empty, with a default.
    per_unit_rates: dict[str, float] | None = None
    # The volume note field holds text, may be empty, with a default.
    volume_note: str | None = None
    # The refine categories field holds a true or false value, with a default.
    refine_categories: bool = False
    # The suggestion field holds text, may be empty, with a default.
    suggestion: str | None = None
    # The warnings field holds a list, with a default.
    warnings: list[str] = []
    # The other share field holds a number, may be empty, with a default.
    other_share: float | None = None
    # The other share warning field holds a true or false value, with a default.
    other_share_warning: bool = False
