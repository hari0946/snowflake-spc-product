"""Chart advisor: a data profile plus a rule table. Pure, synchronous, float64, no I/O, no clock.

build_data_profile(df, intent=None) -> dict. df is the CLEANED frame, in time order:
  variable data  (columns VALUE, SUBGROUP_KEY, MACHINE_ID, PRODUCT_ID, MEASURED_AT)  -> data_kind 'variable'
  attribute data (columns SAMPLE_SIZE, DEFECTIVES, [DEFECTS, OPPORTUNITIES], INSPECTED_AT) -> data_kind 'attribute'

Definitions
  n_points   rows in df
  n_min, n_max, n_mode, equal_n    subgroup sizes: row counts per SUBGROUP_KEY (variable data; rows with
             no key are ignored) or the SAMPLE_SIZE values (attribute data). n_mode is the smallest most
             frequent size; equal_n = n_max <= 1.10 n_min (the 10 % rule). All null when there is nothing to size.
  n_streams  distinct (MACHINE_ID, PRODUCT_ID) pairs (variable data); null for attribute data
  lag1_autocorr   r1 = sum_{t=1}^{n-1}(x_t - mean)(x_{t+1} - mean) / sum_{t=1}^{n}(x_t - mean)^2 on VALUE,
             only when n_points >= 30
  mann_kendall_p  S = sum_{i<j} sign(x_j - x_i); Var(S) = [n(n-1)(2n+5) - sum t(t-1)(2t+5)] / 18 over tie
             groups t; Z = (S - 1)/sqrt(Var) if S > 0, 0 if S = 0, (S + 1)/sqrt(Var) if S < 0; two-sided
             normal p-value
  normality_p     Shapiro-Wilk p-value (scipy.stats.shapiro); above 5000 points an evenly spaced
             deterministic sample of 5000 is used
  skewness        scipy.stats.skew(bias=True)
  expected_count_per_sample   attribute data: mean(SAMPLE_SIZE) * sum(DEFECTIVES) / sum(SAMPLE_SIZE); with a DEFECTS column (defects per unit) sum(DEFECTS) replaces sum(DEFECTIVES)
Every nullable statistic X has a sibling X_reason_code (null when X has a value). The four VALUE-based
statistics are not defined for attribute data (reason NOT_DEFINED_FOR_ATTRIBUTE_DATA).
"""
import math
from typing import Any, Callable, Mapping, NamedTuple, Sequence

import numpy as np
import pandas as pd
from scipy import stats

# Version of the advice-rule table; the value has not been specified yet -> None.
ADVICE_RULES_VERSION: str | None = None

AUTOCORR_MIN_POINTS = 30
SHAPIRO_MAX_POINTS = 5000

from app.errors import InvalidInput


class ProfileIncomplete(InvalidInput):
    """400 PROFILE_INCOMPLETE: data_kind or n_mode is missing from the profile."""
    code = "PROFILE_INCOMPLETE"


Predicate = Callable[[Mapping[str, Any]], bool]
Check = Callable[[Mapping[str, Any]], "tuple[bool, str]"]


class AdviceRule(NamedTuple):
    rule_id: str
    priority: int
    predicate: Predicate
    chart_types: tuple[str, ...]
    reason: str
    preconditions: tuple[tuple[str, Check], ...] = ()  # (name, check(profile) -> (passed, detail))
    types: Callable[[Mapping[str, Any]], "tuple[str, ...]"] | None = None     # chart types that depend on the profile (replace chart_types)
    notes: Callable[[Mapping[str, Any]], "list[str]"] | None = None           # warnings of the recommendation
    details: Callable[[Mapping[str, Any]], "dict[str, Any]"] | None = None    # numbers of the recommendation (limits, ARLs ...)


ADVICE_RULES: list[AdviceRule] = []        # filled below from app.spc.advisor_rules (priorities as specified: lower number = shown first)


# ---------------------------------------------------------------- statistics (pure)

def lag1_autocorr(x: np.ndarray) -> float | None:
    d = x - x.mean()
    den = float(np.sum(d * d))
    if den == 0.0:
        return None
    return float(np.sum(d[:-1] * d[1:]) / den)


def mann_kendall(x: np.ndarray) -> tuple[float, float, float] | None:
    """(S, Z, two-sided p), or None when Var(S) is 0. O(n log n): S comes from Kendall's tau-b."""
    n = len(x)
    n0 = n * (n - 1) / 2.0
    _, counts = np.unique(x, return_counts=True)
    n1 = float(np.sum(counts * (counts - 1)) / 2.0)
    if n0 - n1 == 0:
        return None
    tau = stats.kendalltau(x, np.arange(n), variant="b").statistic
    s = float(round(tau * math.sqrt((n0 - n1) * n0)))
    t = counts.astype("float64")
    var = (n * (n - 1) * (2 * n + 5) - float(np.sum(t * (t - 1) * (2 * t + 5)))) / 18.0
    if var <= 0:
        return None
    z = 0.0 if s == 0 else (s - 1.0) / math.sqrt(var) if s > 0 else (s + 1.0) / math.sqrt(var)
    return s, z, float(2.0 * stats.norm.sf(abs(z)))


def normality_p(x: np.ndarray) -> float | None:
    if np.ptp(x) == 0:
        return None
    if len(x) > SHAPIRO_MAX_POINTS:
        x = x[np.linspace(0, len(x) - 1, SHAPIRO_MAX_POINTS).round().astype("int64")]
    return float(stats.shapiro(x).pvalue)


def skewness(x: np.ndarray) -> float | None:
    if np.ptp(x) == 0:
        return None
    return float(stats.skew(x, bias=True))


# ---------------------------------------------------------------- profile

def _sizes(df: pd.DataFrame, kind: str) -> np.ndarray:
    if kind == "attribute":
        s = pd.to_numeric(df["SAMPLE_SIZE"], errors="coerce").dropna()
        return s.to_numpy(dtype="float64")
    if "SUBGROUP_KEY" not in df.columns:
        return np.array([], dtype="float64")
    return df["SUBGROUP_KEY"].dropna().value_counts().to_numpy(dtype="float64")


def _value_stats(x: np.ndarray, n_points: int) -> dict[str, Any]:
    out: dict[str, Any] = {}

    def put(name: str, value: float | None, none_reason: str) -> None:
        out[name] = value
        out[name + "_reason_code"] = None if value is not None else none_reason

    if n_points < AUTOCORR_MIN_POINTS:
        put("lag1_autocorr", None, "N_TOO_SMALL")
    else:
        put("lag1_autocorr", lag1_autocorr(x), "ZERO_VARIANCE")
    if n_points < 3:
        put("mann_kendall_p", None, "N_TOO_SMALL")
        put("normality_p", None, "N_TOO_SMALL")
        put("skewness", None, "N_TOO_SMALL")
    else:
        mk = mann_kendall(x)
        put("mann_kendall_p", None if mk is None else mk[2], "ZERO_VARIANCE")
        put("normality_p", normality_p(x), "ZERO_VARIANCE")
        put("skewness", skewness(x), "ZERO_VARIANCE")
    return out


def build_data_profile(df: pd.DataFrame, intent: str | None = None) -> dict[str, Any]:
    if {"SAMPLE_SIZE", "DEFECTIVES"} <= set(df.columns):
        kind, tcol = "attribute", "INSPECTED_AT"
    elif "VALUE" in df.columns:
        kind, tcol = "variable", "MEASURED_AT"
    else:
        raise ValueError("df needs a VALUE column (variable data) or SAMPLE_SIZE and DEFECTIVES (attribute data)")
    if tcol in df.columns:
        df = df.sort_values(tcol, kind="stable")
    n_points = len(df)

    sizes = _sizes(df, kind)
    if len(sizes):
        vals, counts = np.unique(sizes, return_counts=True)
        n_min, n_max = float(sizes.min()), float(sizes.max())
        n_mode = float(vals[counts == counts.max()].min())
        sub: dict[str, Any] = {"n_min": _int(n_min), "n_max": _int(n_max), "n_mode": _int(n_mode),
                               "equal_n": bool(n_max <= 1.10 * n_min)}          # the 10 % rule: sizes within 10 % of the smallest count as equal
    else:
        sub = {"n_min": None, "n_max": None, "n_mode": None, "equal_n": None}

    profile: dict[str, Any] = {"data_kind": kind, "intent": intent, "n_points": n_points, **sub}
    if kind == "attribute":
        profile["attribute_kind"] = "defects" if ("DEFECTS" in df.columns and pd.to_numeric(df["DEFECTS"], errors="coerce").notna().any()) else "defectives"
        profile["n_samples"] = n_points

    if kind == "variable":
        has = {"MACHINE_ID", "PRODUCT_ID"} <= set(df.columns)
        profile["n_streams"] = int(df.groupby(["MACHINE_ID", "PRODUCT_ID"], dropna=False).ngroups) if has and n_points else (0 if has else None)
        profile.update(_value_stats(df["VALUE"].to_numpy(dtype="float64"), n_points))
        profile["expected_count_per_sample"] = None
        profile["expected_count_per_sample_reason_code"] = "NOT_APPLICABLE_FOR_VARIABLE_DATA"
    else:
        profile["n_streams"] = None
        for name in ("lag1_autocorr", "mann_kendall_p", "normality_p", "skewness"):
            profile[name] = None
            profile[name + "_reason_code"] = "NOT_DEFINED_FOR_ATTRIBUTE_DATA"
        ss = pd.to_numeric(df["SAMPLE_SIZE"], errors="coerce")
        dd = pd.to_numeric(df["DEFECTS"] if profile["attribute_kind"] == "defects" else df["DEFECTIVES"], errors="coerce")      # defects per inspection unit, or defectives per sample
        total = float(ss.sum())
        if total > 0:
            profile["expected_count_per_sample"] = float(ss.mean() * float(dd.sum()) / total)
            profile["expected_count_per_sample_reason_code"] = None
        else:
            profile["expected_count_per_sample"] = None
            profile["expected_count_per_sample_reason_code"] = "NO_SAMPLES"
    return profile


def _int(v: float) -> int | float:
    return int(v) if float(v).is_integer() else v


# ---------------------------------------------------------------- advice

def validate_rules(rules: Sequence[AdviceRule]) -> None:
    ids = [r.rule_id for r in rules]
    if len(set(ids)) != len(ids):
        raise ValueError("ADVICE_RULES contains a duplicate rule_id")
    for r in rules:
        if not r.rule_id or not isinstance(r.priority, int) or not callable(r.predicate) or not r.chart_types \
                or not r.reason:
            raise ValueError(f"invalid advice rule {r.rule_id!r}")


def advise(profile: Mapping[str, Any], rules: Sequence[AdviceRule] | None = None) -> dict[str, Any]:
    """Matching rows ordered by (priority, rule_id). alternatives = chart_types after the first.
    A failed precondition does not hide the recommendation; it adds a warning."""
    rules = ADVICE_RULES if rules is None else rules
    missing = [k for k in ("data_kind", "n_mode") if k not in profile or (k == "data_kind" and profile[k] not in ("variable", "attribute", "multivariate", "events", "categories"))]
    if missing:                                      # never default to a chart (I-MR or any other) for a profile that cannot be judged
        raise ProfileIncomplete(f"the data profile lacks or has an invalid {missing}: no recommendation is made")
    recs: list[dict[str, Any]] = []
    warnings: list[str] = list(profile_warnings(profile)) if rules is ADVICE_RULES else []
    for r in sorted(rules, key=lambda r: (r.priority, r.rule_id)):
        if not r.predicate(profile):
            continue
        pre = []
        for name, check in r.preconditions:
            passed, detail = check(profile)
            pre.append({"name": name, "passed": bool(passed), "detail": detail})
            if not passed:
                warnings.append(f"{r.rule_id}: precondition {name} failed: {detail}")
        types = tuple(r.types(profile)) if r.types is not None else tuple(r.chart_types)
        rec_w = list(r.notes(profile)) if r.notes is not None else []
        warnings.extend(f"{r.rule_id}: {w}" for w in rec_w)
        recs.append({"rule_id": r.rule_id, "priority": r.priority, "chart_types": list(types), "reason": r.reason, "preconditions": pre, "alternatives": list(types[1:]),
                     "warnings": rec_w, "details": dict(r.details(profile)) if r.details is not None else {}})
    return {"recommendations": recs, "warnings": warnings, "rules_version": ADVICE_RULES_VERSION}


def profile_warnings(profile: Mapping[str, Any]) -> list[str]:
    """Warnings that belong to the profile, not to one rule: a series too short to judge for autocorrelation, a negative autocorrelation, weak correlations between parameters,
    a lab-QC request on a parameter that is not control material."""
    out = []
    if profile.get("data_kind") == "variable":
        n, r1 = profile.get("n_points", 0), profile.get("lag1_autocorr")
        if 3 <= n < AUTOCORR_MIN_POINTS:
            out.append("autocorrelation not assessed: fewer than 30 points")
        if r1 is not None and r1 < -0.5:
            out.append("lag-1 autocorrelation below -0.5: over-adjustment or alternating streams")
    if profile.get("data_kind") == "multivariate" and (profile.get("max_abs_correlation") or 0) < 0.3:
        out.append("weak correlations: separate univariate charts are recommended; note the combined false-alarm rate of several charts")
    if profile.get("intent") == "tolerate_small_shifts" and profile.get("data_kind") == "variable":
        cp = profile.get("cp")
        from app.spc import advisor_rules as _R
        if cp is not None and cp < _R.cp_threshold(profile):
            out.append(f"CS_ACCEPTANCE refused: Cp {cp:.3g} is below the threshold {_R.cp_threshold(profile):.3g}")
    if profile.get("intent") == "lab_qc" and not profile.get("is_control_material"):
        out.append("lab_qc refused: the parameter is not flagged as control material, so the Westgard rules are not offered")
    if profile.get("intent") == "detect_small_shift" and not profile.get("sigma_available", True):
        out.append("collect a baseline first: no sigma is available yet")
    return out


def _register() -> None:
    from app.spc import advisor_rules as R
    rows = [
        ("CS_LAB_QC", 10, R.p_lab_qc, ("LEVEY_JENNINGS",), "Laboratory control material: Levey-Jennings chart with the Westgard rule set", None, R.n_lab_qc, None),
        ("CS_MSA", 20, R.p_msa, ("TYPE1",), "A new gauge or inspector, or no valid measurement study: qualify the measurement system", R.types_msa, R.n_msa, None),
        ("CS_LOT_ACCEPTANCE", 30, R.p_lot, ("SAMPLING_PLAN_ATTRIBUTE",), "Deciding whether a lot is acceptable: a sampling plan with an OC curve", R.types_lot, R.n_lot, None),
        ("CS_DOE", 40, R.p_doe, ("FACTORIAL_SCREENING",), "Finding which settings matter: a designed experiment with effects plots", R.types_doe, R.n_doe, None),
        ("CS_COMPARE_GROUPS", 50, R.p_compare, ("BOX_PLOT",), "Comparing groups: box plots first, then the test that fits the groups", R.types_compare, R.n_compare, None),
        ("CS_VARIATION_SOURCES", 60, R.p_variation, ("VARIANCE_COMPONENTS", "MULTI_VARI", "THREE_WAY"), "Looking for the biggest source of variation: nested variance components with a multi-vari chart", None, R.n_variation, None),
        ("CS_PARETO", 70, R.p_pareto, ("PARETO",), "Counts by category: a Pareto chart to decide what to fix first", None, R.n_pareto, R.d_pareto),
        ("CS_PRE_CONTROL", 80, R.p_pre_control, ("PRE_CONTROL",), "Set-up checks without calculation: a pre-control chart", R.types_pre_control, R.n_pre_control, R.d_pre_control),
        ("CS_ACCEPTANCE", 90, R.p_acceptance, ("MODIFIED",), "A highly capable process that tolerates small shifts: a modified-limits (acceptance) chart", None, R.n_acceptance, R.d_acceptance),
        ("CS_DEMERIT", 100, R.p_demerit, ("DEMERIT", "C_CHART"), "Defects of different seriousness: a demerit chart, with a separate chart for critical defects", R.types_demerit, R.n_demerit, R.d_demerit),
        ("CS_SMALL_SHIFT", 110, R.p_small_shift, ("EWMA", "CUSUM"), "Small shifts matter: EWMA or CUSUM", None, R.n_small_shift, R.d_small_shift),
        ("CS_TREND", 200, R.p_trend, ("TREND",), "A process that drifts on purpose: a trend (regression) chart", None, R.n_trend, R.d_trend),
        ("CS_AUTOCORRELATED", 210, R.p_autocorrelated, ("RESIDUAL_AR1",), "Autocorrelated readings: a residual, prediction or overall-sigma chart", R.types_autocorrelated, R.n_autocorrelated, None),
        ("CS_MULTIVARIATE", 220, R.p_multivariate, ("T2_INDIVIDUAL",), "Several related parameters: a multivariate chart", R.types_multivariate, R.n_multivariate, R.d_multivariate),
        ("CS_SHORT_RUN", 230, R.p_short_run, ("Z_MR",), "Many products in short runs: a short-run Z-MR chart", R.types_short_run, R.n_short_run, None),
        ("CS_RARE_EVENT", 240, R.p_rare, ("G_CHART",), "Very rare events: a G chart (count between) or T chart (time between)", R.types_rare, R.n_rare, R.d_rare),
        ("CS_NON_NORMAL", 250, R.p_non_normal, ("BOX_COX_IMR",), "Skewed measurements: transform the data or use percentile-based limits", R.types_non_normal, R.n_non_normal, None),
        ("CS_XBAR_VARIABLE_N", 300, R.p_xbar_variable_n, ("XBAR_S_VARIABLE",), "Subgroups of different sizes: X-bar and S with limits for each size", R.types_xbar_variable_n, R.n_xbar_variable_n, R.d_xbar_variable_n),
        ("CS_XBAR_S", 310, R.p_xbar_s, ("XBAR_S",), "Subgroups of 9 or more: X-bar and S", None, R.n_xbar_s, R.d_xbar_s),
        ("CS_XBAR_R", 320, R.p_xbar_r, ("XBAR_R", "XBAR_S"), "Subgroups of 2 to 8: X-bar and R (X-bar and S as the alternative)", None, R.n_xbar_r, R.d_xbar_r),
        ("CS_INDIVIDUALS", 330, R.p_individuals, ("I_MR",), "One reading at a time: an individuals and moving-range chart", None, R.n_individuals, R.d_individuals),
        ("CS_P_CHART", 400, R.p_p_chart, ("P_CHART",), "Good-or-bad counts, sample size varies: a P chart", R.types_p_chart, R.n_attr, None),
        ("CS_NP_CHART", 410, R.p_np_chart, ("NP_CHART", "P_CHART"), "Good-or-bad counts, same sample size: an NP chart", R.types_np_chart, R.n_np_chart, R.d_np_chart),
        ("CS_U_CHART", 420, R.p_u_chart, ("U_CHART",), "Several defects per unit, size varies: a U chart", R.types_u_chart, R.n_attr, R.d_u_chart),
        ("CS_C_CHART", 430, R.p_c_chart, ("C_CHART",), "Several defects per unit, same size: a C chart", R.types_c_chart, R.n_c_chart, R.d_c_chart),
    ]
    pre = {"CS_DOE": (("gauge_status", R.pre_doe_gauge),)}
    ADVICE_RULES.clear()
    for rid, prio, pred, types, reason, tf, nf, df in rows:
        ADVICE_RULES.append(AdviceRule(rid, prio, pred, types, reason, pre.get(rid, ()), tf, nf, df))
    validate_rules(ADVICE_RULES)


_register()
ADVICE_RULES_VERSION = "v1"
