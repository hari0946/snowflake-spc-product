"""Chart advisor: a data profile plus a rule table. Pure, synchronous, float64, no I/O, no clock.

build_data_profile(df, intent=None) -> dict. df is the CLEANED frame, in time order:
  variable data  (columns VALUE, SUBGROUP_KEY, MACHINE_ID, PRODUCT_ID, MEASURED_AT)  -> data_kind 'variable'
  attribute data (columns SAMPLE_SIZE, DEFECTIVES, [DEFECTS, OPPORTUNITIES], INSPECTED_AT) -> data_kind 'attribute'

Definitions
  n_points   rows in df
  n_min, n_max, n_mode, equal_n    subgroup sizes: row counts per SUBGROUP_KEY (variable data; rows with
             no key are ignored) or the SAMPLE_SIZE values (attribute data). n_mode is the smallest most
             frequent size; equal_n = n_min == n_max. All null when there is nothing to size.
  n_streams  distinct (MACHINE_ID, PRODUCT_ID) pairs (variable data); null for attribute data
  lag1_autocorr   r1 = sum_{t=1}^{n-1}(x_t - mean)(x_{t+1} - mean) / sum_{t=1}^{n}(x_t - mean)^2 on VALUE,
             only when n_points >= 30
  mann_kendall_p  S = sum_{i<j} sign(x_j - x_i); Var(S) = [n(n-1)(2n+5) - sum t(t-1)(2t+5)] / 18 over tie
             groups t; Z = (S - 1)/sqrt(Var) if S > 0, 0 if S = 0, (S + 1)/sqrt(Var) if S < 0; two-sided
             normal p-value
  normality_p     Shapiro-Wilk p-value (scipy.stats.shapiro); above 5000 points an evenly spaced
             deterministic sample of 5000 is used
  skewness        scipy.stats.skew(bias=True)
  expected_count_per_sample   attribute data: mean(SAMPLE_SIZE) * sum(DEFECTIVES) / sum(SAMPLE_SIZE)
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

Predicate = Callable[[Mapping[str, Any]], bool]
Check = Callable[[Mapping[str, Any]], "tuple[bool, str]"]


class AdviceRule(NamedTuple):
    rule_id: str
    priority: int
    predicate: Predicate
    chart_types: tuple[str, ...]
    reason: str
    preconditions: tuple[tuple[str, Check], ...] = ()  # (name, check(profile) -> (passed, detail))


# One entry per advisor row prompt. Lower priority number = shown first.
ADVICE_RULES: list[AdviceRule] = []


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
                               "equal_n": bool(n_min == n_max)}
    else:
        sub = {"n_min": None, "n_max": None, "n_mode": None, "equal_n": None}

    profile: dict[str, Any] = {"data_kind": kind, "intent": intent, "n_points": n_points, **sub}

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
        dd = pd.to_numeric(df["DEFECTIVES"], errors="coerce")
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
    recs: list[dict[str, Any]] = []
    warnings: list[str] = []
    for r in sorted(rules, key=lambda r: (r.priority, r.rule_id)):
        if not r.predicate(profile):
            continue
        pre = []
        for name, check in r.preconditions:
            passed, detail = check(profile)
            pre.append({"name": name, "passed": bool(passed), "detail": detail})
            if not passed:
                warnings.append(f"{r.rule_id}: precondition {name} failed: {detail}")
        recs.append({"rule_id": r.rule_id, "chart_types": list(r.chart_types), "reason": r.reason,
                     "preconditions": pre, "alternatives": list(r.chart_types[1:])})
    return {"recommendations": recs, "warnings": warnings, "rules_version": ADVICE_RULES_VERSION}
