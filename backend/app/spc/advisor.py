# Start of the file description: the chart advisor looks at a profile of the data and picks charts from a table of rules.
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
# Import math, for square roots and other number functions.
import math
# Import types used to describe values and functions.
from typing import Any, Callable, Mapping, NamedTuple, Sequence

# Import numpy, a library for number calculations.
import numpy as np
# Import pandas, a library for working with tables of data.
import pandas as pd
# Import the statistics tools from scipy.
from scipy import stats

# Version of the advice-rule table; the value has not been specified yet -> None.
# The version of the advice rules; it has no value yet, so it is empty.
ADVICE_RULES_VERSION: str | None = None

# The smallest number of points for which autocorrelation is calculated.
AUTOCORR_MIN_POINTS = 30
# The largest number of points for the normality test; more are sampled.
SHAPIRO_MAX_POINTS = 5000

# Import the error for bad input.
from app.errors import InvalidInput


# Define the error for an incomplete data profile.
class ProfileIncomplete(InvalidInput):
    # Description text: it is raised when the profile misses the data kind or the usual subgroup size.
    """400 PROFILE_INCOMPLETE: data_kind or n_mode is missing from the profile."""
    # Its code is PROFILE_INCOMPLETE.
    code = "PROFILE_INCOMPLETE"


# Define a type name for a function that says whether a rule applies to a profile.
Predicate = Callable[[Mapping[str, Any]], bool]
# Define a type name for a function that checks a condition and gives a reason.
Check = Callable[[Mapping[str, Any]], "tuple[bool, str]"]


# Define one advice rule as a small record.
class AdviceRule(NamedTuple):
    # The id of the rule.
    rule_id: str
    # The priority; a lower number is shown first.
    priority: int
    # The function that says whether the rule applies.
    predicate: Predicate
    # The chart types the rule recommends.
    chart_types: tuple[str, ...]
    # The reason shown to the user.
    reason: str
    # The conditions that must hold, each with a name and a check function.
    preconditions: tuple[tuple[str, Check], ...] = ()  # (name, check(profile) -> (passed, detail))
    # An optional function that picks the chart types from the profile.
    types: Callable[[Mapping[str, Any]], "tuple[str, ...]"] | None = None     # chart types that depend on the profile (replace chart_types)
    # An optional function that gives warnings for the recommendation.
    notes: Callable[[Mapping[str, Any]], "list[str]"] | None = None           # warnings of the recommendation
    # An optional function that gives numbers for the recommendation.
    details: Callable[[Mapping[str, Any]], "dict[str, Any]"] | None = None    # numbers of the recommendation (limits, ARLs ...)


# The list of rules; it is filled below from the advisor rules file.
ADVICE_RULES: list[AdviceRule] = []        # filled below from app.spc.advisor_rules (priorities as specified: lower number = shown first)


# ---------------------------------------------------------------- statistics (pure)

# Define the function that calculates the lag-1 autocorrelation.
def lag1_autocorr(x: np.ndarray) -> float | None:
    # Subtract the mean from every value.
    d = x - x.mean()
    # Calculate the sum of squares of those differences.
    den = float(np.sum(d * d))
    # If the sum is zero, do the next line.
    if den == 0.0:
        # Return nothing, because all values are equal.
        return None
    # Return the lag-1 autocorrelation.
    return float(np.sum(d[:-1] * d[1:]) / den)


# Define the function that calculates the Mann-Kendall trend test.
def mann_kendall(x: np.ndarray) -> tuple[float, float, float] | None:
    # Description text: it returns S, Z and the two-sided p value, or nothing when the variance is zero.
    """(S, Z, two-sided p), or None when Var(S) is 0. O(n log n): S comes from Kendall's tau-b."""
    # Count the values.
    n = len(x)
    # Work out the number of pairs.
    n0 = n * (n - 1) / 2.0
    # Count how many times each value appears.
    _, counts = np.unique(x, return_counts=True)
    # Count the tied pairs.
    n1 = float(np.sum(counts * (counts - 1)) / 2.0)
    # If every pair is tied, do the next line.
    if n0 - n1 == 0:
        # Return nothing.
        return None
    # Calculate Kendall's tau between the values and their order.
    tau = stats.kendalltau(x, np.arange(n), variant="b").statistic
    # Turn the tau into the S statistic.
    s = float(round(tau * math.sqrt((n0 - n1) * n0)))
    # Turn the counts into decimal numbers.
    t = counts.astype("float64")
    # Calculate the variance of S, correcting for ties.
    var = (n * (n - 1) * (2 * n + 5) - float(np.sum(t * (t - 1) * (2 * t + 5)))) / 18.0
    # If the variance is zero or less, do the next line.
    if var <= 0:
        # Return nothing.
        return None
    # Calculate Z from S and the variance, with the continuity correction.
    z = 0.0 if s == 0 else (s - 1.0) / math.sqrt(var) if s > 0 else (s + 1.0) / math.sqrt(var)
    # Return S, Z and the two-sided p value.
    return s, z, float(2.0 * stats.norm.sf(abs(z)))


# Define the function that calculates the normality p value.
def normality_p(x: np.ndarray) -> float | None:
    # If all values are equal, do the next line.
    if np.ptp(x) == 0:
        # Return nothing.
        return None
    # If there are too many values for the test, do the next line.
    if len(x) > SHAPIRO_MAX_POINTS:
        # Take an evenly spaced sample of 5000 values.
        x = x[np.linspace(0, len(x) - 1, SHAPIRO_MAX_POINTS).round().astype("int64")]
    # Return the Shapiro-Wilk p value.
    return float(stats.shapiro(x).pvalue)


# Define the function that calculates the skewness.
def skewness(x: np.ndarray) -> float | None:
    # If all values are equal, do the next line.
    if np.ptp(x) == 0:
        # Return nothing.
        return None
    # Return the skewness.
    return float(stats.skew(x, bias=True))


# ---------------------------------------------------------------- profile

# Define a helper that finds the sizes of the subgroups or samples.
def _sizes(df: pd.DataFrame, kind: str) -> np.ndarray:
    # If the data is attribute data, do the next lines.
    if kind == "attribute":
        # Read the sample sizes as numbers and drop the empty ones.
        s = pd.to_numeric(df["SAMPLE_SIZE"], errors="coerce").dropna()
        # Return them as an array.
        return s.to_numpy(dtype="float64")
    # If the data has no subgroup key, do the next line.
    if "SUBGROUP_KEY" not in df.columns:
        # Return an empty array.
        return np.array([], dtype="float64")
    # Return the number of rows in each subgroup.
    return df["SUBGROUP_KEY"].dropna().value_counts().to_numpy(dtype="float64")


# Define a helper that calculates the statistics of the values.
def _value_stats(x: np.ndarray, n_points: int) -> dict[str, Any]:
    # Start an empty answer.
    out: dict[str, Any] = {}

    # Define a small helper that stores a value and its reason code.
    def put(name: str, value: float | None, none_reason: str) -> None:
        # Store the value.
        out[name] = value
        # Store the reason code, which is empty if the value exists.
        out[name + "_reason_code"] = None if value is not None else none_reason

    # If there are too few points for autocorrelation, do the next line.
    if n_points < AUTOCORR_MIN_POINTS:
        # Store no autocorrelation, with the reason that there are too few points.
        put("lag1_autocorr", None, "N_TOO_SMALL")
    # Otherwise do the next line.
    else:
        # Store the autocorrelation, with the reason zero variance if it is empty.
        put("lag1_autocorr", lag1_autocorr(x), "ZERO_VARIANCE")
    # If there are fewer than 3 points, do the next lines.
    if n_points < 3:
        # Store no trend p value, because there are too few points.
        put("mann_kendall_p", None, "N_TOO_SMALL")
        # Store no normality p value, because there are too few points.
        put("normality_p", None, "N_TOO_SMALL")
        # Store no skewness, because there are too few points.
        put("skewness", None, "N_TOO_SMALL")
    # Otherwise do the next lines.
    else:
        # Calculate the trend test.
        mk = mann_kendall(x)
        # Store the trend p value.
        put("mann_kendall_p", None if mk is None else mk[2], "ZERO_VARIANCE")
        # Store the normality p value.
        put("normality_p", normality_p(x), "ZERO_VARIANCE")
        # Store the skewness.
        put("skewness", skewness(x), "ZERO_VARIANCE")
    # Return the statistics.
    return out


# Define the function that builds the profile of the data.
def build_data_profile(df: pd.DataFrame, intent: str | None = None) -> dict[str, Any]:
    # If the table has sample size and defective columns, do the next line.
    if {"SAMPLE_SIZE", "DEFECTIVES"} <= set(df.columns):
        # It is attribute data, and its time column is INSPECTED_AT.
        kind, tcol = "attribute", "INSPECTED_AT"
    # Otherwise, if it has a VALUE column, do the next line.
    elif "VALUE" in df.columns:
        # It is variable data, and its time column is MEASURED_AT.
        kind, tcol = "variable", "MEASURED_AT"
    # Otherwise the data cannot be used.
    else:
        # Raise an error that says which columns are needed.
        raise ValueError("df needs a VALUE column (variable data) or SAMPLE_SIZE and DEFECTIVES (attribute data)")
    # If the time column exists, do the next line.
    if tcol in df.columns:
        # Sort the rows by time.
        df = df.sort_values(tcol, kind="stable")
    # Count the points.
    n_points = len(df)

    # Find the sizes of the subgroups or samples.
    sizes = _sizes(df, kind)
    # If there are any sizes, do the next lines.
    if len(sizes):
        # Count how often each size appears.
        vals, counts = np.unique(sizes, return_counts=True)
        # Find the smallest and the largest size.
        n_min, n_max = float(sizes.min()), float(sizes.max())
        # Find the most common size, taking the smallest if there is a tie.
        n_mode = float(vals[counts == counts.max()].min())
        # Store the smallest, largest and most common size.
        sub: dict[str, Any] = {"n_min": _int(n_min), "n_max": _int(n_max), "n_mode": _int(n_mode),
                               # Store whether the sizes are equal, using the 10 percent rule.
                               "equal_n": bool(n_max <= 1.10 * n_min)}          # the 10 % rule: sizes within 10 % of the smallest count as equal
    # Otherwise there are no sizes.
    else:
        # Store empty sizes.
        sub = {"n_min": None, "n_max": None, "n_mode": None, "equal_n": None}

    # Start the profile with the data kind, the intent, the number of points and the sizes.
    profile: dict[str, Any] = {"data_kind": kind, "intent": intent, "n_points": n_points, **sub}
    # If the data is attribute data, do the next lines.
    if kind == "attribute":
        # Store whether the counts are defects or defectives.
        profile["attribute_kind"] = "defects" if ("DEFECTS" in df.columns and pd.to_numeric(df["DEFECTS"], errors="coerce").notna().any()) else "defectives"
        # Store the number of samples.
        profile["n_samples"] = n_points

    # If the data is variable data, do the next lines.
    if kind == "variable":
        # Check whether the machine and product columns exist.
        has = {"MACHINE_ID", "PRODUCT_ID"} <= set(df.columns)
        # Count the different machine and product pairs.
        profile["n_streams"] = int(df.groupby(["MACHINE_ID", "PRODUCT_ID"], dropna=False).ngroups) if has and n_points else (0 if has else None)
        # Add the statistics of the values.
        profile.update(_value_stats(df["VALUE"].to_numpy(dtype="float64"), n_points))
        # There is no expected count for variable data.
        profile["expected_count_per_sample"] = None
        # Give the reason that it does not apply.
        profile["expected_count_per_sample_reason_code"] = "NOT_APPLICABLE_FOR_VARIABLE_DATA"
    # Otherwise the data is attribute data.
    else:
        # There are no streams for attribute data.
        profile["n_streams"] = None
        # Go through the statistics that only apply to variable data.
        for name in ("lag1_autocorr", "mann_kendall_p", "normality_p", "skewness"):
            # Store no value.
            profile[name] = None
            # Store the reason that it does not apply to attribute data.
            profile[name + "_reason_code"] = "NOT_DEFINED_FOR_ATTRIBUTE_DATA"
        # Read the sample sizes as numbers.
        ss = pd.to_numeric(df["SAMPLE_SIZE"], errors="coerce")
        # Read the defects or the defectives as numbers.
        dd = pd.to_numeric(df["DEFECTS"] if profile["attribute_kind"] == "defects" else df["DEFECTIVES"], errors="coerce")      # defects per inspection unit, or defectives per sample
        # Add up the sample sizes.
        total = float(ss.sum())
        # If the total is above zero, do the next lines.
        if total > 0:
            # Calculate the expected count per sample.
            profile["expected_count_per_sample"] = float(ss.mean() * float(dd.sum()) / total)
            # Store no reason.
            profile["expected_count_per_sample_reason_code"] = None
        # Otherwise do the next lines.
        else:
            # Store no expected count.
            profile["expected_count_per_sample"] = None
            # Store the reason that there are no samples.
            profile["expected_count_per_sample_reason_code"] = "NO_SAMPLES"
    # Return the profile.
    return profile


# Define a helper that turns a whole number given as a decimal into an integer.
def _int(v: float) -> int | float:
    # Return an integer if the number has no decimals, otherwise keep it.
    return int(v) if float(v).is_integer() else v


# ---------------------------------------------------------------- advice

# Define the function that checks the list of rules.
def validate_rules(rules: Sequence[AdviceRule]) -> None:
    # Collect the ids of the rules.
    ids = [r.rule_id for r in rules]
    # If any id appears twice, do the next line.
    if len(set(ids)) != len(ids):
        # Raise an error because rule ids must be unique.
        raise ValueError("ADVICE_RULES contains a duplicate rule_id")
    # Go through each rule.
    for r in rules:
        # If the rule has no id, a bad priority, a predicate that cannot be called, or no chart types, do the next line.
        if not r.rule_id or not isinstance(r.priority, int) or not callable(r.predicate) or not r.chart_types \
                or not r.reason:
            # Raise an error that names the invalid rule.
            raise ValueError(f"invalid advice rule {r.rule_id!r}")


# Define the function that gives advice for a profile.
def advise(profile: Mapping[str, Any], rules: Sequence[AdviceRule] | None = None) -> dict[str, Any]:
    # Description text: it returns the matching rules ordered by priority, and the other chart types are alternatives.
    """Matching rows ordered by (priority, rule_id). alternatives = chart_types after the first.
    A failed precondition does not hide the recommendation; it adds a warning."""
    # Use the standard rules if none were given.
    rules = ADVICE_RULES if rules is None else rules
    # Find the required profile fields that are missing or invalid.
    missing = [k for k in ("data_kind", "n_mode") if k not in profile or (k == "data_kind" and profile[k] not in ("variable", "attribute", "multivariate", "events", "categories"))]
    # If any are missing, do the next line.
    if missing:                                      # never default to a chart (I-MR or any other) for a profile that cannot be judged
        # Refuse, because no chart should be guessed for an unclear profile.
        raise ProfileIncomplete(f"the data profile lacks or has an invalid {missing}: no recommendation is made")
    # Start an empty list of recommendations.
    recs: list[dict[str, Any]] = []
    # Start the warnings with those of the profile (only for the standard rules).
    warnings: list[str] = list(profile_warnings(profile)) if rules is ADVICE_RULES else []
    # Go through the rules in order of priority and id.
    for r in sorted(rules, key=lambda r: (r.priority, r.rule_id)):
        # If the rule does not apply to the profile, do the next line.
        if not r.predicate(profile):
            # Skip it.
            continue
        # Start an empty list of checks.
        pre = []
        # Go through each condition of the rule.
        for name, check in r.preconditions:
            # Run the check.
            passed, detail = check(profile)
            # Add its name, result and detail to the list.
            pre.append({"name": name, "passed": bool(passed), "detail": detail})
            # If the check failed, do the next line.
            if not passed:
                # Add a warning; the recommendation stays.
                warnings.append(f"{r.rule_id}: precondition {name} failed: {detail}")
        # Pick the chart types, either from the profile or from the rule.
        types = tuple(r.types(profile)) if r.types is not None else tuple(r.chart_types)
        # Collect the warnings of the rule.
        rec_w = list(r.notes(profile)) if r.notes is not None else []
        # Add them to the warnings of the answer, with the rule id in front.
        warnings.extend(f"{r.rule_id}: {w}" for w in rec_w)
        # Add the recommendation with its rule id, priority, chart types and reason.
        recs.append({"rule_id": r.rule_id, "priority": r.priority, "chart_types": list(types), "reason": r.reason, "preconditions": pre, "alternatives": list(types[1:]),
                     # Add the checks, the warnings and the details of the rule.
                     "warnings": rec_w, "details": dict(r.details(profile)) if r.details is not None else {}})
    # Return the recommendations, the warnings and the rule version.
    return {"recommendations": recs, "warnings": warnings, "rules_version": ADVICE_RULES_VERSION}


# Define the function that gives the warnings that belong to the profile.
def profile_warnings(profile: Mapping[str, Any]) -> list[str]:
    # Description text: warnings about short series, negative autocorrelation, weak correlations and lab requests.
    """Warnings that belong to the profile, not to one rule: a series too short to judge for autocorrelation, a negative autocorrelation, weak correlations between parameters,
    a lab-QC request on a parameter that is not control material."""
    # Start an empty list of warnings.
    out = []
    # If the data is variable data, do the next lines.
    if profile.get("data_kind") == "variable":
        # Read the number of points and the autocorrelation.
        n, r1 = profile.get("n_points", 0), profile.get("lag1_autocorr")
        # If there are 3 or more points but fewer than 30, do the next line.
        if 3 <= n < AUTOCORR_MIN_POINTS:
            # Warn that autocorrelation was not assessed.
            out.append("autocorrelation not assessed: fewer than 30 points")
        # If the autocorrelation is below minus 0.5, do the next line.
        if r1 is not None and r1 < -0.5:
            # Warn about over-adjustment or alternating streams.
            out.append("lag-1 autocorrelation below -0.5: over-adjustment or alternating streams")
    # If the data has several parameters whose correlations are weak, do the next line.
    if profile.get("data_kind") == "multivariate" and (profile.get("max_abs_correlation") or 0) < 0.3:
        # Warn that separate charts are recommended.
        out.append("weak correlations: separate univariate charts are recommended; note the combined false-alarm rate of several charts")
    # If the intent is to tolerate small shifts, do the next lines.
    if profile.get("intent") == "tolerate_small_shifts" and profile.get("data_kind") == "variable":
        # Read the Cp of the profile.
        cp = profile.get("cp")
        # Import the advisor rules here, where they are needed.
        from app.spc import advisor_rules as _R
        # If Cp is below the threshold, do the next line.
        if cp is not None and cp < _R.cp_threshold(profile):
            # Warn that the acceptance chart is refused.
            out.append(f"CS_ACCEPTANCE refused: Cp {cp:.3g} is below the threshold {_R.cp_threshold(profile):.3g}")
    # If the intent is lab quality control but the parameter is not control material, do the next line.
    if profile.get("intent") == "lab_qc" and not profile.get("is_control_material"):
        # Warn that the Westgard rules are not offered.
        out.append("lab_qc refused: the parameter is not flagged as control material, so the Westgard rules are not offered")
    # If the intent is to detect a small shift but there is no sigma yet, do the next line.
    if profile.get("intent") == "detect_small_shift" and not profile.get("sigma_available", True):
        # Warn that a baseline must be collected first.
        out.append("collect a baseline first: no sigma is available yet")
    # Return the list of warnings.
    return out


# Define the function that fills the list of rules.
def _register() -> None:
    # Import the advisor rules here, where they are needed.
    from app.spc import advisor_rules as R
    # Start the table of rules; each row has an id, priority, predicate, chart types, reason and helper functions.
    rows = [
        # Rule for laboratory control material: a Levey-Jennings chart.
        ("CS_LAB_QC", 10, R.p_lab_qc, ("LEVEY_JENNINGS",), "Laboratory control material: Levey-Jennings chart with the Westgard rule set", None, R.n_lab_qc, None),
        # Rule for a new gauge or no valid study: qualify the measurement system.
        ("CS_MSA", 20, R.p_msa, ("TYPE1",), "A new gauge or inspector, or no valid measurement study: qualify the measurement system", R.types_msa, R.n_msa, None),
        # Rule for deciding on a lot: a sampling plan.
        ("CS_LOT_ACCEPTANCE", 30, R.p_lot, ("SAMPLING_PLAN_ATTRIBUTE",), "Deciding whether a lot is acceptable: a sampling plan with an OC curve", R.types_lot, R.n_lot, None),
        # Rule for finding which settings matter: a designed experiment.
        ("CS_DOE", 40, R.p_doe, ("FACTORIAL_SCREENING",), "Finding which settings matter: a designed experiment with effects plots", R.types_doe, R.n_doe, None),
        # Rule for comparing groups: box plots.
        ("CS_COMPARE_GROUPS", 50, R.p_compare, ("BOX_PLOT",), "Comparing groups: box plots first, then the test that fits the groups", R.types_compare, R.n_compare, None),
        # Rule for looking for the biggest source of variation.
        ("CS_VARIATION_SOURCES", 60, R.p_variation, ("VARIANCE_COMPONENTS", "MULTI_VARI", "THREE_WAY"), "Looking for the biggest source of variation: nested variance components with a multi-vari chart", None, R.n_variation, None),
        # Rule for counts by category: a Pareto chart.
        ("CS_PARETO", 70, R.p_pareto, ("PARETO",), "Counts by category: a Pareto chart to decide what to fix first", None, R.n_pareto, R.d_pareto),
        # Rule for set-up checks without calculation: a pre-control chart.
        ("CS_PRE_CONTROL", 80, R.p_pre_control, ("PRE_CONTROL",), "Set-up checks without calculation: a pre-control chart", R.types_pre_control, R.n_pre_control, R.d_pre_control),
        # Rule for a highly capable process: a modified-limits chart.
        ("CS_ACCEPTANCE", 90, R.p_acceptance, ("MODIFIED",), "A highly capable process that tolerates small shifts: a modified-limits (acceptance) chart", None, R.n_acceptance, R.d_acceptance),
        # Rule for defects of different seriousness: a demerit chart.
        ("CS_DEMERIT", 100, R.p_demerit, ("DEMERIT", "C_CHART"), "Defects of different seriousness: a demerit chart, with a separate chart for critical defects", R.types_demerit, R.n_demerit, R.d_demerit),
        # Rule for small shifts: EWMA or CUSUM.
        ("CS_SMALL_SHIFT", 110, R.p_small_shift, ("EWMA", "CUSUM"), "Small shifts matter: EWMA or CUSUM", None, R.n_small_shift, R.d_small_shift),
        # Rule for a process that drifts on purpose: a trend chart.
        ("CS_TREND", 200, R.p_trend, ("TREND",), "A process that drifts on purpose: a trend (regression) chart", None, R.n_trend, R.d_trend),
        # Rule for autocorrelated readings: a residual chart.
        ("CS_AUTOCORRELATED", 210, R.p_autocorrelated, ("RESIDUAL_AR1",), "Autocorrelated readings: a residual, prediction or overall-sigma chart", R.types_autocorrelated, R.n_autocorrelated, None),
        # Rule for several related parameters: a multivariate chart.
        ("CS_MULTIVARIATE", 220, R.p_multivariate, ("T2_INDIVIDUAL",), "Several related parameters: a multivariate chart", R.types_multivariate, R.n_multivariate, R.d_multivariate),
        # Rule for many products in short runs: a short-run chart.
        ("CS_SHORT_RUN", 230, R.p_short_run, ("Z_MR",), "Many products in short runs: a short-run Z-MR chart", R.types_short_run, R.n_short_run, None),
        # Rule for very rare events: a G or T chart.
        ("CS_RARE_EVENT", 240, R.p_rare, ("G_CHART",), "Very rare events: a G chart (count between) or T chart (time between)", R.types_rare, R.n_rare, R.d_rare),
        # Rule for skewed measurements: transform the data or use percentile limits.
        ("CS_NON_NORMAL", 250, R.p_non_normal, ("BOX_COX_IMR",), "Skewed measurements: transform the data or use percentile-based limits", R.types_non_normal, R.n_non_normal, None),
        # Rule for subgroups of different sizes: X-bar and S with limits for each size.
        ("CS_XBAR_VARIABLE_N", 300, R.p_xbar_variable_n, ("XBAR_S_VARIABLE",), "Subgroups of different sizes: X-bar and S with limits for each size", R.types_xbar_variable_n, R.n_xbar_variable_n, R.d_xbar_variable_n),
        # Rule for subgroups of 9 or more: X-bar and S.
        ("CS_XBAR_S", 310, R.p_xbar_s, ("XBAR_S",), "Subgroups of 9 or more: X-bar and S", None, R.n_xbar_s, R.d_xbar_s),
        # Rule for subgroups of 2 to 8: X-bar and R.
        ("CS_XBAR_R", 320, R.p_xbar_r, ("XBAR_R", "XBAR_S"), "Subgroups of 2 to 8: X-bar and R (X-bar and S as the alternative)", None, R.n_xbar_r, R.d_xbar_r),
        # Rule for one reading at a time: an individuals and moving range chart.
        ("CS_INDIVIDUALS", 330, R.p_individuals, ("I_MR",), "One reading at a time: an individuals and moving-range chart", None, R.n_individuals, R.d_individuals),
        # Rule for good-or-bad counts with varying sample size: a P chart.
        ("CS_P_CHART", 400, R.p_p_chart, ("P_CHART",), "Good-or-bad counts, sample size varies: a P chart", R.types_p_chart, R.n_attr, None),
        # Rule for good-or-bad counts with the same sample size: an NP chart.
        ("CS_NP_CHART", 410, R.p_np_chart, ("NP_CHART", "P_CHART"), "Good-or-bad counts, same sample size: an NP chart", R.types_np_chart, R.n_np_chart, R.d_np_chart),
        # Rule for defects per unit with varying size: a U chart.
        ("CS_U_CHART", 420, R.p_u_chart, ("U_CHART",), "Several defects per unit, size varies: a U chart", R.types_u_chart, R.n_attr, R.d_u_chart),
        # Rule for defects per unit with the same size: a C chart.
        ("CS_C_CHART", 430, R.p_c_chart, ("C_CHART",), "Several defects per unit, same size: a C chart", R.types_c_chart, R.n_c_chart, R.d_c_chart),
    ]
    # The extra preconditions of the rules; the designed experiment rule needs a gauge check.
    pre = {"CS_DOE": (("gauge_status", R.pre_doe_gauge),)}
    # Empty the list of rules.
    ADVICE_RULES.clear()
    # Go through each row of the table.
    for rid, prio, pred, types, reason, tf, nf, df in rows:
        # Make a rule from the row and add it to the list.
        ADVICE_RULES.append(AdviceRule(rid, prio, pred, types, reason, pre.get(rid, ()), tf, nf, df))
    # Check that the list of rules is valid.
    validate_rules(ADVICE_RULES)


# Fill the list of rules once, when this file is imported.
_register()
# Set the version of the rules to "v1".
ADVICE_RULES_VERSION = "v1"
