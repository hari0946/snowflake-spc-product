# Import datetime, used for the start and end times of reading windows.
from datetime import datetime

# Import numpy, the maths library for lists of numbers.
import numpy as np
# Import pandas, the table library used for readings and time stamps.
import pandas as pd
# Import the statistics tools from scipy, such as the normality test.
from scipy import stats

# Import the executor that runs heavy calculations away from the main thread.
from app import executor
# Import repo, the helper that reads data from the database.
from app.db import repo
# Import the custom errors this file raises when the request or the data is wrong.
from app.errors import InsufficientData, InvalidInput, OverlappingGroups, PairingKeyRequired, ParameterNotFound, PreconditionFailed, TargetRequired
# Import a helper that builds a chart setting with no subgroups.
from app.services.basic_stats import _no_subgroups
# Import a helper that turns a value into a float, or None when it is missing.
from app.services.capability import _num
# Import Outcome, the standard wrapper for a result sent back to the API.
from app.services.charts import Outcome
# Import the function that loads the readings for a parameter.
from app.services.measurements import load_measurements
# Import the hypothesis test formulas under the short name inf.
from app.spc import inference as inf


# Define a helper that removes the time zone from a date and time.
def _n(dt):
    # Return the date without a time zone if it had one, otherwise return it unchanged.
    return dt.replace(tzinfo=None) if dt.tzinfo else dt


# Define an async helper that runs a calculation without blocking the server.
async def _run(fn, *a, **k):
    # Start a try block so a calculation error can be caught.
    try:
        # Run the function in the executor and return its result.
        return await executor.run_light(fn, *a, **k)
    # Catch a ValueError raised by the maths code.
    except ValueError as e:
        # Turn it into the app's own invalid input error with the same message.
        raise InvalidInput(str(e)) from None


# Define an async function that loads and sorts the readings of one parameter.
async def _load(param_id, window, machine_id=None, product_id=None):
    # Check whether the parameter row does not exist in the database.
    if (await repo.fetch_parameter(param_id)).row is None:
        # If so, stop with a parameter not found error.
        raise ParameterNotFound(param_id)
    # Load the readings for the window, machine and product, with no subgroups.
    m = await load_measurements(_no_subgroups(param_id), _n(window.from_), _n(window.to), machine_id, product_id)
    # Sort the readings by time and ID and renumber the rows.
    f = m.frame.sort_values(["MEASURED_AT", "MEASUREMENT_ID"], kind="stable").reset_index(drop=True)
    # Return the loaded data and the sorted table.
    return m, f


# Define a helper that takes the readings out of a table.
def _vals(f):
    # Return the VALUE column as a list of decimal numbers.
    return f["VALUE"].to_numpy(dtype="float64")


# Define an async function that loads the readings for one test group.
async def _group_values(param_id, g):
    # Load the readings using the group's window, machine and product.
    m, f = await _load(param_id, g.window, g.machine_id, g.product_id)
    # Return the loaded data and the table.
    return m, f


# Define a helper that adds up the row counts of several groups.
def _merge_counts(*cs):
    # Explain in a note that bad readings dropped from either group are counted once in the total.
    """The counts of every group added together (a NaN / Inf reading dropped from either group is counted once)."""
    # Drop the groups that have no counts.
    cs = [c for c in cs if c is not None]
    # Check whether nothing is left.
    if not cs:
        # If so, return None.
        return None
    # Import the counts class used to track how many readings were kept or dropped.
    from app.spc.prepare import PrepareCounts
    # Build one counts object by adding each field across all groups.
    return PrepareCounts(*[sum(getattr(c, f) for c in cs) for f in PrepareCounts.__dataclass_fields__])


# Define a helper that stops the test if the two groups share readings.
def _check_overlap(fa, fb):
    # Find the reading IDs that appear in both groups.
    shared = set(fa["MEASUREMENT_ID"]) & set(fb["MEASUREMENT_ID"])
    # Check whether any are shared.
    if shared:
        # If so, stop with an error saying how many readings are in both groups.
        raise OverlappingGroups(f"the two groups overlap: {len(shared)} readings are in both")


# Define a helper that checks whether any group looks non-normal.
def _non_normal(*arrs) -> bool:
    # Loop over each list of values.
    for a in arrs:
        # Check that the list has at least 3 values, they vary, and the Shapiro test rejects normality.
        if len(a) >= 3 and np.ptp(a) > 0 and stats.shapiro(a).pvalue < 0.05:
            # If so, report non-normal.
            return True
    # If no list failed the check, report normal.
    return False


# Define the one-sample t-test, which compares the average with a given value.
async def one_sample(req) -> Outcome:
    # Take the comparison value mu0 from the request.
    mu0 = req.mu0
    # Check whether none was given.
    if mu0 is None:
        # If so, use the parameter's target as the comparison value.
        mu0 = _num(((await repo.fetch_parameter(req.param_id)).row or {}).get("TARGET"))
        # Check whether the target is also missing.
        if mu0 is None:
            # If so, stop with an error because there is nothing to compare with.
            raise TargetRequired("No mu0 given and the parameter has no TARGET")
    # Load the readings for the window.
    m, f = await _load(req.param_id, req.window)
    # Take the values as a list of numbers.
    x = _vals(f)
    # Run the one-sample t-test in the background.
    r = await _run(inf.one_sample_t_test, x, mu0, req.alternative, req.alpha)
    # Start an empty list of warnings.
    w = []
    # Check that there are enough readings that vary.
    if len(x) >= 12 and np.ptp(x) > 0:
        # Calculate how strongly each reading follows the previous one.
        r1 = float(np.corrcoef(x[:-1], x[1:])[0, 1])
        # Check whether that link is strong.
        if abs(r1) > 0.5:
            # If so, warn that the p-value may be too small because readings are related.
            w.append("AUTOCORRELATED_P_VALUE_TOO_SMALL")
    # Check whether the sample is small and not normal.
    if len(x) < 30 and _non_normal(x):
        # If so, warn and suggest the Wilcoxon test instead.
        w.append("NON_NORMAL_SMALL_N_CONSIDER_WILCOXON")
    # Store the warnings in the result.
    r["warnings"] = w
    # Return the result with its query ID and counts.
    return Outcome(r, m.query_ids[-1], m.counts)


# Define the two-sample t-test, which compares the averages of two groups.
async def two_sample(req) -> Outcome:
    # Load the readings for group A.
    ma, fa = await _group_values(req.param_id, req.group_a)
    # Load the readings for group B.
    mb, fb = await _group_values(req.param_id, req.group_b)
    # Stop if the two groups share any readings.
    _check_overlap(fa, fb)
    # Take the values of both groups as lists of numbers.
    a, b = _vals(fa), _vals(fb)
    # Run the two-sample t-test in the background.
    r = await _run(inf.two_sample_t_test, a, b, req.equal_var, req.alternative, req.alpha)
    # Check whether the data looks non-normal and a group has fewer than 30 readings.
    if _non_normal(a, b) and min(len(a), len(b)) < 30:
        # If so, warn and suggest the Mann-Whitney test.
        r["warnings"].append("NON_NORMAL_SMALL_N_CONSIDER_MANN_WHITNEY")
    # Return the result with the query ID and the combined counts.
    return Outcome(r, mb.query_ids[-1], _merge_counts(ma.counts, mb.counts))


# Define the paired t-test, which compares two conditions on the same items.
async def paired(req) -> Outcome:
    # Load the readings for condition A.
    ma, fa = await _group_values(req.param_id, req.condition_a)
    # Load the readings for condition B.
    mb, fb = await _group_values(req.param_id, req.condition_b)
    # Start an empty list of warnings.
    warnings = []
    # Check whether the caller gave explicit pairs of measurement IDs.
    if req.pairs is not None:                                          # explicit MEASUREMENT_ID pairs
        # Check whether the list of pairs is empty.
        if len(req.pairs) == 0:
            # If so, stop with an error asking for at least two pairs.
            raise PairingKeyRequired("pairs is empty: give at least two MEASUREMENT_ID pairs or omit it")
        # Build a lookup from measurement ID to value for condition A.
        va = dict(zip(fa["MEASUREMENT_ID"].astype(int), _vals(fa)))
        # Build the same lookup for condition B.
        vb = dict(zip(fb["MEASUREMENT_ID"].astype(int), _vals(fb)))
        # Collect the A value for each pair, or not-a-number when it is missing.
        a = [va.get(p.a_measurement_id, float("nan")) for p in req.pairs]
        # Collect the B value for each pair in the same way.
        b = [vb.get(p.b_measurement_id, float("nan")) for p in req.pairs]
        # Note which A readings were used.
        used_a = {p.a_measurement_id for p in req.pairs if p.a_measurement_id in va}
        # Note which B readings were used.
        used_b = {p.b_measurement_id for p in req.pairs if p.b_measurement_id in vb}
        # Count the unused readings on each side and mark the pairing as explicit.
        un_a, un_b, pairing = len(va) - len(used_a), len(vb) - len(used_b), "explicit"
    # Otherwise, when no pairs were given, use the next lines.
    else:
        # Take the values of both conditions as lists.
        a, b = _vals(fa), _vals(fb)
        # Check whether the two lists have different lengths.
        if len(a) != len(b):
            # If so, stop with an error asking for explicit pairs,
            raise PairingKeyRequired(f"the conditions have {len(a)} and {len(b)} readings: give explicit pairs (a_measurement_id, b_measurement_id), "
                                     # because readings are never paired by position when the counts differ.
                                     "pairing is never done by position when the counts differ")
        # With equal lengths, no readings are unmatched.
        un_a = un_b = 0
        # Mark the pairing as by position.
        pairing = "position"
        # Add a warning that the pairs were made by position.
        warnings.append("PAIRED_BY_POSITION")
    # Count the pairs where both values are real numbers.
    n_ok = int(np.sum(np.isfinite(np.asarray(a, float)) & np.isfinite(np.asarray(b, float))))
    # Check whether fewer than 2 usable pairs exist.
    if n_ok < 2:
        # If so, stop with an insufficient data error.
        raise InsufficientData(n_ok, 2)
    # Run the paired t-test in the background.
    r = await _run(inf.paired_t_test, a, b, req.alternative, req.alpha)
    # Store the unmatched counts and the pairing method in the result.
    r["n_unmatched_a"], r["n_unmatched_b"], r["pairing"] = un_a, un_b, pairing
    # Calculate the difference for each pair.
    d = np.asarray(a, float) - np.asarray(b, float)
    # Keep only the finite differences.
    d = d[np.isfinite(d)]
    # Check whether the sample is small, varies and the differences are not normal.
    if len(d) < 30 and len(d) >= 3 and np.ptp(d) > 0 and stats.shapiro(d).pvalue < 0.05:
        # If so, add a warning and suggest the Wilcoxon test.
        warnings.append("NON_NORMAL_DIFFERENCES_CONSIDER_WILCOXON")
    # Store the warnings in the result.
    r["warnings"] = warnings
    # Return the result with the query ID and the combined counts.
    return Outcome(r, mb.query_ids[-1], _merge_counts(ma.counts, mb.counts))


# Define the F-test, which compares the spread of two groups.
async def f_test(req) -> Outcome:
    # Load the readings for group A.
    ma, fa = await _group_values(req.param_id, req.group_a)
    # Load the readings for group B.
    mb, fb = await _group_values(req.param_id, req.group_b)
    # Stop if the two groups share any readings.
    _check_overlap(fa, fb)
    # Take the values of both groups as lists.
    a, b = _vals(fa), _vals(fb)
    # Run the F-test for two variances in the background.
    r = await _run(inf.f_test_for_two_variances, a, b, req.alpha)
    # Record whether the data looks non-normal.
    r["normality_warning"] = _non_normal(a, b)
    # Highlight Levene's result when normality is doubtful.
    r["highlight_levene"] = bool(r["normality_warning"])                 # the F-test is sensitive to non-normality: read Levene's p instead
    # Add a note that this test should not be the only gate for the pooled t-test.
    r["gate_note"] = "do not use this test as the only gate for the pooled t-test: Welch's test is the default and needs no variance gate"
    # Return the result with the query ID and the combined counts.
    return Outcome(r, mb.query_ids[-1], _merge_counts(ma.counts, mb.counts))


# Define a helper that splits the readings into groups.
async def grouped(req) -> tuple[dict, Outcome]:
    # Load the readings for the window, machine and product.
    m, f = await _load(req.param_id, req.window, req.machine_id, req.product_id)
    # Choose the column to group by: machine, product, subgroup or day.
    key = {"machine": f["MACHINE_ID"], "product": f["PRODUCT_ID"], "subgroup": f["SUBGROUP_ID"] if "SUBGROUP_ID" in f else None,
           # For the day option, turn each time stamp into a date text.
           "day": f["MEASURED_AT"].dt.strftime("%Y-%m-%d")}[req.group_by]
    # Check whether the chosen column is missing or entirely empty.
    if key is None or key.isna().all():
        # If so, stop with an error saying the readings have no such grouping.
        raise InvalidInput(f"group_by={req.group_by}: the readings carry no such grouping")
    # Build a dictionary from each group name to its values, treating missing names as "(none)".
    groups = {str(k): _vals(g) for k, g in f.groupby(key.fillna("(none)"), sort=True)}
    # Return the groups and an outcome with the query ID and counts.
    return groups, Outcome(None, m.query_ids[-1], m.counts)


# Define Levene's test, which compares the spread of several groups.
async def levene(req) -> Outcome:
    # Build the groups from the request.
    g, o = await grouped(req)
    # Run Levene's test in the background and return it with the query ID and counts.
    return Outcome(await _run(inf.levene_s_test, g, req.alpha), o.query_id, o.counts)


# Define Bartlett's test, another test for equal spread in several groups.
async def bartlett(req) -> Outcome:
    # Build the groups from the request.
    g, o = await grouped(req)
    # Run Bartlett's test in the background.
    r = await _run(inf.bartlett_s_test, g, req.alpha)
    # Record whether any group looks non-normal.
    r["normality_warning"] = _non_normal(*g.values())
    # Return the result with the query ID and counts.
    return Outcome(r, o.query_id, o.counts)


# Define the one-way ANOVA, which compares the averages of several groups.
async def anova(req) -> Outcome:
    # Build the groups from the request.
    g, o = await grouped(req)
    # Run the ANOVA in the background.
    r = await _run(inf.one_way_anova, g, req.alpha)
    # Check whether the groups are based on time.
    if req.group_by in ("day", "subgroup"):
        # If so, warn that time-based groups may not be independent when the process drifts.
        r["warnings"].append("TIME_BASED_GROUPS_NOT_INDEPENDENT_IF_PROCESS_DRIFTS")
    # Return the result with the query ID and counts.
    return Outcome(r, o.query_id, o.counts)


# Define Tukey's comparison, which finds which group averages differ.
async def tukey(req) -> Outcome:
    # Build the groups from the request.
    g, o = await grouped(req)
    # Run Tukey's test in the background and return it with the query ID and counts.
    return Outcome(await _run(inf.tukey_comparison, g, req.alpha), o.query_id, o.counts)


# Define the Kruskal-Wallis test, which compares groups without assuming normality.
async def kruskal(req) -> Outcome:
    # Build the groups from the request.
    g, o = await grouped(req)
    # permutations are the heavy part: the process pool when it runs; Dunn's test with Holm adjustment is the only follow-up offered
    # Start a try block because the test may reject the input.
    try:
        # Run the Kruskal-Wallis test in the process pool with 10000 permutations, a fixed seed, and Dunn's test with Holm adjustment.
        r = await executor.run_auto(inf.kruskal_wallis, g, req.alpha, 10000, 12345, "auto", "holm", inf.KW_MAX_SECONDS, heavy=True)
    # Catch a ValueError raised by the test.
    except ValueError as e:
        # Turn it into the app's invalid input error with the same message.
        raise InvalidInput(str(e)) from None
    # Record that the follow-up test is Dunn's test.
    r["follow_up"] = "dunn"
    # Return the result with the query ID and counts.
    return Outcome(r, o.query_id, o.counts)


# Define the Mann-Whitney test, which compares two groups without assuming normality.
async def mann_whitney(req) -> Outcome:
    # Load the readings for group A.
    ma, fa = await _group_values(req.param_id, req.group_a)
    # Load the readings for group B.
    mb, fb = await _group_values(req.param_id, req.group_b)
    # Stop if the two groups share any readings.
    _check_overlap(fa, fb)
    # Run the Mann-Whitney test in the background and return it with the query ID and combined counts.
    return Outcome(await _run(inf.mann_whitney, _vals(fa), _vals(fb), req.alternative, req.alpha), mb.query_ids[-1], _merge_counts(ma.counts, mb.counts))


# Define a helper that gets defectives and sample size for one group.
async def _insp(g):
    # Check whether the numbers were given directly.
    if g.defectives is not None and g.n is not None:
        # If so, return them as they are.
        return g.defectives, g.n, "direct", None
    # Check whether the group has neither a parameter nor a window.
    if g.param_id is None or g.window is None:
        # If so, stop with an error that explains what a group needs.
        raise InvalidInput("a group needs defectives and n, or param_id with window")
    # Load the inspection records for the window.
    res = await repo.fetch_inspections(g.param_id, _n(g.window.from_), _n(g.window.to))
    # Keep the table of records.
    f = res.frame
    # Check whether there are no records.
    if len(f) == 0:
        # If so, stop with an insufficient data error.
        raise InsufficientData(0, 1)
    # Take the defective counts and the sample sizes as lists.
    d, n = f["DEFECTIVES"].to_numpy(dtype=float), f["SAMPLE_SIZE"].to_numpy(dtype=float)
    # Start with no dispersion verdict.
    verdict = None
    # If there are several samples with some defects, check how the rates vary first.
    if len(f) >= 2 and 0 < d.sum() < n.sum():                  # many samples are pooled: binomial variation is assumed, so check it first
        # Import the function that tests whether the rates vary more than chance.
        from app.spc.charts_attribute import dispersion_test
        # Run the dispersion test using the overall defect rate.
        disp = dispersion_test(d, n, float(d.sum() / n.sum()))
        # Keep its verdict, or None if it could not be done.
        verdict = None if disp is None else disp.verdict
    # Return the total defectives, total sample size, query ID and verdict.
    return int(d.sum()), int(n.sum()), res.query_id, verdict


# Define the test for proportions (the share of defective items).
async def proportions(req) -> Outcome:
    # Get the numbers for group A.
    d1, n1, q, v1 = await _insp(req.group_a)
    # Start group B with no values.
    d2 = n2 = None
    # Start group B's verdict as None.
    v2 = None
    # Check whether this is a two-group test.
    if req.mode == "two":
        # Check whether group B is missing.
        if req.group_b is None:
            # If so, stop with an error saying mode two needs group B.
            raise InvalidInput("mode two needs group_b")
        # Get the numbers for group B.
        d2, n2, q, v2 = await _insp(req.group_b)
    # Run the proportion test in the background.
    r = await _run(inf.tests_for_proportions, req.mode, d1, n1, d2, n2, req.p0, req.alternative, req.alpha)
    # Collect the verdicts that exist.
    verdicts = [v for v in (v1, v2) if v is not None]
    # Mark the result as overdispersed if any group was, otherwise use the first verdict.
    r["dispersion_verdict"] = "overdispersed" if "overdispersed" in verdicts else (verdicts[0] if verdicts else None)
    # Add a warning when samples were combined despite extra variation.
    r["warnings"] = ["OVERDISPERSED_SAMPLES_AGGREGATED"] if "overdispersed" in verdicts else []
    # Return the result with the query ID.
    return Outcome(r, q)


# Define the chi-square test of independence for a table of counts.
async def independence(req) -> Outcome:
    # Run the test in the background and return it, with "calc" as the query label because no database query was used.
    return Outcome(await _run(inf.chi_square_test_of_independence, req.table, req.yates, req.alpha), "calc")


# Define a helper that pairs readings of two parameters.
async def _pairs(px, py, window, pairing, tol):
    # Explain in a note that "unit" pairing needs exact times and "time" pairing allows a tolerance.
    """Pairs readings of two parameters: exact timestamp for pairing 'unit', nearest within time_tolerance_s (default 0) for 'time'."""
    # Load the readings of parameter X.
    mx, fx = await _load(px, window)
    # Load the readings of parameter Y.
    my, fy = await _load(py, window)
    # Turn the time tolerance into a time length, using zero when it is not given.
    tolerance = pd.Timedelta(seconds=tol or 0)
    # Keep X's time and value, naming the value x, sorted by time.
    left = fx[["MEASURED_AT", "VALUE"]].rename(columns={"VALUE": "x"}).sort_values("MEASURED_AT")
    # Keep Y's time and value, naming the value y, sorted by time.
    right = fy[["MEASURED_AT", "VALUE"]].rename(columns={"VALUE": "y"}).sort_values("MEASURED_AT")
    # Check whether pairing is by unit or no tolerance was given.
    if pairing == "unit" or not tol:
        # If so, join the readings that have exactly the same time.
        j = left.merge(right, on="MEASURED_AT", how="inner")
    # Otherwise, join each X reading to the nearest Y reading in time.
    else:
        # Drop any X reading that has no Y reading within the tolerance.
        j = pd.merge_asof(left, right, on="MEASURED_AT", tolerance=tolerance, direction="nearest").dropna()
    # Count the readings that could not be paired.
    n_unpaired = max(len(fx), len(fy)) - len(j)
    # Return the pairs, the unpaired count, the query ID and the combined counts.
    return j, n_unpaired, my.query_ids[-1], _merge_counts(mx.counts, my.counts)


# Define the correlation test between two parameters.
async def correlation(req) -> Outcome:
    # Pair the readings of the two parameters.
    j, unp, q, c = await _pairs(req.param_x, req.param_y, req.window, req.pairing, req.time_tolerance_s)
    # Take the paired X and Y values as lists.
    x, y = j["x"].to_numpy(), j["y"].to_numpy()
    # Check whether Pearson correlation was requested.
    if req.method == "pearson":
        # If so, run Pearson correlation in the background.
        r = await _run(inf.pearson_correlation, x, y, req.alpha)
        # Store its result with the method name and empty Spearman fields.
        out = {**r, "method": "pearson", "rho": None, "p_method": "t" if r["valid"] else None}
    # Otherwise, use Spearman correlation.
    else:
        # Run Spearman correlation in the background.
        r = await _run(inf.spearman_correlation, x, y)
        # Store its result with the method name and empty Pearson fields.
        out = {**r, "method": "spearman", "r": None, "r_squared": None, "ci_lower": None, "ci_upper": None, "spearman_rho": None, "high_leverage": False}
    # Start an empty list of warnings.
    w = []
    # Check that there are more than 12 pairs.
    if len(x) > 12:
        # Check whether both series follow their own previous readings strongly.
        if all(abs(np.corrcoef(v[:-1], v[1:])[0, 1]) > 0.5 for v in (x, y) if np.ptp(v) > 0) and any(np.ptp(v) > 0 for v in (x, y)):
            # If so, warn that the correlation may be spurious because of drift.
            w.append("AUTOCORRELATED_SERIES_SPURIOUS_CORRELATION_POSSIBLE")
    # Add the unpaired count and warnings to the result.
    out.update(n_unpaired=unp, warnings=w)
    # Return the result with the query ID and counts.
    return Outcome(out, q, c)


# Define the matrix of correlations between several parameters.
async def correlation_matrix(param_ids, window) -> Outcome:
    # Start an empty list of cells and a label for the query.
    cells, q = [], "calc"
    # Loop over each parameter.
    for i, a in enumerate(param_ids):
        # Loop over each parameter from this one onwards, so each pair is done once.
        for b in param_ids[i:]:
            # Check whether the pair is a parameter with itself.
            if a == b:
                # If so, add a cell where the correlation is exactly 1.
                cells.append({"param_x": a, "param_y": b, "n_pairs": 0, "r": 1.0})
                # Skip to the next pair.
                continue
            # Pair the readings of the two parameters by time.
            j, _, q, _c = await _pairs(a, b, window, "time", 0)
            # Start with no correlation value.
            r = None
            # Check that there are at least 3 pairs and both series vary.
            if len(j) >= 3 and np.ptp(j["x"]) > 0 and np.ptp(j["y"]) > 0:
                # If so, calculate the correlation.
                r = float(np.corrcoef(j["x"], j["y"])[0, 1])
            # Add the cell for X against Y.
            cells.append({"param_x": a, "param_y": b, "n_pairs": len(j), "r": r})
            # Add the mirror cell for Y against X.
            cells.append({"param_x": b, "param_y": a, "n_pairs": len(j), "r": r})
    # Return the parameter list and all cells with the query label.
    return Outcome({"param_ids": list(param_ids), "cells": cells}, q)


# Define simple regression, which fits a straight line from X to Y.
async def simple_regression(req) -> Outcome:
    # Pair the readings of the two parameters.
    j, unp, q, c = await _pairs(req.param_x, req.param_y, req.window, req.pairing, req.time_tolerance_s)
    # Run the regression in the background, with an optional value to predict at.
    r = await _run(inf.simple_regression, j["x"].to_numpy(), j["y"].to_numpy(), req.predict_at)
    # Store how many readings could not be paired.
    r["n_unpaired"] = unp
    # Return the result with the query ID and counts.
    return Outcome(r, q, c)


# Define multiple regression, which predicts Y from several parameters.
async def multiple_regression(req) -> Outcome:
    # Make a list with the Y parameter first and then all X parameters.
    ids = [req.param_y] + list(req.params_x)
    # Check whether any parameter appears twice.
    if len(set(ids)) != len(ids):
        # If so, stop with an error saying they must be distinct.
        raise InvalidInput("param_y and params_x must be distinct")
    # Turn the time tolerance into a time length.
    tol = pd.Timedelta(seconds=req.time_tolerance_s or 0)
    # Start with no joined table, a query label and an empty list of counts.
    j, q, cs = None, "calc", []
    # Loop over each parameter.
    for pid in ids:
        # Load the readings for that parameter.
        mm, f = await _load(pid, req.window)
        # Keep its counts.
        cs.append(mm.counts)
        # Keep its time and value, naming the value column after the parameter.
        d = f[["MEASURED_AT", "VALUE"]].rename(columns={"VALUE": f"p{pid}"}).sort_values("MEASURED_AT")
        # Join it to the table built so far, using exact times or the nearest time within the tolerance.
        j = d if j is None else (j.merge(d, on="MEASURED_AT", how="inner") if not req.time_tolerance_s else pd.merge_asof(j, d, on="MEASURED_AT", tolerance=tol, direction="nearest"))
    # Remember the number of rows before cleaning.
    before = len(j)
    # Drop the rows that have a missing value.
    j = j.dropna()
    # Run the regression in the background, with the X columns, the Y column and the X names,
    r = await _run(inf.multiple_regression, j[[f"p{p}" for p in req.params_x]].to_numpy(), j[f"p{req.param_y}"].to_numpy(), [f"param_{p}" for p in req.params_x],
                   # and the limit above which variables overlap too much.
                   req.vif_threshold)
    # Store how many rows were dropped.
    r["n_dropped"] = before - len(j)
    # Return the result with the query label and the combined counts.
    return Outcome(r, q, _merge_counts(*cs))


# Define the sample size calculation.
def sample_size(req) -> Outcome:
    # Start a try block because the inputs may be invalid.
    try:
        # Calculate the sample size needed and return it.
        return Outcome(inf.power_and_sample_size(req.design, req.sigma, req.delta, req.alpha, req.power), "calc")
    # Catch a ValueError from the maths code.
    except ValueError as e:
        # Turn it into the app's invalid input error.
        raise InvalidInput(str(e)) from None


# Define the power calculation for a given sample size.
def power(req) -> Outcome:
    # Start a try block because the inputs may be invalid.
    try:
        # Calculate the power with the given sample size and return it.
        return Outcome(inf.power_and_sample_size(req.design, req.sigma, req.delta, req.alpha, n=req.n), "calc")
    # Catch a ValueError from the maths code.
    except ValueError as e:
        # Turn it into the app's invalid input error.
        raise InvalidInput(str(e)) from None


# Define the variance components calculation, which splits the total spread into sources.
async def variance_components(req) -> Outcome:
    # Load the readings for the window.
    m, f = await _load(req.param_id, req.window)
    # Build the possible grouping columns: day, subgroup and machine.
    cols = {"day": f["MEASURED_AT"].dt.strftime("%Y-%m-%d"), "subgroup": f["SUBGROUP_ID"] if "SUBGROUP_ID" in f else None, "machine": f["MACHINE_ID"]}
    # Loop over each factor in the nesting order.
    for n_ in req.nesting:
        # Check whether the factor is missing or empty.
        if cols[n_] is None or cols[n_].isna().all():
            # If so, stop with an error saying it is not available.
            raise InvalidInput(f"nesting factor {n_!r} is not available in the readings")
        # Check whether the factor has fewer than two levels.
        if cols[n_].fillna("(none)").nunique() < 2:
            # If so, stop with an error saying at least two levels are needed.
            raise InsufficientData(int(cols[n_].fillna("(none)").nunique()), 2, f"factor {n_!r} has only one level: at least two levels are needed")
    # Check whether two factors are nested.
    if len(req.nesting) == 2:
        # Take the outer and inner factor columns.
        outer_c, inner_c = cols[req.nesting[0]].fillna("(none)"), cols[req.nesting[1]].fillna("(none)")
        # Check whether the same inner level appears under several outer levels.
        if (pd.crosstab(inner_c, outer_c) > 0).sum(axis=1).max() > 1:
            # If so, stop with an error because this is a crossed design, not a nested one,
            raise InvalidInput(f"{req.nesting[1]!r} is crossed with {req.nesting[0]!r} (the same levels occur in several): this is not a nested design; "
                               # and suggest the gauge R&R model instead.
                               "use the gauge R&R (crossed) model instead")
    # Check whether there is only one factor.
    if len(req.nesting) == 1:
        # Split the values into one list per level.
        groups = [_vals(g) for _, g in f.groupby(cols[req.nesting[0]].fillna("(none)"), sort=True)]
        # Run the variance components calculation in the background.
        r = await _run(inf.variance_components, groups)
    # Otherwise, for two nested factors, use the next lines.
    else:
        # Name the outer and inner factors.
        outer, inner = req.nesting
        # Start an empty list of outer groups.
        lots = []
        # Loop over each outer group.
        for _, g in f.groupby(cols[outer].fillna("(none)"), sort=True):
            # Split each outer group into lists of values for each inner level.
            lots.append([_vals(p) for _, p in g.groupby(cols[inner][g.index].fillna("(none)"), sort=True)])
        # Run the nested variance components calculation in the background.
        r = await _run(inf.variance_components, [{"nested": lots}])
        # Prepare friendlier names for the sources.
        names = {"lot": outer, "part(lot)": f"{inner}({outer})", "repeat": "reading"}
        # Loop over each component in the result.
        for c in r["components"]:
            # Replace the source name with its friendlier name.
            c["source"] = names.get(c["source"], c["source"])
    # Return the result with the query ID and counts.
    return Outcome(r, m.query_ids[-1], m.counts)


# Set the longest category name allowed on a Pareto chart.
PARETO_NAME_MAX = 100


# Define the Pareto analysis, which ranks causes by size.
async def pareto(param_id, dimension, weight, top, t_from, t_to) -> Outcome:
    # Fetch the parameter row.
    row = (await repo.fetch_parameter(param_id)).row
    # Check whether it does not exist.
    if row is None:
        # If so, stop with a parameter not found error.
        raise ParameterNotFound(param_id)
    # Check whether the analysis is by defect class.
    if dimension == "defect_class":
        # Check whether the weight is something other than count.
        if weight != "count":
            # If so, stop with an error because no cost data is stored.
            raise InvalidInput("weight must be count for defect_class (no cost data is stored)")
        # Load the defect classes for the parameter.
        cls = (await repo.fetch_defect_classes(param_id)).frame
        # Load the defect counts in the time window.
        raw = await repo.fetch_defect_counts(param_id, t_from, t_to)
        # Build a lookup from class ID to class name.
        name = dict(zip(cls["DEFECT_CLASS_ID"].astype(int), cls["NAME"]))
        # Take the defect counts as decimal numbers.
        cnt = raw.frame["DEFECT_COUNT"].astype(float)
        # Check whether any count is negative or not a whole number.
        if (cnt < 0).any() or (cnt != np.floor(cnt)).any():
            # If so, stop with an error.
            raise InvalidInput("defect counts must be non-negative whole numbers")
        # Add up the defect counts for each class.
        tot = raw.frame.groupby("DEFECT_CLASS_ID")["DEFECT_COUNT"].sum()
        # Build a dictionary from class name (shortened if too long) to its total.
        counts = {str(name.get(int(k), str(k)))[:PARETO_NAME_MAX]: float(v) for k, v in tot.items()}
        # Keep the query ID.
        q = raw.query_id
        # Load the inspection records in the window.
        insp = (await repo.fetch_inspections(param_id, t_from, t_to)).frame
        # Add up the sample sizes to get the inspection volume, or 0 when there are none.
        volume = float(insp["SAMPLE_SIZE"].sum()) if len(insp) else 0.0
    # Otherwise, check whether the analysis is by downtime reason.
    elif dimension == "downtime_reason":
        # Check whether the weight is not count or duration.
        if weight not in ("count", "duration"):
            # If so, stop with an error.
            raise InvalidInput("weight must be count or duration for downtime_reason")
        # Load the events (downtimes) for the machine in the window.
        res = await repo.fetch_events(row.get("MACHINE_ID"), t_from, t_to)
        # Keep the table of events.
        ev = res.frame
        # Keep the query ID.
        q = res.query_id
        # Start empty counts and no volume.
        counts, volume = {}, None
        # Loop over each event with its type, start and end.
        for et, s, e in zip(ev["EVENT_TYPE"], pd.to_datetime(ev["STARTED_AT"]), pd.to_datetime(ev["ENDED_AT"])):
            # Use the event end, or the end of the window if it has not ended.
            end = e if pd.notna(e) else pd.Timestamp(t_to)
            # Use 1 for a count, or the hours of the event inside the window for a duration.
            v = 1.0 if weight == "count" else max(0.0, (min(end, pd.Timestamp(t_to)) - max(s, pd.Timestamp(t_from))).total_seconds() / 3600.0)
            # Make the event type the category name, shortened if too long.
            key = str(et)[:PARETO_NAME_MAX]
            # Add this event's value to its category.
            counts[key] = counts.get(key, 0.0) + v
    # Otherwise, when the dimension is not recognised, use the next line.
    else:
        # Stop with an error saying the dimension must be defect class or downtime reason.
        raise InvalidInput("dimension must be defect_class or downtime_reason")
    # Run the Pareto calculation in the background.
    r = await _run(inf.pareto_analysis, counts, top)
    # Add up the values of categories called "other", "unknown" and similar.
    other_value = sum(x["value"] for x in r["rows"] if x["is_other"] or x["category"].strip().lower() in ("other", "uncoded", "unknown", "none", ""))
    # Work out their share of the total.
    other_share = (other_value / r["total"]) if r["total"] else 0.0
    # Add a warning when that share is over 30 percent.
    r["warnings"] = ["OTHER_OVER_30_PERCENT"] if other_share > 0.30 else []
    # Store the share.
    r["other_share"] = other_share
    # Store whether the share warning applies.
    r["other_share_warning"] = other_share > 0.30
    # Check whether the inspection volume is missing or zero.
    missing = bool(volume is not None and volume <= 0)
    # Add the weight, and a message when there is no data,
    r.update(weight=weight, message="No defects recorded in this period" if r["empty"] else None,
             # the volume, a missing-volume flag and the rate per unit for each category,
             volume=volume, volume_missing=missing, per_unit_rates=None if (volume is None or missing) else {x["category"]: x["value"] / volume for x in r["rows"]},
             # a note when comparing periods is only possible as rates,
             volume_note="no inspection volume in the period: periods can be compared only as rates per unit inspected" if missing else None,
             # whether the categories should be refined,
             refine_categories=bool(r.get("other_larger_than_top")),
             # and a suggestion to refine them when "Other" is larger than the top bar.
             suggestion="'Other' is larger than the top bar: refine the categories" if r.get("other_larger_than_top") else None)
    # Return the result with the query ID.
    return Outcome(r, q)
