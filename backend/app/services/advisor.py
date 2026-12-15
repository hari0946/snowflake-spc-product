# Start of the file description: the service builds the data profile on the server and asks the rules for advice; it only reads.
"""Chart advisor service: builds the data profile (server side only) and the context the rule table reads, then asks the rules. Read-only: nothing is written."""
# Allow type hints to be written as plain text, so they are looked at later.
from __future__ import annotations

# Import math, used to check for "not a number" values.
import math
# Import the datetime type, used for the time windows.
from datetime import datetime
# Import Any, a type hint that means "any kind of value".
from typing import Any

# Import numpy, a library for number calculations.
import numpy as np
# Import pandas, a library for working with tables of data.
import pandas as pd
# Import the statistics tools from scipy.
from scipy import stats

# Import the app settings and the executor that runs heavy work off the main thread.
from app import appconfig, executor
# Import the database helper functions.
from app.db import repo
# Import the errors this file can raise.
from app.errors import InvalidInput, ParameterNotFound, PreconditionFailed
# Import the result holder used by the services.
from app.services.charts import Outcome
# Import the functions that load readings and inspections.
from app.services.measurements import load_inspections, load_measurements
# Import the advisor calculations.
from app.spc import advisor

# Two extreme dates, the year 1900 and the year 9999, meaning "any time".
_WIDE_FROM, _WIDE_TO = datetime(1900, 1, 1), datetime(9999, 12, 31)
# The event types that restart a process, such as a tool change.
RESET_EVENT_TYPES = ("TOOL_CHANGE", "RESET", "CORRECTIVE_ACTION", "CHANGEOVER")


# Define a helper that reads a true/false flag from a row.
def _flag(row, name) -> bool:
    # Read the value from the row.
    v = row.get(name)
    # Return True only if the value exists, is not "not a number" and is true.
    return bool(v) if v is not None and not (isinstance(v, float) and math.isnan(v)) else False


# Define a helper that turns a value into a decimal number, or None if it is empty.
def _num(v):
    # Return None if the value is missing or "not a number", otherwise the number.
    return None if v is None or (isinstance(v, float) and math.isnan(v)) else float(v)


# Define a helper that prepares the context for the client.
def _public(ctx: dict) -> dict:
    # Description text: JSON-friendly values and no raw arrays.
    """The context returned to the client: JSON-friendly values, no raw arrays."""
    # Start an empty answer.
    out = {}
    # Go through each item of the context.
    for k, v in ctx.items():
        # If the name starts with an underscore (a private item), do the next line.
        if k.startswith("_"):
            # Skip it.
            continue
        # If the value is a numpy number, do the next line.
        if isinstance(v, (np.floating, np.integer, np.bool_)):
            # Turn it into a normal Python number.
            v = v.item()
        # If the value is a decimal number that is infinite or "not a number", do the next line.
        if isinstance(v, float) and not math.isfinite(v):
            # Replace it with None.
            v = None
        # Add the item to the answer.
        out[k] = v
    # Return the answer.
    return out


# Define the function that builds the context for variable data; it waits for the database.
async def _variable_context(param_id: int, row: dict, t_from, t_to, profile: dict, req) -> tuple[dict, Any, str, Any]:
    # Describe the chart settings to use: no subgroup rule.
    chart = {"PARAM_ID": param_id, "SUBGROUP_MODE": "column", "SUBGROUP_SIZE": None, "SUBGROUP_SECONDS": None}
    # Load the readings in the window.
    loaded = await load_measurements(chart, t_from, t_to)
    # Sort the readings by time and renumber the rows.
    f = loaded.frame.sort_values("MEASURED_AT", kind="stable").reset_index(drop=True)
    # Get the values as numbers.
    x = f["VALUE"].to_numpy(dtype="float64")
    # Start the context with the values.
    ctx: dict[str, Any] = {"_values": x.tolist()}
    # If the readings have subgroup keys, do the next lines.
    if "SUBGROUP_KEY" in f and f["SUBGROUP_KEY"].notna().any():
        # Collect the values of each subgroup.
        groups = [g["VALUE"].to_numpy(dtype="float64") for _, g in f[f["SUBGROUP_KEY"].notna()].groupby("SUBGROUP_KEY", sort=False)]
        # Store the subgroups as lists.
        ctx["_subgroups"] = [g.tolist() for g in groups]
        # Store the number of subgroups.
        ctx["n_subgroups"] = len(groups)
        # Work out the size of each subgroup.
        sizes = np.array([len(g) for g in groups])
        # Keep the sizes that are at least 1.
        pos = sizes[sizes >= 1]
        # Store the smallest positive size.
        ctx["n_min_positive"] = int(pos.min()) if len(pos) else None
    # Store whether there is more than one machine and product stream.
    ctx["mixed_streams"] = bool((profile.get("n_streams") or 0) > 1)
    # Store whether all values are above zero.
    ctx["all_positive"] = bool(len(x) and (x > 0).all())
    # Store whether the resolution is coarse: 30 or more values but fewer than 10 different ones.
    ctx["coarse_resolution"] = bool(len(x) >= 30 and len(np.unique(x)) < 10)
    # Store whether a sigma can be worked out.
    ctx["sigma_available"] = bool(len(x) >= 2 and float(np.ptp(x)) > 0)
    # If there are at least 10 values that are not all equal, do the next lines.
    if len(x) >= 10 and float(np.ptp(x)) > 0:
        # Work out the median.
        med = float(np.median(x))
        # Work out the median absolute deviation.
        mad = float(np.median(np.abs(x - med)))
        # Store whether any value is an outlier by the modified z-score.
        ctx["outliers_flagged"] = bool(mad > 0 and np.any(np.abs(0.6745 * (x - med) / mad) > 3.5))
    # products (short runs)
    # If the readings have a product column with values, do the next lines.
    if "PRODUCT_ID" in f and f["PRODUCT_ID"].notna().any():
        # Collect the values of each product.
        per = f[f["PRODUCT_ID"].notna()].groupby("PRODUCT_ID")["VALUE"].apply(lambda s: s.to_numpy(dtype="float64"))
        # Store the number of products.
        ctx["n_products"] = int(len(per))
        # Store the median number of readings per product.
        ctx["median_readings_per_product"] = float(np.median([len(v) for v in per]))
        # Store the products that have too few readings and no target.
        ctx["products_excluded"] = [str(k) for k, v in per.items() if len(v) < 5 and row.get("TARGET") is None]
        # Keep the products with at least 3 different readings.
        ok = [v for v in per if len(v) >= 3 and float(np.ptp(v)) > 0]
        # If there are at least 2 such products, do the next lines.
        if len(ok) >= 2:
            # Start a block that catches errors.
            try:
                # Store the p value of Levene's test across the products.
                ctx["levene_p_products"] = float(stats.levene(*ok, center="median").pvalue)
            # If the test fails for any reason, catch the error.
            except Exception:           # noqa: BLE001
                # Ignore it.
                pass
    # groups for comparisons
    # Go through the machine and product columns.
    for col in ("MACHINE_ID", "PRODUCT_ID"):
        # If the column has at least two different values, do the next lines.
        if col in f and f[col].nunique(dropna=True) >= 2:
            # Count the readings of each group.
            sizes = f.groupby(col)["VALUE"].size()
            # Store the number of groups, the smallest group and the column used.
            ctx["n_groups"], ctx["min_group_n"], ctx["group_by"] = int(len(sizes)), int(sizes.min()), col
            # Stop looking at further columns.
            break
    # nested factors
    # If there are at least 2 subgroups with at least 2 readings each, do the next lines.
    if "_subgroups" in ctx and len(ctx["_subgroups"]) >= 2 and min(len(g) for g in ctx["_subgroups"]) >= 2:
        # Store that there are 2 nested factors.
        ctx["n_nested_factors"] = 2
        # Store whether the subgroups have different sizes.
        ctx["unbalanced"] = len({len(g) for g in ctx["_subgroups"]}) > 1
    # specification, capability
    # Read the lower limit, upper limit and target.
    lsl, usl, tgt = _num(row.get("LSL")), _num(row.get("USL")), _num(row.get("TARGET"))
    # Store them in the context.
    ctx.update(lsl=lsl, usl=usl, target=tgt)
    # Store whether the data looks normal, or empty if it was not checked.
    ctx["normality_ok"] = None if profile.get("normality_p") is None else bool(profile["normality_p"] >= 0.05)
    # If both limits exist, sigma is available and the limits are in order, do the next lines.
    if lsl is not None and usl is not None and ctx["sigma_available"] and usl > lsl:
        # Import the capability calculations here, where they are needed.
        from app.spc import capability as cap
        # Collect the subgroups as arrays, if there are any.
        groups_arr = [np.asarray(g) for g in ctx.get("_subgroups", [])] or None
        # Start a block that catches errors.
        try:
            # Calculate the within sigma.
            w = cap.within_sigma(x, groups_arr)
            # Store it.
            ctx["sigma_within"] = float(w.sigma)
            # Store Cp, or empty if sigma is zero.
            ctx["cp"] = (usl - lsl) / (6 * w.sigma) if w.sigma > 0 else None
            # Calculate the mean.
            m = float(np.mean(x))
            # Store Cpk, or empty if sigma is zero.
            ctx["cpk"] = min(usl - m, m - lsl) / (3 * w.sigma) if w.sigma > 0 else None
        # If the calculation fails for any reason, catch the error.
        except Exception:           # noqa: BLE001
            # Ignore it.
            pass
    # Read the subgroups from the context.
    sn = ctx.get("_subgroups")
    # Store the usual subgroup size, or 1 if there are none.
    ctx["subgroup_n"] = int(np.median([len(g) for g in sn])) if sn else 1
    # Store the lowest Cp accepted, from the settings.
    ctx["cp_threshold"] = appconfig.get_number("ACCEPTANCE_CP_MIN", 2.0)
    # Store that the spread is in control.
    ctx["spread_in_control"] = True
    # events: reset events and trending segments
    # Load the events of the machine in the window, if the machine is known.
    ev = (await repo.fetch_events(row.get("MACHINE_ID"), t_from, t_to)).frame if row.get("MACHINE_ID") is not None else pd.DataFrame(columns=["EVENT_TYPE", "STARTED_AT"])
    # Collect the start times of events that restart the process.
    resets = sorted(pd.Timestamp(s) for e, s in zip(ev["EVENT_TYPE"], ev["STARTED_AT"]) if str(e).upper() in RESET_EVENT_TYPES and pd.notna(s))
    # Store whether any restart events exist.
    ctx["reset_events"] = len(resets) > 0
    # If there are restart events and at least 6 readings, do the next lines.
    if resets and len(f) >= 6:
        # Import the distribution checks here, where they are needed.
        from app.spc import distribution_checks as dc
        # Collect the reading times.
        cuts = [pd.Timestamp(t) for t in f["MEASURED_AT"]]
        # Start an empty list of trend p values.
        seg_p = []
        # Make the boundaries of the segments between restarts.
        bounds = [pd.Timestamp.min] + resets + [pd.Timestamp.max]
        # Go through each segment.
        for a, b in zip(bounds, bounds[1:]):
            # Collect the values of the segment.
            seg = [v for v, t in zip(x, cuts) if a <= t < b]
            # If the segment has at least 8 values, do the next line.
            if len(seg) >= 8:
                # Add the trend p value of the segment.
                seg_p.append(dc.mann_kendall_trend_test(seg, min_n=8)["p_value"])
        # Store whether most segments show a trend.
        ctx["segments_trending"] = bool(seg_p and sum(p < 0.01 for p in seg_p) > len(seg_p) / 2)
    # Store whether drift is expected for this parameter.
    ctx["expected_drift"] = _flag(row, "EXPECTED_DRIFT")
    # Store the values used for the trend check.
    ctx["_values_for_trend"] = x.tolist()
    # Return the context, the loaded data, the last query id and the readings table.
    return ctx, loaded, loaded.query_ids[-1], f


# Define the function that builds the context for attribute data; it waits for the database.
async def _attribute_context(param_id: int, t_from, t_to, profile: dict, req) -> tuple[dict, Any, str]:
    # Load the inspections in the window.
    loaded = await load_inspections(param_id, t_from, t_to)
    # Sort them by time and renumber the rows.
    f = loaded.frame.sort_values("INSPECTED_AT", kind="stable").reset_index(drop=True)
    # Read the sample sizes as numbers.
    n = pd.to_numeric(f["SAMPLE_SIZE"], errors="coerce")
    # If any sample size is missing or not above zero, do the next line.
    if len(f) and (n.isna().any() or (n <= 0).any()):
        # Refuse because proportions cannot be charted.
        raise InvalidInput("the sample size (SAMPLE_SIZE) is missing or not above 0 on some inspections: proportions cannot be charted")
    # Start the context with the sample sizes and the number of samples.
    ctx: dict[str, Any] = {"_n": n.to_numpy(dtype="float64").tolist(), "n_samples": len(f)}
    # If the data counts defectives and there are samples, do the next lines.
    if profile.get("attribute_kind") == "defectives" and len(f) and float(n.sum()) > 0:
        # Read the defectives as numbers.
        d = pd.to_numeric(f["DEFECTIVES"], errors="coerce").fillna(0).to_numpy(dtype="float64")
        # If any defectives exceed the sample size or are negative, do the next line.
        if (d > n.to_numpy(dtype="float64")).any() or (d < 0).any():
            # Refuse because that is a data error.
            raise InvalidInput("defectives exceed the sample size on some inspections: a data error")
        # Work out the average proportion defective.
        pb = float(d.sum() / n.sum())
        # Store it.
        ctx["p_bar"] = pb
        # Store the share of samples with no defectives.
        ctx["zero_share"] = float(np.mean(d == 0))
        # If the proportion is strictly between 0 and 1 and there are at least 2 samples, do the next lines.
        if 0 < pb < 1 and len(f) >= 2:
            # Import the dispersion test here, where it is needed.
            from app.spc.charts_attribute import dispersion_test
            # Run the dispersion test.
            disp = dispersion_test(d, n.to_numpy(dtype="float64"), pb)
            # If the test gave a result and there are at least 20 samples, do the next line.
            if disp is not None and len(f) >= 20:
                # Store the verdict and the sigma ratio.
                ctx["dispersion_verdict"], ctx["dispersion_sigma_z"] = disp.verdict, disp.sigma_z
    # If the data counts defects and there are samples, do the next lines.
    if profile.get("attribute_kind") == "defects" and len(f):
        # Read the defect counts as numbers.
        c = pd.to_numeric(f["DEFECTS"], errors="coerce").fillna(0).to_numpy(dtype="float64")
        # Read the unit counts as numbers.
        u = n.to_numpy(dtype="float64")
        # Store the defect counts.
        ctx["_c"] = c.tolist()
        # Store the average defect count.
        ctx["c_bar"] = float(c.mean())
        # Store the share of samples with no defects.
        ctx["zero_share"] = float(np.mean(c == 0))
        # Store the variance to mean ratio, or empty.
        ctx["variance_to_mean"] = float(c.var(ddof=1) / c.mean()) if len(c) > 1 and c.mean() > 0 else None
        # Store the average number of units.
        ctx["mean_units"] = float(u.mean())
        # class weights for the demerit chart
        # Load the defect classes of the parameter.
        cls = (await repo.fetch_defect_classes(param_id)).frame
        # If there are classes, do the next lines.
        if len(cls):
            # Load the defect counts in the window.
            counts = (await repo.fetch_defect_counts(param_id, t_from, t_to)).frame
            # Add up the units.
            tot_units = float(u.sum())
            # Build a lookup from class id to name.
            names = dict(zip(cls["DEFECT_CLASS_ID"].astype(int), cls["NAME"]))
            # Build a lookup from class id to weight.
            wts = dict(zip(cls["DEFECT_CLASS_ID"].astype(int), cls["WEIGHT"].astype(float)))
            # If all weights are finite and not negative, do the next lines.
            if all(math.isfinite(w) and w >= 0 for w in wts.values()):
                # Store the class weights by name.
                ctx["weights"] = {str(names[k]): float(v) for k, v in wts.items()}
                # Add up the counts of each class.
                tot = counts.groupby("DEFECT_CLASS_ID")["DEFECT_COUNT"].sum() if len(counts) else pd.Series(dtype=float)
                # Store the rate of each class per unit.
                ctx["class_rates"] = {str(names[k]): float(tot.get(k, 0.0)) / tot_units for k in wts}
    # Return the context, the loaded data and the last query id.
    return ctx, loaded, loaded.query_ids[-1]


# Define the function that builds the context for event data; it waits for the database.
async def _events_context(row: dict, t_from, t_to) -> tuple[dict, str]:
    # Load the events of the machine in the window.
    res = await repo.fetch_events(row.get("MACHINE_ID"), t_from, t_to)
    # Collect the sorted start times.
    ts = sorted(pd.Timestamp(s) for s in res.frame["STARTED_AT"] if pd.notna(s))
    # Start the context with the number of events and no counter.
    ctx: dict[str, Any] = {"n_events": len(ts), "has_counter": False}
    # If there are at least 2 events, do the next lines.
    if len(ts) >= 2:
        # Work out the gaps between events, in seconds.
        gaps = np.diff(np.array([t.value for t in ts], dtype="float64")) / 1e9
        # Store whether the events are clustered.
        ctx["events_clustered"] = bool(len(gaps) >= 10 and float(np.std(gaps) / np.mean(gaps)) > 2.0)
        # Store whether any times are repeated.
        ctx["duplicate_timestamps"] = bool((gaps == 0).any())
    # Return the context and the query id.
    return ctx, res.query_id


# Define the function that builds the context for categories; it waits for the database.
async def _categories_context(param_id: int, t_from, t_to) -> tuple[dict, str]:
    # Load the defect classes.
    cls = (await repo.fetch_defect_classes(param_id)).frame
    # Load the defect counts in the window.
    raw = await repo.fetch_defect_counts(param_id, t_from, t_to)
    # Build a lookup from class id to name.
    names = dict(zip(cls["DEFECT_CLASS_ID"].astype(int), cls["NAME"]))
    # Add up the counts of each class.
    tot = raw.frame.groupby("DEFECT_CLASS_ID")["DEFECT_COUNT"].sum() if len(raw.frame) else pd.Series(dtype=float)
    # Build the totals by category name, cut to 100 characters.
    cats = {str(names.get(int(k), k))[:100]: float(v) for k, v in tot.items()}
    # Add up all the counts.
    total = sum(cats.values())
    # Add up the counts of categories called other, uncoded or unknown.
    other = sum(v for k, v in cats.items() if k.strip().lower() in ("other", "uncoded", "unknown"))
    # Return the categories, their number, the total and the share of "other", with the query id.
    return {"categories": cats, "n_categories": len(cats), "total": total, "other_share": (other / total) if total else 0.0}, raw.query_id


# Define the function that builds the context for several parameters; it waits for the database.
async def _multivariate_context(req, t_from, t_to) -> tuple[dict, str]:
    # Import the window shape here, where it is needed.
    from app.models.multivariate import WindowIn as MvWindow
    # Import the loader of the readings of several parameters.
    from app.services.multivariate import load_vectors
    # Read the parameter ids.
    ids = list(req.subject.param_ids)
    # Start an empty list of units.
    units = []
    # Go through each parameter id.
    for pid in ids:
        # Load the parameter.
        r = (await repo.fetch_parameter(pid)).row
        # If it does not exist, do the next line.
        if r is None:
            # Refuse with a "parameter not found" error.
            raise ParameterNotFound(pid)
        # Add its unit.
        units.append(r.get("UOM"))
    # Load the readings of all parameters, lined up by time.
    merged, dropped, qid = await load_vectors(ids, MvWindow(**{"from": req.window.from_, "to": req.window.to}))
    # If fewer than 2 units are shared, do the next line.
    if len(merged) < 2:
        # Refuse because the parameters cannot be lined up on shared times.
        raise PreconditionFailed("UNALIGNED_UNITS", "The parameters cannot be lined up on the same units: no reading time is shared by all of them (the multivariate routes pair on identical MEASURED_AT)",
                                 # Add the ids and the number of shared units to the error.
                                 param_ids=ids, units_shared=len(merged))
    # Get the values as numbers.
    x = merged[[f"v{p}" for p in ids]].to_numpy(dtype="float64")
    # Calculate the correlations between the parameters.
    corr = np.corrcoef(x, rowvar=False)
    # Collect the correlations between different parameters.
    off = np.abs(corr[np.triu_indices(len(ids), 1)])
    # Start a block that catches errors.
    try:
        # Calculate the condition number.
        cond = float(np.linalg.cond(corr))
    # If the calculation fails, catch the error.
    except np.linalg.LinAlgError:
        # Treat the condition number as infinite.
        cond = math.inf
    # If the condition number is not finite or the rank is too low, do the next line.
    if not math.isfinite(cond) or np.linalg.matrix_rank(corr) < len(ids):
        # Refuse because the covariance is singular.
        raise PreconditionFailed("SINGULAR_COVARIANCE", "The covariance of the parameters is singular (derived or duplicate parameters): remove the redundant parameters or use PCA charts")
    # Return the number of parameters, units, the highest correlation, the condition number and the dropped units, with the query id.
    return {"n_parameters": len(ids), "m_units": int(len(merged)), "max_abs_correlation": float(off.max()), "condition_number": cond, "units_dropped": int(dropped)}, qid


# Define the function that gives a chart recommendation; it waits for the database.
async def recommend(req) -> Outcome:
    # Read the parameter id and the window from the request.
    param_id, t_from, t_to = req.subject.param_id, req.window.from_.replace(tzinfo=None), req.window.to.replace(tzinfo=None)
    # Load the parameter.
    row = (await repo.fetch_parameter(param_id)).row
    # If it does not exist, do the next line.
    if row is None:
        # Refuse with a "parameter not found" error.
        raise ParameterNotFound(param_id)
    # Work out the kind of data: several parameters, or the kind in the request.
    kind = "multivariate" if req.subject.param_ids else req.subject.kind
    # Read the intent of the person.
    intent = req.intent
    # Start with a default query id and no counts.
    qid, counts = "q-advisor", None
    # Start with an empty context.
    ctx: dict[str, Any] = {}
    # If the data is variable or attribute, do the next lines.
    if kind in ("variable", "attribute"):
        # If it is attribute data, do the next lines.
        if kind == "attribute":
            # Load the inspections.
            loaded = await load_inspections(param_id, t_from, t_to)
            # Take their table.
            frame = loaded.frame
        # Otherwise the data is variable.
        else:
            # Describe the chart settings to use: no subgroup rule.
            chart = {"PARAM_ID": param_id, "SUBGROUP_MODE": "column", "SUBGROUP_SIZE": None, "SUBGROUP_SECONDS": None}
            # Load the readings.
            loaded = await load_measurements(chart, t_from, t_to)
            # Take their table.
            frame = loaded.frame
        # Build the data profile on a worker thread.
        profile = await executor.run_light(advisor.build_data_profile, frame, intent)
        # If it is attribute data, do the next line.
        if kind == "attribute":
            # Build the attribute context.
            ctx, loaded, qid = await _attribute_context(param_id, t_from, t_to, profile, req)
        # Otherwise do the next line.
        else:
            # Build the variable context.
            ctx, loaded, qid, _f = await _variable_context(param_id, row, t_from, t_to, profile, req)
        # Remember the counts of the loaded data.
        counts = loaded.counts
    # Otherwise, if the data is events, do the next lines.
    elif kind == "events":
        # Build the events context.
        ectx, qid = await _events_context(row, t_from, t_to)
        # Build the profile for events.
        profile = {"data_kind": "events", "intent": intent, "n_points": ectx["n_events"], "n_min": None, "n_max": None, "n_mode": None, "equal_n": None, "n_streams": None}
        # Use the events context.
        ctx = ectx
    # Otherwise, if the data is categories, do the next lines.
    elif kind == "categories":
        # Build the categories context.
        cctx, qid = await _categories_context(param_id, t_from, t_to)
        # Build the profile for categories.
        profile = {"data_kind": "categories", "intent": intent, "n_points": cctx["n_categories"], "n_min": None, "n_max": None, "n_mode": None, "equal_n": None, "n_streams": None}
        # Use the categories context.
        ctx = cctx
    # Otherwise the data is multivariate.
    else:
        # Build the multivariate context.
        mctx, qid = await _multivariate_context(req, t_from, t_to)
        # Build the profile for multivariate data.
        profile = {"data_kind": "multivariate", "intent": intent, "n_points": mctx["m_units"], "n_min": None, "n_max": None, "n_mode": None, "equal_n": None, "n_streams": None}
        # Use the multivariate context.
        ctx = mctx
    # Go through the profile statistics that may be missing.
    for k in ("lag1_autocorr", "mann_kendall_p", "normality_p", "skewness", "expected_count_per_sample"):
        # Add an empty value if the profile has none.
        profile.setdefault(k, None)
        # Add a reason code saying it is not defined for this data kind.
        profile.setdefault(k + "_reason_code", "NOT_DEFINED_FOR_THIS_DATA_KIND" if profile[k] is None else None)
    # context common to every kind
    # Add the common items to the context: flags of the parameter, the shift of interest and the intent.
    ctx.update(is_control_material=_flag(row, "IS_CONTROL_MATERIAL"), is_customer_critical=_flag(row, "IS_CUSTOMER_CRITICAL"), shift_of_interest=req.shift_of_interest, delta=req.delta, alpha=req.alpha,
               # Add the intent.
               intent=intent)
    # Add the expected drift flag if it is not there yet.
    ctx.setdefault("expected_drift", _flag(row, "EXPECTED_DRIFT"))
    # Add the lower limit if it is not there yet.
    ctx.setdefault("lsl", _num(row.get("LSL")))
    # Add the upper limit if it is not there yet.
    ctx.setdefault("usl", _num(row.get("USL")))
    # Import the logic service here, where it is needed.
    from app.services import logic as lsvc
    # Start a block that catches errors.
    try:
        # Add the status of the measurement system.
        ctx["msa_status"] = (await lsvc.msa_status(param_id)).data["status"]
    # If that fails, catch the error; advice must not break because of the gauge badge.
    except Exception:           # noqa: BLE001  advice must not break because the gauge badge failed
        # Use "unknown" as the status.
        ctx["msa_status"] = "unknown"
    # Load the charts of the parameter.
    charts = (await repo.fetch_charts_of_param(param_id)).frame
    # Go through each chart.
    for _, c in charts.iterrows():
        # Read the chart id.
        cid = int(c["CHART_ID"])
        # Load the limits of the chart.
        fr = (await repo.fetch_limits(cid, _WIDE_FROM, _WIDE_TO)).frame
        # If any limit is frozen, do the next lines.
        if len(fr) and fr["LOCKED_BY"].notna().any():
            # Store the type of the frozen chart.
            ctx["frozen_chart_type"] = str(c["CHART_TYPE"])
            # Stop looking.
            break
    # If candidate factors were given, do the next lines.
    if req.candidate_factors is not None:
        # Store the number of factors.
        ctx["n_factors"] = len(set(req.candidate_factors))
        # Store the number of known important factors.
        ctx["n_known_important"] = len(set(req.known_important_factors or []))
    # If the intent is to optimise settings, do the next line.
    if intent == "optimise_settings":
        # Store whether there is only historical data.
        ctx["historical_data"] = bool(req.candidate_factors is None)
    # If the intent is to qualify a measurement and the data is attribute data, do the next line.
    if intent == "qualify_measurement" and kind == "attribute":
        # Store that the measurement is of attribute kind.
        ctx["measurement_kind"] = "attribute"
    # Combine the profile and the context.
    merged = {**profile, **ctx}
    # If a small shift is of interest, do the next lines.
    if intent in ("detect_small_shift",) or (req.shift_of_interest is not None and req.shift_of_interest < 1.5):
        # If the data is variable and there is no sigma, do the next line.
        if merged.get("data_kind") == "variable" and not merged.get("sigma_available", False):
            # Refuse because a baseline must be collected first.
            raise PreconditionFailed("BASELINE_REQUIRED", "No sigma is available yet: collect a baseline first, no recommendation is made", n_points=int(merged.get("n_points", 0)))
    # Run the advisor on a worker thread.
    advice = await executor.run_light(advisor.advise, merged)
    # Copy the profile for the answer.
    public = {k: v for k, v in profile.items()}
    # Add the public part of the context.
    public["context"] = _public({k: v for k, v in ctx.items()})
    # Return the profile and the advice as an Outcome.
    return Outcome({"profile": public, **advice}, qid, counts)
