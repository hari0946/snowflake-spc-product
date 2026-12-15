# Import the datetime type, used for the time windows.
from datetime import datetime
# Import Any, a type hint that means "any kind of value".
from typing import Any

# Import numpy, a library for number calculations.
import numpy as np
# Import pandas, a library for working with tables of data.
import pandas as pd

# Import the executor that runs heavy calculations off the main thread.
from app import executor
# Import the database helper functions.
from app.db import repo
# Import the errors this file can raise.
from app.errors import InvalidInput, ParameterNotFound
# Import a helper that makes a chart description with no subgroup rule.
from app.services.basic_stats import _no_subgroups
# Import the result holder used by the services.
from app.services.charts import Outcome
# Import the function that loads the readings.
from app.services.measurements import load_measurements
# Import the multivariate calculations under the short name "mv".
from app.spc import multivariate as mv


# Define a helper that removes the time zone from a time.
def _naive(dt: datetime) -> datetime:
    # Return the time without a time zone, or as it is if it has none.
    return dt.replace(tzinfo=None) if dt.tzinfo else dt


# Define the function that loads the readings of several parameters side by side.
async def load_vectors(param_ids: list[int], w) -> tuple[pd.DataFrame, int, str]:
    # Description text: only times that all parameters share are kept; it returns the table, the number of dropped units and the last query id.
    """Readings of the parameters aligned on identical MEASURED_AT. Returns (frame: MEASURED_AT, MEASUREMENT_ID, one column per parameter,
    units dropped because a parameter had no reading at that time, last query id)."""
    # If any parameter id appears twice, do the next line.
    if len(set(param_ids)) != len(param_ids):
        # Refuse because the ids must be different.
        raise InvalidInput("param_ids must be distinct")
    # Start with no merged table, a zero count and an empty query id.
    merged, total, qid = None, 0, ""
    # Go through each parameter id.
    for pid in param_ids:
        # If the parameter does not exist, do the next line.
        if (await repo.fetch_parameter(pid)).row is None:
            # Refuse with a "parameter not found" error.
            raise ParameterNotFound(pid)
        # Load the readings of this parameter in the window.
        m = await load_measurements(_no_subgroups(pid), _naive(w.from_), _naive(w.to), None, None)
        # Remember the id of the last query.
        qid = m.query_ids[-1]
        # Keep the time, id and value, drop repeated times, and name the value column after the parameter.
        f = m.frame[["MEASURED_AT", "MEASUREMENT_ID", "VALUE"]].drop_duplicates("MEASURED_AT").rename(columns={"VALUE": f"v{pid}"})
        # If this is the first parameter, do the next line.
        if merged is None:
            # Start the merged table with it, calling the reading id the unit id.
            merged = f.rename(columns={"MEASUREMENT_ID": "UNIT_ID"})
        # Otherwise do the next line.
        else:
            # Join this parameter's values onto the merged table by time.
            merged = merged.merge(f.drop(columns="MEASUREMENT_ID"), on="MEASURED_AT", how="outer")
        # Remember the largest number of readings of any parameter.
        total = max(total, len(f))
    # Remember how many rows there were after joining.
    union = len(merged)
    # Drop rows with a missing value, sort by time and renumber the rows.
    merged = merged.dropna().sort_values("MEASURED_AT").reset_index(drop=True)
    # Return the table, the number of dropped rows and the query id.
    return merged, union - len(merged), qid


# Define a helper that gets the values of the chosen parameters as a number table.
def _values(f: pd.DataFrame, param_ids) -> np.ndarray:
    # Return the value columns, in the order of the parameters, as decimal numbers.
    return f[[f"v{p}" for p in param_ids]].to_numpy(dtype="float64")


# Define a helper that runs a calculation on a worker thread.
async def _run(fn, *a, **k):
    # Start a block that catches bad input.
    try:
        # Run the function on a worker thread and return its answer.
        return await executor.run_light(fn, *a, **k)
    # If the calculation says the input is wrong, catch that error.
    except ValueError as e:
        # Turn it into a clear "invalid input" answer.
        raise InvalidInput(str(e)) from None


# Define a helper that works out each parameter's share of a T-squared value.
def _contribs(param_ids, d, t2):
    # For each parameter, build a record with its id, its contribution and its share of the total.
    return [{"param_id": p, "d": None if not np.isfinite(x) else float(x), "share": None if not (np.isfinite(x) and t2 > 0) else float(x / t2)}
            # Do this for every parameter and its contribution.
            for p, x in zip(param_ids, d)]


# Define a helper that loads the baseline and the optional scoring readings.
async def _load_both(req):
    # Load the baseline readings.
    base, drop_b, q = await load_vectors(req.param_ids, req.baseline)
    # Start with no scoring readings and zero dropped.
    score, drop_s = None, 0
    # If scoring readings were asked for, do the next lines.
    if req.score is not None:
        # Load the scoring readings.
        score, drop_s, q = await load_vectors(req.param_ids, req.score)
    # Return both tables, the total dropped rows and the query id.
    return base, score, drop_b + drop_s, q


# Define the function that builds the Hotelling T-squared chart for single readings.
async def t2_individual(req) -> Outcome:
    # Load the baseline and the scoring readings.
    base, score, dropped, q = await _load_both(req)
    # Calculate the T-squared values for the baseline and the scoring readings.
    r = await _run(mv.hotelling_t2_individual_readings, _values(base, req.param_ids),
                   # Pass the scoring values (or none), the significance level and the covariance method.
                   None if score is None else _values(score, req.param_ids), req.alpha, req.cov_method)
    # Start an empty list of points.
    pts = []
    # Go through the baseline (phase I) and the scoring readings (phase II) with their values and limits.
    for f, t2s, phase, ucl, cons in ((base, r.t2_baseline, "I", r.ucl_phase1, None),
                                     # Pick the phase II limit and its contributions for the scoring readings.
                                     (score, r.t2_new, "II", r.ucl_phase2, r.contributions_new)):
        # If there are no readings for this phase, do the next line.
        if f is None:
            # Skip to the next phase.
            continue
        # Get the values of this phase as numbers.
        vals = _values(f, req.param_ids)
        # Go through each row.
        for i in range(len(f)):
            # Use the contributions that were calculated, or work them out for this row.
            c = cons[i] if cons is not None else mv.t2_contributions(vals[i] - r.mean, r.cov, float(t2s[i]))
            # Add a point with its id, time, values and T-squared value.
            pts.append({"unit_id": int(f["UNIT_ID"].iloc[i]), "t": f["MEASURED_AT"].iloc[i], "values": vals[i].tolist(), "t2": float(t2s[i]),
                        # Add the phase, the limit, whether it is a signal and the contributions.
                        "phase": phase, "ucl": ucl, "signal": bool(t2s[i] > ucl), "contributions": _contribs(req.param_ids, c, float(t2s[i]))})
    # Return the baseline summary with the mean, the covariance and the limits.
    return Outcome({"baseline": {"m": r.m, "p": r.p, "mean": r.mean.tolist(), "cov": r.cov.tolist(), "cond_number": r.cond_number,
                                 # Add the number of dropped units and the covariance method.
                                 "ucl_phase1": r.ucl_phase1, "ucl_phase2": r.ucl_phase2, "dropped_units": dropped, "cov_method": r.cov_method},
                    # Add the list of points, with the query id.
                    "points": pts}, q)


# Define a helper that cuts the readings into groups of n.
def _groups(f: pd.DataFrame, param_ids, n: int):
    # Get the values as numbers.
    v = _values(f, param_ids)
    # Work out how many full groups there are.
    k = len(v) // n
    # Return the groups and the time of the last reading in each group.
    return [v[i * n:(i + 1) * n] for i in range(k)], [f["MEASURED_AT"].iloc[(i + 1) * n - 1] for i in range(k)]


# Define the function that builds the Hotelling T-squared chart for subgroups.
async def t2_subgroups(req) -> Outcome:
    # Load the baseline and the scoring readings.
    base, score, dropped, q = await _load_both(req)
    # Cut the baseline into subgroups.
    bg, bt = _groups(base, req.param_ids, req.subgroup_size)
    # Cut the scoring readings into subgroups, if there are any.
    sg, st = ([], []) if score is None else _groups(score, req.param_ids, req.subgroup_size)
    # Calculate the T-squared values for phase I and phase II.
    r = await _run(mv.hotelling_t2_subgroups_phase_ii, bg, sg or None, req.alpha, req.target)
    # Start an empty list of points and a counter for subgroup ids.
    pts, sid = [], 0
    # Go through the baseline (phase I) and the scoring subgroups (phase II) with their values and limits.
    for groups, times, t2s, phase, ucl, cons in ((bg, bt, r.t2_baseline, "I", r.ucl_phase1, None), (sg, st, r.t2_new, "II", r.ucl_phase2, r.contributions_new)):
        # Go through each subgroup in this phase.
        for i, g in enumerate(groups):
            # Count up the subgroup id.
            sid += 1
            # Use the contributions that were calculated, or work them out for this subgroup.
            c = cons[i] if cons is not None else [x * len(g) for x in mv.t2_contributions(g.mean(axis=0) - r.grand_mean, r.cov, float(t2s[i]) / len(g))]
            # Add a point with its id, time, size and mean values.
            pts.append({"subgroup_id": sid, "t": times[i], "n": len(g), "mean_vec": g.mean(axis=0).tolist(), "t2": float(t2s[i]), "phase": phase,
                        # Add the limit, whether it is a signal and the contributions.
                        "ucl": ucl, "signal": bool(t2s[i] > ucl), "contributions": _contribs(req.param_ids, c, float(t2s[i]))})
    # Return the baseline summary with the sizes and the limits.
    return Outcome({"baseline": {"m": r.m, "n": r.n, "p": r.p, "df2": r.df2, "ucl_phase1": r.ucl_phase1, "ucl_phase2": r.ucl_phase2,
                                 # Add the condition number, whether it is approximate and the dropped units, with the list of points and the query id.
                                 "cond_number": r.cond_number, "approximate": r.approximate, "dropped_units": dropped}, "points": pts}, q)


# Define a helper that calculates the mean and the covariance of the baseline.
def _moments(base: pd.DataFrame, param_ids):
    # Get the baseline values as numbers.
    x = _values(base, param_ids)
    # If there are too few rows for the number of parameters, do the next lines.
    if len(x) < len(param_ids) + 2:
        # Import the error for too little data.
        from app.errors import InsufficientData
        # Raise it, saying how many rows were found and how many are needed.
        raise InsufficientData(len(x), len(param_ids) + 2)
    # Return the mean of each parameter and the covariance table.
    return x.mean(axis=0), np.cov(x, rowvar=False, ddof=1)


# Define a helper that finds where a corrective action restarts the chart; it waits for the database.
async def _restarts(req, f: pd.DataFrame):
    # Description text: the row numbers where such an event happened on the machine of the first parameter.
    """Row indices at which a recorded corrective action restarts the chart (ACTION_RESET_EVENT_TYPES events of the first parameter's machine)."""
    # Import the app settings here, where they are needed.
    from app import appconfig
    # Import the helper that tidies event type names.
    from app.spc.subgroups import normalise_event_type
    # If there are no readings, do the next line.
    if f is None or not len(f):
        # Return an empty list.
        return []
    # Find the machine of the first parameter.
    machine = ((await repo.fetch_parameter(req.param_ids[0])).row or {}).get("MACHINE_ID")
    # Load the events of that machine between the first and the last reading.
    ev = (await repo.fetch_events(machine, f["MEASURED_AT"].iloc[0].to_pydatetime(), f["MEASURED_AT"].iloc[-1].to_pydatetime())).frame
    # Work out which event types count as a restart, from the request or from the settings.
    want = {normalise_event_type(t) for t in (getattr(req, "restart_event_types", None) or appconfig.get_action_reset_event_types())}
    # Collect the start times of the matching events.
    ts = [pd.Timestamp(s) for e, s in zip(ev["EVENT_TYPE"], ev["STARTED_AT"]) if normalise_event_type(e) in want and pd.notna(s)]
    # Get the reading times as a list.
    times = f["MEASURED_AT"].to_numpy()
    # Return the sorted row numbers of the readings that start at or after each restart time.
    return sorted({int(np.searchsorted(times, np.datetime64(t))) for t in ts if f["MEASURED_AT"].iloc[0] <= t <= f["MEASURED_AT"].iloc[-1]})


# Define the function that builds the MEWMA chart.
async def mewma(req) -> Outcome:
    # Load the baseline and the scoring readings.
    base, score, dropped, q = await _load_both(req)
    # Calculate the mean and the covariance of the baseline.
    mu, cov = _moments(base, req.param_ids)
    # Use the scoring readings if they exist, otherwise the baseline.
    f = score if score is not None else base
    # Calculate the MEWMA values, with the restarts found above.
    r = await _run(mv.mewma, _values(f, req.param_ids), mu, cov, req.lambda_, req.arl0, await _restarts(req, f))
    # Get the values as numbers.
    vals = _values(f, req.param_ids)
    # Build one point per reading with its id, time, values and smoothed values.
    pts = [{"unit_id": int(f["UNIT_ID"].iloc[i]), "t": f["MEASURED_AT"].iloc[i], "values": vals[i].tolist(), "z": r.z[i].tolist(),
            # Add the T-squared value and whether it is a signal.
            "t2": float(r.t2[i]), "signal": bool(r.signal[i])} for i in range(len(f))]
    # Return the design and the points, with the number of dropped units and the query id.
    return Outcome({"design": {"p": r.p, "lambda_": r.lam, "H": r.H, "arl0": r.arl0, "h_source": r.h_source}, "points": pts, "dropped_units": dropped}, q)


# Define the function that builds the multivariate CUSUM chart.
async def mcusum(req) -> Outcome:
    # Load the baseline and the scoring readings.
    base, score, dropped, q = await _load_both(req)
    # Calculate the mean and the covariance of the baseline.
    mu, cov = _moments(base, req.param_ids)
    # Use the scoring readings if they exist, otherwise the baseline.
    f = score if score is not None else base
    # Calculate the multivariate CUSUM values, with the restarts found above.
    r = await _run(mv.mcusum_crosier, _values(f, req.param_ids), mu, cov, req.k, req.arl0, await _restarts(req, f))
    # Get the values as numbers.
    vals = _values(f, req.param_ids)
    # Build one point per reading with its id, time, values and the CUSUM value.
    pts = [{"unit_id": int(f["UNIT_ID"].iloc[i]), "t": f["MEASURED_AT"].iloc[i], "values": vals[i].tolist(), "c": float(r.c[i]),
            # Add the other CUSUM numbers and whether it is a signal.
            "s": r.s[i].tolist(), "y": float(r.y[i]), "signal": bool(r.signal[i])} for i in range(len(f))]
    # Return the design, the points and the direction estimate.
    return Outcome({"design": {"p": r.p, "k": r.k, "h": r.h, "arl0": r.arl0}, "points": pts, "direction_estimate": r.direction_estimate,
                    # Add the number of dropped units, with the query id.
                    "dropped_units": dropped}, q)


# Define the function that builds the principal component charts.
async def pca(req) -> Outcome:
    # Load the baseline and the scoring readings.
    base, score, dropped, q = await _load_both(req)
    # Use the scoring readings if they exist, otherwise the baseline.
    f = score if score is not None else base
    # Fit the model on the baseline and score the readings.
    model, sc = await _run(mv.pca_charts_t2_and_spe, _values(base, req.param_ids), _values(f, req.param_ids), req.scaling, req.a, req.var_target, req.alpha)
    # Find the parameters that were kept in the model.
    kept = [req.param_ids[j] for j in model.kept]
    # Find the parameters that were left out, for example with no variation.
    excluded = [req.param_ids[j] for j in model.excluded]
    # Start an empty list of points.
    pts = []
    # Go through each reading.
    for i in range(len(f)):
        # Take the squared prediction error, or none if the model uses all components.
        spe = None if model.spe_ucl is None and model.a == model.p else float(sc["spe"][i])
        # Add a point with its id, time, T-squared value and squared prediction error.
        pts.append({"unit_id": int(f["UNIT_ID"].iloc[i]), "t": f["MEASURED_AT"].iloc[i], "t2": float(sc["t2"][i]), "spe": spe,
                    # Add whether each chart signals.
                    "t2_signal": bool(sc["t2"][i] > model.t2_ucl), "spe_signal": bool(model.spe_ucl is not None and sc["spe"][i] > model.spe_ucl),
                    # Add the scores and the contribution of each parameter to the error.
                    "scores": sc["scores"][i].tolist(), "spe_contrib": [{"param_id": p, "value": float(v)} for p, v in zip(kept, sc["spe_contrib"][i])]})
    # Return the model summary with the limits.
    return Outcome({"a": model.a, "explained_variance": model.explained_variance, "t2_ucl": model.t2_ucl, "spe_ucl": model.spe_ucl, "m": model.m,
                    # Add the number of parameters, the scaling and the excluded parameter ids.
                    "p": model.p, "scaling": model.scaling, "excluded_param_ids": excluded,
                    # Add a warning if any parameter was excluded, the list of points, the dropped units and the query id.
                    "warnings": ["ZERO_VARIANCE_PARAMETER_EXCLUDED"] if excluded else [], "points": pts, "dropped_units": dropped}, q)


# Define the function that builds the generalized variance chart.
async def generalized_variance(req) -> Outcome:
    # Load the baseline readings.
    base, dropped, q = await load_vectors(req.param_ids, req.baseline)
    # Cut them into subgroups.
    g, times = _groups(base, req.param_ids, req.subgroup_size)
    # Calculate the chart from the subgroups.
    r = await _run(mv.generalized_variance_chart, g, req.limit_form, req.alpha)
    # Keep the limits.
    L = r.limits
    # Build one point per subgroup with its id, time and size.
    pts = [{"subgroup_id": i + 1, "t": times[i], "n": req.subgroup_size, "det_s": float(d),
            # Add the determinant and the signals for high and low values.
            "signals": (["beyond_limit_high"] if d > L.ucl else []) + (["beyond_limit_low"] if d < L.lcl else [])} for i, d in enumerate(r.det_s)]
    # Return the points and the limits.
    return Outcome({"points": pts, "limits": {"cl": L.cl, "ucl": L.ucl, "lcl": L.lcl, "lcl_is_clamped": L.lcl_is_clamped, "det_sigma": L.det_sigma,
                                              # Add the remaining limit numbers.
                                              "b1": L.b1, "b2": L.b2, "n": L.n, "p": L.p, "limit_form": L.form},
                    # Add whether the process is in control, the dropped units and the query id.
                    "in_control": r.in_control, "dropped_units": dropped}, q)


# Define the function that calculates Mahalanobis distances.
async def mahalanobis(req) -> Outcome:
    # If the robust method was asked for, do the next line.
    if req.robust:
        # Refuse because it is not available yet.
        raise InvalidInput("robust = true (minimum covariance determinant) is not available yet")
    # Load the reference readings.
    ref, dropped, q = await load_vectors(req.param_ids, req.reference)
    # Start with no scoring values and the ids of the reference readings.
    score, ids = None, [int(i) for i in ref["UNIT_ID"]]
    # If the scoring values were sent as a list, do the next lines.
    if isinstance(req.score, list):
        # Turn them into a table of numbers.
        score = np.asarray(req.score, dtype="float64")
        # Add empty ids for them.
        ids += [None] * len(score)
    # Otherwise, if scoring readings were asked for from the database, do the next lines.
    elif req.score is not None:
        # Load those readings.
        sf, d2, q = await load_vectors(req.param_ids, req.score)
        # Add their dropped units to the total.
        dropped += d2
        # Get their values as numbers.
        score = _values(sf, req.param_ids)
        # Add their ids.
        ids += [int(i) for i in sf["UNIT_ID"]]
    # Calculate the distances.
    mom, pts = await _run(mv.mahalanobis_distance, _values(ref, req.param_ids), score, req.alpha, req.cutoff)
    # Return the summary with the mean and the covariance.
    return Outcome({"m": mom["m"], "p": mom["p"], "mean": mom["mean"].tolist(), "cov": mom["cov"].tolist(), "cond_number": mom["cond_number"],
                    # Add the number of dropped units.
                    "dropped_units": dropped,
                    # Add one point per unit with its distance and cutoff.
                    "points": [{"unit_id": u, "d2": p.d2, "in_reference": p.in_reference, "cutoff": p.cutoff, "cutoff_type": p.cutoff_type,
                                # Add whether each unit is an outlier, with the query id.
                                "is_outlier": p.is_outlier} for u, p in zip(ids, pts)]}, q)


# Define the function that calculates the multivariate capability.
async def capability(req) -> Outcome:
    # Load the readings of all parameters.
    f, dropped, q = await load_vectors(req.param_ids, req.window)
    # Start empty lists of lower and upper specification limits.
    lsl, usl = [], []
    # Go through each parameter id.
    for pid in req.param_ids:
        # Load the parameter row.
        row = (await repo.fetch_parameter(pid)).row
        # Read its lower and upper specification limit.
        l, u = row.get("LSL"), row.get("USL")
        # Add the lower limit, or none if it is missing.
        lsl.append(None if l is None or pd.isna(l) else float(l))
        # Add the upper limit, or none if it is missing.
        usl.append(None if u is None or pd.isna(u) else float(u))
    # Calculate the multivariate capability.
    r = await _run(mv.multivariate_capability_mcp, _values(f, req.param_ids), lsl, usl)
    # Return the summary with the capability numbers.
    return Outcome({"m": r.m, "p": r.p, "mcp": r.mcp, "mcpm": r.mcpm, "expected_ppm_joint": r.expected_ppm_joint,
                    # Add the Pp and Ppk of each parameter.
                    "per_param": [{"param_id": req.param_ids[d["index"]], "pp": d["pp"], "ppk": d["ppk"]} for d in r.per_param],
                    # Add the method and the warnings.
                    "method": r.method, "stability_ok": None, "normality_warning": r.normality_warning, "warnings": r.warnings,
                    # Add the number of dropped units, with the query id.
                    "dropped_units": dropped}, q)
