# Import datetime, used to describe the start and end times of a reading window.
from datetime import datetime
# Import Any so a dictionary can hold values of mixed types.
from typing import Any

# Import numpy, the maths library for working with lists of numbers.
import numpy as np
# Import pandas, the table library used for readings and time stamps.
import pandas as pd
# Import the statistics tools from scipy, such as the normality test.
from scipy import stats

# Import the app settings and the executor that runs heavy work off the main thread.
from app import appconfig, executor
# Import repo, the helper that reads data from the database.
from app.db import repo
# Import the custom errors this file raises when something is wrong with the request or the data.
from app.errors import InsufficientData, InvalidInput, ParameterNotFound, PreconditionFailed
# Import a helper that builds a chart setting with no subgroups.
from app.services.basic_stats import _no_subgroups
# Import Outcome, the standard wrapper for a result sent back to the API.
from app.services.charts import Outcome
# Import the function that loads the readings for a parameter.
from app.services.measurements import load_measurements
# Import the basic statistics formulas.
from app.spc import basic_stats
# Import the capability formulas under the short name cap.
from app.spc import capability as cap
# Import the logic checks (stability, normality, verdicts).
from app.spc import logic
# Import the table of SPC constants, such as d2.
from app.spc import constants

# Set the smallest number of readings (30) needed for a trustworthy capability result.
MIN_N = 30


# Define a helper that turns a value into a plain float, or None if it is missing.
def _num(v):
    # Return None for a missing or not-a-number value, otherwise return the value as a float.
    return None if v is None or (isinstance(v, float) and np.isnan(v)) or pd.isna(v) else float(v)


# Define an async function that loads the spec limits and target of one parameter.
async def _parameter(param_id: int) -> dict:
    # Fetch the parameter row from the database and keep only the row.
    row = (await repo.fetch_parameter(param_id)).row
    # Check whether no row was found.
    if row is None:
        # If the parameter does not exist, stop with a "parameter not found" error.
        raise ParameterNotFound(param_id)
    # Read the lower limit, upper limit and target from the row and turn each into a float or None.
    lsl, usl, tgt = _num(row.get("LSL")), _num(row.get("USL")), _num(row.get("TARGET"))
    # Check that when both limits exist the upper limit is above the lower limit.
    if lsl is not None and usl is not None and not usl > lsl:
        # If not, stop with an error saying the limits are in the wrong order.
        raise PreconditionFailed("INVALID_SPEC_LIMITS", "LSL must be below USL on the parameter", lsl=lsl, usl=usl)
    # Check that the target, when given, lies between the two limits.
    if tgt is not None and ((lsl is not None and tgt < lsl) or (usl is not None and tgt > usl)):
        # If the target is outside the limits, stop with an invalid input error.
        raise InvalidInput("TARGET must lie inside the specification")
    # Return the three numbers in a small dictionary.
    return {"lsl": lsl, "usl": usl, "target": tgt}


# Define an async function that loads the readings for a capability study, with optional subgrouping.
async def _readings(param_id, t_from, t_to, machine_id, product_id, subgroup_size=None, subgroup_seconds=None, exclusions=True):
    # Start from a chart setting that has no subgroups.
    chart = _no_subgroups(param_id)
    # Check whether the caller asked for any subgrouping.
    if subgroup_size is not None or subgroup_seconds is not None:
        # Check that the caller did not give both a size and a time length for subgroups.
        if (subgroup_size is None) == (subgroup_seconds is None):
            # If both or neither were given, stop with an error asking for only one.
            raise InvalidInput("give at most one of subgroup_size or subgroup_seconds")
        # Put the chosen subgroup mode, size and seconds into the chart setting.
        chart.update(SUBGROUP_MODE="size" if subgroup_size is not None else "time", SUBGROUP_SIZE=subgroup_size, SUBGROUP_SECONDS=subgroup_seconds)
    # Load the readings from the database for the chosen time window, machine and product.
    m = await load_measurements(chart, t_from, t_to, machine_id, product_id, apply_exclusions=exclusions)
    # Keep just the table of readings.
    f = m.frame
    # Take the VALUE column as a list of decimal numbers.
    values = f["VALUE"].to_numpy(dtype="float64")
    # If subgroup keys exist, split the values into one list per subgroup; otherwise use None.
    groups = basic_stats.split_by_key(values, f["SUBGROUP_KEY"].tolist()) if "SUBGROUP_KEY" in f and f["SUBGROUP_KEY"].notna().any() else None
    # Return the loaded data, the values and the subgroups.
    return m, values, groups


# Define a helper that checks whether the readings look stable over time.
def _stable(values: np.ndarray) -> bool:
    # Explain in a note that stable means no reading is beyond the average plus or minus three sigma limits.
    """Stability gate: no individual reading beyond mean +- 3 MR-bar/d2(2) (time order)."""
    # Check whether there are fewer than 3 readings.
    if len(values) < 3:
        # With so few readings, treat the process as stable.
        return True
    # Estimate sigma from the average jump between neighbouring readings divided by d2.
    s = float(np.mean(np.abs(np.diff(values))) / constants.d2(2))
    # Return True if sigma is zero or every reading is within three sigma of the average.
    return bool(s == 0 or np.all(np.abs(values - values.mean()) <= 3 * s))


# Define a helper that checks whether the readings look normally distributed.
def _normal(values: np.ndarray) -> bool:
    # Return True only if there are 3 to 5000 readings, they vary, and the Shapiro test p-value is at least 0.05.
    return bool(len(values) >= 3 and values.std() > 0 and len(values) <= 5000 and stats.shapiro(values).pvalue >= 0.05)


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


# Define the function that calculates all capability indices from the values.
def _indices(values, groups, lsl, usl, target, confidence, interval, cpm_sigma, overall_unbiased, shift) -> dict:
    # Count the readings.
    n = len(values)
    # Calculate the within-subgroup sigma (short-term spread).
    w = cap.within_sigma(values, groups)
    # Calculate the overall sigma (long-term spread) and its degrees of freedom.
    so, dfo = cap.overall_sigma(values, overall_unbiased)
    # Calculate the average of the readings.
    mean = float(values.mean())
    # Start the result dictionary with the basic numbers: count, mean, limits, target and sigmas.
    d: dict[str, Any] = {"n": n, "mean": mean, "lsl": lsl, "usl": usl, "target": target, "sigma_within": w.sigma, "sigma_within_method": w.method,
                         # Add the overall sigma, degrees of freedom and the overall-to-within ratio.
                         "sigma_overall": so, "df_within": w.df, "df_overall": dfo, "overall_over_within": w.overall_over_within,
                         # Add the confidence settings, a low-count flag and the shift convention.
                         "confidence": confidence, "interval_type": interval, "low_n": n < MIN_N, "shift_convention": shift,
                         # Add empty lists for reason codes and warnings that will be filled below.
                         "reason_codes": [], "warnings": []}
    # Add any warnings from the within-sigma calculation.
    d["warnings"].extend(w.warnings or [])
    # Record whether the within or overall sigma is zero.
    zero_w, zero_o = not w.sigma > 0, not so > 0
    # If either sigma is zero, do the next line.
    if zero_w or zero_o:
        # Add the ZERO_VARIANCE reason code because the indices cannot be trusted.
        d["reason_codes"].append("ZERO_VARIANCE")
    # Calculate the one-sided capability values Cpu and Cpl.
    d["cpu"], d["cpl"] = cap.cpu_and_cpl(mean, w.sigma, lsl, usl)
    # Calculate Cp, the spread of the specification against the process spread.
    d["cp"] = cap.cp(w.sigma, lsl, usl)
    # Check whether a limit is missing on either side.
    if lsl is None or usl is None:
        # If so, add a reason code saying the spec has only one side.
        d["reason_codes"].append("ONE_SIDED_SPEC")
    # Check whether both limits are missing.
    if lsl is None and usl is None:
        # If both are missing, stop with an error because capability needs at least one limit.
        raise PreconditionFailed("SPEC_REQUIRED", "The parameter has no specification limit (DIM_PARAMETER.LSL / USL)")
    # Calculate Cpk and which side it comes from.
    d["cpk"], d["cpk_side"] = cap.cpk(mean, w.sigma, lsl, usl)
    # Calculate the overall indices Ppu, Ppl, Pp and Ppk.
    pp = cap.ppu_ppl_pp_ppk(mean, so, lsl, usl)
    # Store the four overall indices in the result.
    d.update(ppu=pp["ppu"], ppl=pp["ppl"], pp=pp["pp"], ppk=pp["ppk"])
    # Calculate the ratio of Ppk to Cpk, or None if it cannot be done.
    d["ppk_over_cpk"] = None if d["ppk"] is None or not d["cpk"] else d["ppk"] / d["cpk"]
    # Loop over Cp, Cpk, Pp and Ppk with the values and degrees of freedom needed for their intervals.
    for key, kind, val, nu in (("cp", "cp", d["cp"], w.df), ("cpk", "cpk", d["cpk"], w.df), ("pp", "cp", d["pp"], dfo), ("ppk", "cpk", d["ppk"], dfo)):
        # Only continue if the value exists and there is at least one degree of freedom.
        if val is not None and nu >= 1:                                       # nu < 1: no interval
            # Calculate the confidence interval for this index.
            ci = cap.capability_confidence_intervals(val, kind, n, nu, confidence, interval)
            # Store its lower and upper limits in the result.
            d[f"{key}_lower"], d[f"{key}_upper"] = ci["lower"], ci["upper"]
    # Store the degrees of freedom used for Cp.
    d["cp_df"] = w.df
    # Calculate the capability ratio Cr from the within sigma.
    d["cr"] = cap.capability_ratio_cr(w.sigma, lsl, usl)
    # Calculate the performance ratio Pr from the overall sigma.
    d["pr"] = cap.capability_ratio_cr(so, lsl, usl)
    # Calculate the centring index k, how far the mean is from the middle of the spec.
    k = cap.centring_index_k(mean, lsl, usl)
    # If k could be calculated, do the next lines.
    if k:
        # Store k, its signed value, the capability lost and the Cpk if perfectly centred.
        d.update(k=k["k"], k_signed=k["k_signed"], capability_lost_pct=k["capability_lost_pct"], cpk_potential_if_centred=d["cp"])
        # Check whether the mean is outside the specification.
        if k["mean_outside"]:
            # If so, add a warning.
            d["warnings"].append("MEAN_OUTSIDE_SPECIFICATION")
        # Check whether a target exists.
        if target is not None:
            # If so, store how far the mean is from the target.
            d["target_offset"] = mean - target
    # Choose which sigma to use for Cpm, the within or the overall one.
    ks = w.sigma if cpm_sigma == "within" else so
    # Store which sigma kind was chosen.
    d["cpm_sigma_kind"] = cpm_sigma
    # Check whether the target is missing.
    if target is None:
        # If so, record that the target is required for Cpm.
        d["cpm_target_reason"] = "TARGET_REQUIRED"
    # Calculate Cpm and Cpmk, the indices that also punish being off target.
    d["cpm"], d["cpmk"] = cap.cpm_taguchi(mean, ks, target, lsl, usl), cap.cpmk(mean, ks, target, lsl, usl)
    # Record which side or sides were used for Cpmk.
    d["cpmk_side"] = "both" if lsl is not None and usl is not None else "upper" if usl is not None else "lower"       # which side(s) the Cpmk used
    # Check whether both limits and a target exist.
    if lsl is not None and usl is not None and target is not None:
        # If so, record whether the target sits exactly in the middle of the limits.
        d["target_is_midpoint"] = abs(target - (lsl + usl) / 2) < 1e-12
    # Calculate the Z values for the within and overall sigma.
    zw, zo = cap.z_usl_z_lsl_z_bench(mean, w.sigma, lsl, usl), cap.z_usl_z_lsl_z_bench(mean, so, lsl, usl)
    # Loop over the two Z results with their labels.
    for tag, z in (("within", zw), ("overall", zo)):
        # If this Z result exists, do the next line.
        if z:
            # Store the Z upper, Z lower, Z benchmark and total out-of-spec probability under that label.
            d[f"z_usl_{tag}"], d[f"z_lsl_{tag}"], d[f"z_bench_{tag}"], d[f"p_total_{tag}"] = z["z_usl"], z["z_lsl"], z["z_bench"], z["p_total"]
    # Record whether the overall Z benchmark was capped at a maximum value.
    d["z_bench_capped"] = bool(zo and zo["z_bench_capped"])
    # Calculate the sigma level from the two Z benchmarks and the shift convention.
    sl = cap.sigma_level(zo["z_bench"] if zo else None, zw["z_bench"] if zw else None, shift)
    # Store the sigma level, its basis and the actual shift.
    d.update(sigma_level=sl["sigma_level"], sigma_level_basis=sl["sigma_level_basis"], z_shift_actual=sl["z_shift_actual"])
    # Calculate the short-term sigma level from Cpk.
    d["sigma_level_st"] = cap.sigma_level_short_term(d["cpk"])
    # If the within Z benchmark exists, do the next lines.
    if zw and zw["z_bench"] is not None:
        # Calculate the Z shift between short-term and long-term performance.
        zs = cap.z_shift(zw["z_bench"], shift, zo["z_bench"] if zo and zo["z_bench"] is not None else None)
        # Store the short-term Z, the conventional and measured long-term Z values,
        d.update(z_st=zs["z_st"], z_lt_conventional=zs["z_lt_conventional"], z_lt_measured=zs["z_lt_measured"],
                 # and the matching parts-per-million figures.
                 ppm_lt_conventional=zs["ppm_lt_conventional"], ppm_lt_measured=zs["ppm_lt_measured"])
    # Start the dictionary of expected out-of-spec parts per million.
    d["expected"] = {
        # Add the expected values for the within sigma, or None if that sigma is zero.
        **{f"{k_}_within": None if zero_w else v for k_, v in cap.expected_parts_per_million(mean, w.sigma, lsl, usl).items() if k_ != "zero_sigma"},
        # Add the expected values for the overall sigma and mark the model as normal.
        **{f"{k_}_overall": v for k_, v in cap.expected_parts_per_million(mean, so, lsl, usl).items() if k_ != "zero_sigma"}, "distribution": "normal"}
    # Calculate the yield statistics from the readings.
    y = cap.yield_stat(values, mean, so, None if zero_w else w.sigma, lsl, usl)
    # Add them to the result.
    d.update(y)
    # Run the normality check on the readings.
    nrm = logic.normality_assumption(values)
    # Store the normality test name, statistic, p-value, size, shape numbers and status.
    d["normality"] = {k_: nrm[k_] for k_ in ("test", "statistic", "p_value", "n")} | {"skewness": nrm.get("skewness"), "kurtosis": nrm.get("kurtosis"), "status": nrm["status"], "next_steps": nrm.get("next_steps", [])}
    # Add any normality warnings that are not already listed.
    d["warnings"].extend(w_ for w_ in nrm["warnings"] if w_ not in d["warnings"])
    # Store the data-quantity gates, such as whether there are enough readings.
    d["gates"] = {"normality_ok": nrm["normality_ok"], **{k_: v_ for k_, v_ in logic.how_much_data_for_capability(n, None if groups is None else len(groups)).items() if k_ in ("n_ok", "n_preferred")}}
    # Copy the normality result next to the expected figures so both travel together.
    d["expected"]["normality_ok"] = nrm["normality_ok"]                                    # the normality gate travels with the expected figures
    # List which spec sides are missing, because a missing side counts as zero.
    d["expected"]["sides_missing"] = [name for name, v in (("lower", lsl), ("upper", usl)) if v is None]     # a missing side contributes 0 and is labelled
    # Store whether normality was acceptable for the expected yield.
    d["yield_expected_normality_ok"] = nrm["normality_ok"]
    # Return the finished result dictionary.
    return d


# Define the main async function that produces the full capability result for a parameter.
async def capability(param_id, t_from, t_to, machine_id, product_id, subgroup_size, subgroup_seconds, confidence, interval, cpm_sigma,
                     # These are the remaining inputs: transform, sigma choice, strict mode, non-normal method and minimum count.
                     transform, overall_unbiased, strict=False, non_normal=None, min_n=None) -> Outcome:
    # Load the spec limits and target for the parameter.
    spec = await _parameter(param_id)
    # Load the readings and subgroups for the chosen window.
    m, values, groups = await _readings(param_id, t_from, t_to, machine_id, product_id, subgroup_size, subgroup_seconds)
    # Use the default minimum count, or the one the caller gave.
    need = MIN_N if min_n is None else int(min_n)
    # Check whether there are too few readings.
    if len(values) < need:
        # If so, stop with an insufficient data error.
        raise InsufficientData(len(values), need)
    # Pull the lower limit, upper limit and target out of the spec.
    lsl, usl, target = spec["lsl"], spec["usl"], spec["target"]
    # Start an empty dictionary for transformed limits.
    tinfo = {}
    # Remember the original readings for the observed counts later.
    obs_values = values
    # Check whether a data transformation was requested.
    if transform != "none":
        # Check whether it is the Box-Cox transformation.
        if transform == "boxcox":
            # Fit the Box-Cox transformation to the readings in the background.
            fit = await executor.run_light(cap.box_cox_transformation, values)
            # Take the fitted lambda value.
            lam = fit["lambda_hat"]
            # Define a small function that transforms one number with the same lambda.
            tf = lambda v: None if v is None else float(cap.box_cox([v], lam)[0])
            # Transform all the readings.
            values_t = cap.box_cox(values, lam)
            # Transform each subgroup too, if there are subgroups.
            groups = None if groups is None else [cap.box_cox(g, lam) for g in groups]
            # Transform the limits and target so they match the transformed readings.
            tinfo = {"lsl_t": tf(lsl), "usl_t": tf(usl), "target_t": tf(target)}
        # Otherwise use the Johnson transformation.
        else:
            # Fit the Johnson transformation in the background.
            fit = await executor.run_light(cap.johnson_transformation, values, lsl, usl, target)
            # Transform the readings with the fitted Johnson settings.
            values_t = cap.johnson_transform(values, fit["family"], fit["gamma"], fit["eta"], fit["epsilon"], fit["lambda"])
            # Check whether the fit could not cover the specification limits.
            if not fit["transformable"]:
                # If so, stop with an error saying the data cannot be transformed.
                raise PreconditionFailed("NOT_TRANSFORMABLE", "A specification limit lies outside the fitted Johnson range")
            # Transform each subgroup with the same Johnson settings.
            groups = None if groups is None else [cap.johnson_transform(g, fit["family"], fit["gamma"], fit["eta"], fit["epsilon"], fit["lambda"]) for g in groups]
            # Store the transformed limits and target.
            tinfo = {"lsl_t": fit["lsl_t"], "usl_t": fit["usl_t"], "target_t": fit["target_t"]}
        # From here on, use the transformed readings and limits.
        values, lsl, usl, target = values_t, tinfo["lsl_t"], tinfo["usl_t"], tinfo["target_t"]
    # Calculate all the indices in the background, choosing the sigma convention from the settings.
    d = await _run(_indices, values, groups, lsl, usl, target, confidence, interval, cpm_sigma, overall_unbiased or appconfig.get_sigma_convention() == "c4",
                   # Pass the sigma shift setting as the last input.
                   appconfig.get_sigma_shift())
    # Add the transformed limits to the result.
    d.update(tinfo)
    # If all readings fall in one subgroup, there is no within-subgroup spread to measure.
    if groups is not None and len(groups) == 1:        # one subgroup holds all the readings: no within-subgroup estimate, only Pp / Ppk describe the process
        # Loop over every figure that depends on the within-subgroup spread.
        for k_ in ("cp", "cpk", "cpu", "cpl", "cr", "sigma_within", "df_within", "overall_over_within", "cp_lower", "cp_upper", "cpk_lower", "cpk_upper", "cp_df",
                   # This list continues with the remaining within-based figures.
                   "cpk_potential_if_centred", "k", "k_signed", "z_usl_within", "z_lsl_within", "z_bench_within", "p_total_within"):
            # Check whether that figure exists in the result.
            if k_ in d:
                # Replace it with None so it is not shown as a number.
                d[k_] = None
        # Add a reason code explaining why those figures are missing.
        d["reason_codes"] = list(d.get("reason_codes", [])) + ["SINGLE_SUBGROUP_NO_WITHIN"]
    # Import the helper that tells which shift a time belongs to.
    from app.services.logic import shift_of
    # Turn the reading times into dates, or an empty list when there are no readings.
    ts = pd.to_datetime(m.frame["MEASURED_AT"]) if len(m.frame) else pd.Series([], dtype="datetime64[ns]")
    # Record the first and last reading times in the coverage section.
    d["coverage"] = {"from": None if ts.empty else ts.min().isoformat(), "to": None if ts.empty else ts.max().isoformat(),
                     # Record the number of subgroups and the number of shifts covered.
                     "n_subgroups": None if groups is None else len(groups), "n_shifts": len({shift_of(t) for t in ts}),
                     # Record the number of different lots covered, when lot IDs exist.
                     "n_lots": int(m.frame["LOT_ID"].nunique()) if "LOT_ID" in m.frame else None}      # what the capability numbers cover
    # Calculate how many hours the readings span.
    span_h = 0.0 if ts.empty else float((ts.max() - ts.min()).total_seconds() / 3600.0)
    # Read the minimum span in hours from the settings, with 8 hours as the default.
    min_span = appconfig.get_number("CAPABILITY_MIN_SPAN_HOURS", 8.0)                    # chosen default (not supplied); APP_CONFIG overrides
    # Store the span and whether it is long enough.
    d["coverage"]["span_hours"], d["coverage"]["span_ok"] = span_h, bool(span_h >= min_span)
    # Check whether the span is too short.
    if not d["coverage"]["span_ok"]:
        # If so, add a warning that the result may not represent the whole process.
        d.setdefault("warnings", []).append("NOT_REPRESENTATIVE_SHORT_SPAN")
    # Store the transformation name, or None when none was used.
    d["transform"] = None if transform == "none" else transform
    # This condition is always true, so the next lines always run.
    if transform == "none" or True:
        # Count the readings below and above the spec limits and store them as observed counts.
        d["observed"] = {**cap.observed_parts_per_million(obs_values, spec["lsl"], spec["usl"]), "n_excluded_out_of_spec": 0}
    # excluded readings that are out of specification are counted separately so exclusion cannot launder nonconforming product
    # Load the same window again with exclusions switched off to see the excluded readings too.
    _, all_vals, _ = await _readings(param_id, t_from, t_to, machine_id, product_id, exclusions=False)    # the same window, exclusions switched off
    # Check whether more readings exist when exclusions are ignored.
    if len(all_vals) > len(obs_values):
        # Count the out-of-spec readings among all readings.
        full = cap.observed_parts_per_million(all_vals, spec["lsl"], spec["usl"])
        # Work out how many excluded readings were out of spec.
        d["observed"]["n_excluded_out_of_spec"] = max(0, (full["n_below"] + full["n_above"]) - (d["observed"]["n_below"] + d["observed"]["n_above"]))
        # If there are some, do the next lines.
        if d["observed"]["n_excluded_out_of_spec"]:                                          # list the excluded readings that are out of specification
            # List the IDs of the readings that were kept.
            ids = m.frame["MEASUREMENT_ID"].tolist() if "MEASUREMENT_ID" in m.frame else []
            # Load all readings again, including the excluded ones.
            _m_all, _v_all, _g = await _readings(param_id, t_from, t_to, machine_id, product_id, exclusions=False)
            # Make a set of the kept IDs for fast lookup.
            kept = set(ids)
            # Mark readings below the lower limit.
            bad = (_v_all < spec["lsl"]) if spec["lsl"] is not None else np.zeros(len(_v_all), bool)
            # Also mark readings above the upper limit.
            bad = bad | ((_v_all > spec["usl"]) if spec["usl"] is not None else np.zeros(len(_v_all), bool))
            # List the IDs of excluded readings that are out of spec.
            d["observed"]["excluded_out_of_spec_ids"] = [int(i) for i, b in zip(_m_all.frame["MEASUREMENT_ID"], bad) if b and int(i) not in kept]
    # Import the logic service under the short name lsvc.
    from app.services import logic as lsvc
    # Check whether the process was stable in this window.
    stab = await lsvc.stability_gate(param_id, t_from, t_to)
    # If the process is not stable, do the next lines.
    if not stab["stability_ok"]:           # normality is judged only on a stable process: otherwise the test would mix the shifts it should find
        # Clear the normality gate because the test would be unreliable.
        d["gates"]["normality_ok"] = None
        # Mark the normality as not assessed and give the reason.
        d["normality"]["status"], d["normality"]["reason"] = "not_assessed", "PROCESS_NOT_STABLE"
        # Remove the normality rejected warning and add one saying it was not assessed.
        d["warnings"] = [w_ for w_ in d["warnings"] if not w_.startswith("NORMALITY_REJECTED")] + ["NORMALITY_NOT_ASSESSED_PROCESS_NOT_STABLE"]
    # Otherwise, if the normality gate failed, do the next line.
    elif d["gates"]["normality_ok"] is False:
        # Add a warning that the data is not normal.
        d["warnings"].append("NORMALITY_REJECTED")
    # Get the measurement system status for this parameter.
    msa = (await lsvc.msa_status(param_id)).data
    # Add the stability and measurement system results to the gates.
    d["gates"] |= {"stability": stab["stability"], "stability_ok": stab["stability_ok"], "n_signals": stab["n_signals"], "signal_ids": stab["signal_ids"], "msa_status": msa["status"]}
    # Look up whether an engineer accepted normality with a recorded reason.
    acc = await _normality_acceptance(param_id)
    # If so and the normality gate failed, do the next lines.
    if acc is not None and d["gates"]["normality_ok"] is False:       # an engineer accepted normality with a recorded reason (audited): the gate holds, the test result stays visible
        # Store the acceptance record in the result.
        d["normality"]["accepted"] = acc
        # Let the normality gate pass.
        d["gates"]["normality_ok"] = True
        # Swap the rejected warning for one saying an engineer accepted it.
        d["warnings"] = [w_ for w_ in d["warnings"] if w_ != "NORMALITY_REJECTED"] + ["NORMALITY_ACCEPTED_BY_ENGINEER"]
    # Set the overall gate: stable and normal, otherwise the numbers are shown greyed.
    d["gates"]["gates_passed"] = bool(stab["stability_ok"] and d["gates"]["normality_ok"])      # false: the numbers are returned but shown greyed
    # Mark the confidence intervals as valid unless normality failed.
    d["intervals_valid"] = d["gates"]["normality_ok"] is not False                           # the interval formulas assume normal data
    # Check whether the expected figures rest on a failed normality check.
    if d["expected"].get("normality_ok") is False:
        # If so, point to the non-normal method address.
        d["expected"]["non_normal_method"] = f"/api/v1/parameters/{param_id}/capability/non-normal"       # the normal-model figure is never silent
    # Check whether strict mode is on.
    if strict:
        # In strict mode, check whether the process is unstable.
        if not stab["stability_ok"]:
            # If so, stop with an error that explains the process is not shown to be stable.
            raise PreconditionFailed("PROCESS_NOT_STABLE", f"The process is not shown to be stable (stability {stab['stability']!r}, {stab['n_signals']} unresolved signal(s)): capability indices are not predictive",
                                     # Include the stability details in that error.
                                     stability=stab["stability"], n_signals=stab["n_signals"], signal_ids=stab["signal_ids"])
        # Check whether normality failed.
        if d["gates"]["normality_ok"] is False:
            # If so, stop with an error saying the normal-theory indices do not apply.
            raise PreconditionFailed("NON_NORMAL", "The readings are not normal: the normal-theory indices do not apply; use ?non_normal=auto or a transformation", normality=d["normality"])
        # Check whether the measurement system is unacceptable.
        if msa["status"] == "unacceptable":
            # If so, stop with an error because the gauge cannot see this process.
            raise PreconditionFailed("MSA_NOT_ACCEPTABLE", "The measurement system is not acceptable: the gauge cannot see this process", msa_status=msa)
    # If the process is not stable, do the next lines.
    if not stab["stability_ok"]:
        # Flag the result as not predictive.
        d["capability_flag"] = "not_predictive"
        # List the figures that should not be trusted for predicting the future.
        d["not_predictive"] = ["cp", "cpk", "cpu", "cpl", "expected_ppm"]          # Pp / Ppk and the observed PPM stay valid descriptions of the past
        # Add a warning that the process is not shown to be stable.
        d["warnings"].append("PROCESS_NOT_SHOWN_STABLE")
    # If normality failed and the automatic non-normal option was asked for, do the next lines.
    if d["gates"]["normality_ok"] is False and non_normal == "auto":
        # Prepare empty places for the alternative results.
        d["alternatives"] = {"fitted": None, "boxcox": None}
        # Start a try block because these extras may fail.
        try:
            # Fit a Box-Cox transformation to the original readings.
            fit = await executor.run_light(cap.box_cox_transformation, obs_values)
            # Store the fitted lambda value.
            d["alternatives"]["boxcox"] = {"lambda_hat": fit["lambda_hat"]}
            # Fit a non-normal distribution to the readings.
            nn = await non_normal_fit(param_id, t_from, t_to, machine_id, product_id)
            # Store that fit in the result.
            d["alternatives"]["fitted"] = nn
        # If any of that fails, catch the error.
        except Exception:               # noqa: BLE001  the alternatives are advice; their failure must not hide the indices
            # Ignore it, because these alternatives are only advice.
            pass
    # Read the minimum acceptable capability (1.33) and whether to judge by the lower interval limit.
    thr, rule = appconfig.get_number("CAPABILITY_MIN", 1.33), ("point" if not appconfig.get_flag("CAPABILITY_JUDGE_LOWER", True) else "lower")
    # Work out a verdict for Cp, Cpk, Pp and Ppk.
    d["verdicts"] = {k_: logic.capability_verdict(d.get(k_), d.get(f"{k_}_lower"), thr, rule) for k_ in ("cp", "cpk", "pp", "ppk")}
    # Store which judging rule was used.
    d["verdict_rule"] = rule
    # If there is no within sigma, do the next lines.
    if d["sigma_within"] is None:                        # no within estimate (a single subgroup): there are no natural process limits either
        # Leave the natural process limits empty.
        d["natural_process_limits"] = {"lower": None, "upper": None}
        # Return the result early.
        return Outcome(d, m.query_ids[-1], m.counts)
    # Calculate the natural process limits: mean plus and minus three within sigma.
    lo_, hi_ = logic.natural_process_limits(d["mean"], d["sigma_within"])
    # Store them in the result.
    d["natural_process_limits"] = {"lower": lo_, "upper": hi_}          # mean +/- 3 sigma_within: compare with the specification (not the X-bar limits)
    # Return the final result with its query ID and counts.
    return Outcome(d, m.query_ids[-1], m.counts)


# Define a helper that fits a non-normal model using the percentile method.
async def non_normal_fit(param_id, t_from, t_to, machine_id, product_id):
    # Run the non-normal calculation with the percentile method.
    out = await non_normal(param_id, t_from, t_to, machine_id, product_id, "percentile")
    # Return the result data if it is a dictionary, otherwise None.
    return out.data if isinstance(out.data, dict) else None


# Define the async function for the non-normal capability calculation.
async def non_normal(param_id, t_from, t_to, machine_id, product_id, method) -> Outcome:
    # Load the spec limits and target.
    spec = await _parameter(param_id)
    # Load the readings.
    m, values, _ = await _readings(param_id, t_from, t_to, machine_id, product_id)
    # Run the percentile calculation in the background.
    r = await _run(cap.percentile_method_non_normal, values, spec["lsl"], spec["usl"], method)
    # Add a poor-fit warning when the goodness-of-fit p-value is below 0.05.
    r["warnings"] = ["POOR_FIT"] if r["gof_p"] is not None and r["gof_p"] < 0.05 else []
    # Return the result with its query ID and counts.
    return Outcome(r, m.query_ids[-1], m.counts)


# Define the async function that fits a Box-Cox transformation.
async def box_cox_fit(param_id, t_from, t_to, machine_id, product_id, shift) -> Outcome:
    # Load the spec limits and target.
    spec = await _parameter(param_id)
    # Load the readings.
    m, values, _ = await _readings(param_id, t_from, t_to, machine_id, product_id)
    # Fit the Box-Cox transformation, using the minimum count.
    r = await _run(cap.box_cox_transformation, values, shift, MIN_N)
    # Take the fitted lambda value.
    lam = r["lambda_hat"]
    # Define a function that transforms one number, adding the shift first.
    tf = lambda v: None if v is None else float(cap.box_cox([v + shift], lam)[0])
    # Add the transformed limits and target to the result.
    r.update(lsl_t=tf(spec["lsl"]), usl_t=tf(spec["usl"]), target_t=tf(spec["target"]))
    # Return the result with its query ID and counts.
    return Outcome(r, m.query_ids[-1], m.counts)


# Define the async function that fits a Johnson transformation.
async def johnson_fit(param_id, t_from, t_to, machine_id, product_id) -> Outcome:
    # Load the spec limits and target.
    spec = await _parameter(param_id)
    # Load the readings.
    m, values, _ = await _readings(param_id, t_from, t_to, machine_id, product_id)
    # Fit the Johnson transformation in the background.
    r = await _run(cap.johnson_transformation, values, spec["lsl"], spec["usl"], spec["target"])
    # Rename the "lambda" key because lambda is a reserved word in Python.
    r["lambda_"] = r.pop("lambda")
    # Return the result with its query ID and counts.
    return Outcome(r, m.query_ids[-1], m.counts)


# Define the async function for capability of count data (defects or defectives).
async def attribute(param_id, t_from, t_to, model) -> Outcome:
    # Check whether the parameter exists.
    if (await repo.fetch_parameter(param_id)).row is None:
        # If not, stop with a parameter not found error.
        raise ParameterNotFound(param_id)
    # Load the inspection records for the window.
    res = await repo.fetch_inspections(param_id, t_from, t_to)
    # Sort them by inspection time, then by ID, keeping equal rows in order.
    f = res.frame.sort_values(["INSPECTED_AT", "INSPECTION_ID"], kind="stable")
    # Check whether there are no inspections.
    if len(f) == 0:
        # If so, stop with an insufficient data error.
        raise InsufficientData(0, 1)
    # Choose the DEFECTIVES column for the binomial model, otherwise DEFECTS.
    col = "DEFECTIVES" if model == "binomial" else "DEFECTS"
    # Take the counts and the sample sizes as lists of numbers.
    c, s = f[col].to_numpy(dtype="float64"), f["SAMPLE_SIZE"].to_numpy(dtype="float64")
    # Calculate the capability for the count data in the background.
    r = await _run(cap.capability_for_count_data, model, c, s, 0.95, appconfig.get_sigma_shift())
    # gates: stability (no sample beyond 3-sigma limits of the pooled rate) and dispersion (chi-square test, as for the P / U charts)
    # Calculate the overall rate of defects.
    rate = c.sum() / s.sum()
    # Calculate the standard error for each sample, using the binomial or Poisson formula.
    se = np.sqrt(rate * (1 - rate) / s) if model == "binomial" else np.sqrt(rate / s)
    # Calculate how many standard errors each sample is from the overall rate.
    z = (c / s - rate) / np.where(se > 0, se, np.inf)
    # Mark the process stable if no sample is more than 3 standard errors away.
    stable = bool(np.all(np.abs(z) <= 3))
    # Add up the squared differences for the chi-square test.
    chi = float(np.sum(z ** 2))
    # Check the dispersion with a chi-square limit, or None when there are fewer than 2 samples.
    disp = None if len(c) < 2 else bool(chi <= stats.chi2.ppf(0.95, len(c) - 1))
    # Store the stability and dispersion gates in the result.
    r["gates"] = {"stability_ok": stable, "dispersion_ok": disp}
    # Return the result with the query ID.
    return Outcome(r, res.query_id, None)


# Define the async function that calculates defects per million opportunities.
async def dpmo(param_id, t_from, t_to) -> Outcome:
    # Check whether the parameter exists.
    if (await repo.fetch_parameter(param_id)).row is None:
        # If not, stop with a parameter not found error.
        raise ParameterNotFound(param_id)
    # Load the inspection records for the window.
    res = await repo.fetch_inspections(param_id, t_from, t_to)
    # Keep the table of records.
    f = res.frame
    # Check whether there are no records.
    if len(f) == 0:
        # If so, stop with an insufficient data error.
        raise InsufficientData(0, 1)
    # Read the sigma shift setting.
    shift = appconfig.get_sigma_shift()
    # Start an empty list for the result rows.
    rows = []
    # one row per distinct opportunity count: the count must not change inside a row (split the period)
    # Replace a missing opportunity count with -1 so it can be grouped.
    f = f.assign(_o=f["OPPORTUNITIES"].where(f["OPPORTUNITIES"].notna(), -1))
    # Loop over each group of records with the same opportunity count.
    for o, g in f.groupby("_o", sort=True):
        # Convert the group's opportunity count to a number, or None for the missing group.
        opp = None if o == -1 else float(o)
        # Add up the units, using the sample size when units are missing.
        units = float((g["UNITS"].where(g["UNITS"].notna(), g["SAMPLE_SIZE"])).sum())
        # Add up the defects, treating missing as zero.
        defects = float(g["DEFECTS"].fillna(0).sum())
        # Calculate defects per unit, per opportunity and per million, in the background.
        r = await _run(cap.dpu_dpo_dpmo, defects, units, opp, shift)
        # Add a row with its label, defects, units and opportunities per unit,
        rows.append({"key": "unspecified" if opp is None else f"opportunities={opp:g}", "defects": int(defects), "units": units,
                     # plus the calculated figures such as DPMO and the sigma level.
                     "opportunities_per_unit": opp, **{k: r[k] for k in ("dpu", "dpo", "dpmo", "z_lt", "sigma_level", "fpy_poisson", "reason_code", "dpmo_upper_95")}})
    # Return all rows and the shift convention with the query ID.
    return Outcome({"rows": rows, "shift_convention": shift}, res.query_id, None)


# Define the async function for the Taguchi loss (cost of being off target).
async def taguchi_param(param_id, t_from, t_to, machine_id, product_id, cost_low, cost_high, currency) -> Outcome:
    # Load the spec limits and target.
    spec = await _parameter(param_id)
    # Check whether the target is missing.
    if spec["target"] is None:
        # If so, stop with an error because the loss needs a target.
        raise PreconditionFailed("TARGET_REQUIRED", "The parameter has no TARGET")
    # Load the readings.
    m, values, _ = await _readings(param_id, t_from, t_to, machine_id, product_id)
    # Calculate the Taguchi loss from the target, limits, costs and readings.
    r = await _run(cap.taguchi_loss_function, spec["target"], spec["lsl"], spec["usl"], cost_low, cost_high, values)
    # Return the loss together with the currency.
    return Outcome({**r, "currency": currency}, m.query_ids[-1], m.counts)


# Define a helper that finds the latest recorded acceptance of normality for a parameter.
async def _normality_acceptance(param_id: int):
    # Explain in a note that it reads the audit log entry NORMALITY_ACCEPTED.
    """The latest recorded acceptance of normality for the parameter (an audit entry NORMALITY_ACCEPTED), or None."""
    # Import the json module under a private name to read stored details.
    import json as _json
    # Fetch all audit rows with the action NORMALITY_ACCEPTED.
    rows = (await repo.fetch_audit_by_action("NORMALITY_ACCEPTED")).frame
    # Start with no best match.
    best = None
    # Loop over each audit row.
    for _, r in rows.iterrows():
        # Keep only rows that belong to this parameter.
        if str(r["ENTITY_TYPE"]) == "PARAMETER" and str(r["ENTITY_ID"]) == str(param_id):
            # Read the details column.
            det = r["DETAILS"]
            # Convert the details from text to a dictionary, or use an empty one.
            det = _json.loads(det) if isinstance(det, str) else (det or {})
            # Build a record with who accepted it, when, and the reason.
            cand = {"by": r["ACTOR"], "at": str(r["EVENT_AT"]), "reason": det.get("reason")}
            # Check whether this is the first match or a later one than the best so far.
            if best is None or cand["at"] >= best["at"]:
                # If so, make it the best match.
                best = cand
    # Return the latest acceptance, or None if there is none.
    return best
