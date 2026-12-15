# Import numpy, a library for number calculations.
import numpy as np
# Import pandas, a library for working with tables of data.
import pandas as pd

# Import the app settings.
from app import appconfig
# Import the database helper functions.
from app.db import repo
# Import the errors this file can raise.
from app.errors import InsufficientData, InvalidInput, NotFound, ParameterNotFound, PreconditionFailed
# Import the holder that counts how many readings were used or dropped.
from app.spc.prepare import PrepareCounts
# Import a helper that reads a number from a value that may be empty.
from app.services.capability import _num
# Import the result holder used by the services.
from app.services.charts import Outcome
# Import the measurement system calculations under the short name "msa".
from app.spc import msa


# Define the error for a measurement study that does not exist.
class StudyNotFound(NotFound):
    # Its code is MSA_STUDY_NOT_FOUND.
    code = "MSA_STUDY_NOT_FOUND"

    # Define how this error is created; it takes the study id.
    def __init__(self, study_id) -> None:
        # Pass a message that shows the study id.
        super().__init__(f"No MSA study with STUDY_ID {study_id!r}")


# Define a helper that loads one study and its readings; it waits for the database.
async def _study(study_id: int):
    # Load the study from the database.
    r = await repo.fetch_msa_study(study_id)
    # If there is no such study, do the next line.
    if r.study is None:
        # Raise a "study not found" error.
        raise StudyNotFound(study_id)
    # Start with no specification limits and no target.
    spec = {"lsl": None, "usl": None, "target": None}
    # Load the parameter of the study, if the study has one.
    row = (await repo.fetch_parameter(r.study["PARAM_ID"])).row if r.study.get("PARAM_ID") is not None else None
    # If the parameter exists, do the next line.
    if row is not None:
        # Read the lower limit, the upper limit and the target of the parameter.
        spec = {"lsl": _num(row.get("LSL")), "usl": _num(row.get("USL")), "target": _num(row.get("TARGET"))}
    # Return the study, its readings, the specification and the query id.
    return r.study, r.readings, spec, r.query_id


# Define a helper that drops rows whose value is not a finite number.
def _finite(df: pd.DataFrame, col: str):
    # Description text: such rows are dropped and counted before any calculation.
    """Rows whose `col` is NULL, NaN or Inf are dropped and counted before anything is calculated."""
    # Turn the column into numbers; anything that is not a number becomes empty.
    v = pd.to_numeric(df[col], errors="coerce")
    # Mark which values are finite numbers.
    ok = np.isfinite(v.to_numpy(dtype="float64", na_value=np.nan))
    # Return the good rows and how many were dropped.
    return df[ok], int((~ok).sum())


# Define a helper that builds the counts of total, dropped and kept readings.
def _counts(total: int, dropped: int) -> PrepareCounts:
    # Return the counts holder with the total, the dropped number and the number kept.
    return PrepareCounts(total, 0, dropped, total - dropped, 0, 0)


# Define a helper that arranges the readings into a parts by operators by trials cube.
def _cube(readings: pd.DataFrame, col="VALUE"):
    # Description text: a missing cell gives a 422 UNBALANCED_STUDY error that lists it.
    """parts x operators x trials array from the long readings; any missing cell -> 422 UNBALANCED_STUDY listing it."""
    # Drop the rows that are not finite numbers.
    df, _ = _finite(readings, col)
    # If nothing is left, do the next line.
    if df.empty:
        # Refuse because the study has no readings.
        raise InsufficientData(0, 1, "the study has no readings")
    # List the distinct parts, operators and trials in order.
    parts, ops, trials = sorted(df["PART_NO"].unique()), sorted(df["OPERATOR_ID"].unique()), sorted(df["TRIAL_NO"].unique())
    # Make a lookup from each (part, operator, trial) to its value.
    idx = {(p, o, t): v for p, o, t, v in zip(df["PART_NO"], df["OPERATOR_ID"], df["TRIAL_NO"], df[col])}
    # Find every combination that has no reading.
    missing = [{"part_no": int(p), "operator_id": str(o), "trial_no": int(t)} for p in parts for o in ops for t in trials if (p, o, t) not in idx]
    # If any cell is missing, or there are repeated cells, do the next line.
    if missing or len(df) != len(idx):
        # Raise an "unbalanced study" error that lists the missing cells.
        raise msa.UnbalancedStudy(missing)
    # Return the cube of values and the lists of parts, operators and trials.
    return np.array([[[idx[(p, o, t)] for t in trials] for o in ops] for p in parts], dtype="float64"), parts, ops, trials


# Define the function that calculates a gauge R&R study; it waits for the database.
async def grr(study_id, method, pool_p, historical_sigma) -> Outcome:
    # Load the study, its readings and the specification.
    study, rd, spec, q = await _study(study_id)
    # Arrange the readings into the cube.
    cube, *_ = _cube(rd)
    # Count the readings that were dropped.
    n_bad = _finite(rd, "VALUE")[1]
    # Read the spread multiplier from the settings.
    mult = appconfig.get_grr_spread_multiplier()
    # Start a block that catches bad input.
    try:
        # If the ANOVA method was asked for, do the next line.
        if method == "anova":
            # Calculate the gauge R&R with the ANOVA method.
            r = msa.gauge_r_r_anova_method(cube, spec["lsl"], spec["usl"], pool_p, mult, historical_sigma)
        # Otherwise use the average and range method.
        else:
            # Calculate the gauge R&R with the average and range method.
            r = msa.gauge_r_r_average_and_range_method(cube, spec["lsl"], spec["usl"], mult)
    # If the calculation says the input is wrong, catch that error.
    except ValueError as e:
        # Turn it into a clear "invalid input" answer.
        raise InvalidInput(str(e)) from None
    # Return the result with the query id and the counts.
    return Outcome(r, q, _counts(len(rd), n_bad))


# Define a helper that gets the values and reference values of a one-operator study.
def _single_operator(rd: pd.DataFrame):
    # Drop the rows that are not finite numbers.
    d, n_bad = _finite(rd, "VALUE")
    # Get the values as numbers.
    vals = d["VALUE"].to_numpy(dtype="float64")
    # If there are no values, do the next line.
    if len(vals) == 0:
        # Refuse because there is not enough data.
        raise InsufficientData(0, 2)
    # Collect the distinct reference values.
    ref = d["REFERENCE_VALUE"].dropna().unique()
    # Return the values, the reference values and the counts.
    return vals, ref, _counts(len(rd), n_bad)


# Define the function that calculates the bias of a gauge; it waits for the database.
async def bias(study_id, reference, reference_uncertainty=None) -> Outcome:
    # Load the study, its readings and the specification.
    study, rd, spec, q = await _study(study_id)
    # Get the values and the reference values.
    vals, ref, cnt = _single_operator(rd)
    # If no reference value was given in the request, do the next lines.
    if reference is None:
        # If the study does not carry exactly one reference value, do the next line.
        if len(ref) != 1:
            # Refuse and ask for the reference value.
            raise InvalidInput("give the reference value (the study carries none or several)")
        # Use the reference value of the study.
        reference = float(ref[0])
    # Work out the tolerance if both limits exist.
    tol = None if spec["lsl"] is None or spec["usl"] is None else spec["usl"] - spec["lsl"]
    # Start a block that catches bad input.
    try:
        # Calculate the bias and return it.
        return Outcome(msa.bias(vals, reference, tol, reference_uncertainty=reference_uncertainty), q, cnt)
    # If the calculation says the input is wrong, catch that error.
    except ValueError as e:
        # Turn it into a clear "invalid input" answer.
        raise InvalidInput(str(e)) from None


# Define the function that checks the linearity of a gauge; it waits for the database.
async def linearity(study_id, process_variation) -> Outcome:
    # Load the study, its readings and the specification.
    study, rd, spec, q = await _study(study_id)
    # Drop the rows that are not finite numbers.
    d, n_bad = _finite(rd, "VALUE")
    # If nothing is left, do the next line.
    if d.empty:
        # Refuse because linearity needs readings with a reference value.
        raise InsufficientData(0, 1, "linearity needs readings with a reference value")
    # If any reference value is missing or not a finite number, do the next line.
    if d["REFERENCE_VALUE"].isna().any() or not np.all(np.isfinite(d["REFERENCE_VALUE"].to_numpy(dtype="float64", na_value=np.nan))):
        # Refuse because every reading needs a reference value.
        raise InvalidInput("every reading needs a finite reference value: linearity cannot be computed without them")
    # Start a block that catches bad input.
    try:
        # Calculate the linearity and return it with the counts.
        return Outcome(msa.linearity(d["REFERENCE_VALUE"].to_numpy(dtype="float64"), d["VALUE"].to_numpy(dtype="float64"), process_variation), q, _counts(len(rd), n_bad))
    # If the calculation says the input is wrong, catch that error.
    except ValueError as e:
        # Turn it into a clear "invalid input" answer.
        raise InvalidInput(str(e)) from None


# Define the function that runs a Type 1 gauge study; it waits for the database.
async def type1(study_id, k_pct, l_sigma, resolution, reference, allow_other_l=False) -> Outcome:
    # Load the study, its readings and the specification.
    study, rd, spec, q = await _study(study_id)
    # If a specification limit is missing, do the next line.
    if spec["lsl"] is None or spec["usl"] is None:
        # Refuse because a Type 1 study needs both limits.
        raise PreconditionFailed("TOLERANCE_REQUIRED", "A Type 1 study needs a two-sided tolerance (LSL and USL)")
    # Get the values and the reference values.
    vals, ref, cnt = _single_operator(rd)
    # If no reference value was given in the request, do the next lines.
    if reference is None:
        # If the study does not carry exactly one reference value, do the next line.
        if len(ref) != 1:
            # Refuse and ask for the reference value.
            raise InvalidInput("give the reference value (the study carries none or several)")
        # Use the reference value of the study.
        reference = float(ref[0])
    # Start a block that catches bad input.
    try:
        # Run the Type 1 study with the tolerance and the settings, and return it.
        return Outcome(msa.type_1_gauge_study(vals, reference, spec["usl"] - spec["lsl"], k_pct, l_sigma, resolution, allow_other_l=allow_other_l), q, cnt)
    # If the calculation says the input is wrong, catch that error.
    except ValueError as e:
        # Turn it into a clear "invalid input" answer.
        raise InvalidInput(str(e)) from None


# Define the function that calculates attribute agreement; it waits for the database.
async def agreement(study_id, good, weights=None) -> Outcome:
    # Load the study, its readings and the specification.
    study, rd, spec, q = await _study(study_id)
    # Drop the rows with ratings that are not finite numbers.
    d, n_bad = _finite(rd, "RATING")
    # If nothing is left, do the next line.
    if d.empty:
        # Refuse because the study has no ratings.
        raise InsufficientData(0, 1, "the study has no ratings")
    # Arrange the ratings into the cube.
    cube, parts, ops, trials = _cube(d, "RATING")
    # Collect the ratings of each appraiser.
    ratings = {str(o): cube[:, i, :] for i, o in enumerate(ops)}
    # Start with no standard ratings.
    std = None
    # Read the reference value of each part.
    ref = d.groupby("PART_NO")["REFERENCE_VALUE"].first()
    # If every part has a reference value, do the next line.
    if ref.notna().all():
        # Use them as the standard.
        std = ref.loc[parts].to_numpy()
    # Start a block that catches bad input.
    try:
        # Calculate the agreement and return it with the counts.
        return Outcome(msa.attribute_agreement_kappa(ratings, std, good, weights), q, _counts(len(rd), n_bad))
    # If the calculation says the input is wrong, catch that error.
    except ValueError as e:
        # Turn it into a clear "invalid input" answer.
        raise InvalidInput(str(e)) from None


# Define the function that checks the stability of a gauge; it waits for the database.
async def stability(study_id) -> Outcome:
    # Load the study, its readings and the specification.
    study, rd, spec, q = await _study(study_id)
    # Drop the rows that are not finite numbers.
    d, n_bad = _finite(rd, "VALUE")
    # Put the readings in order of part and trial.
    d = d.sort_values(["PART_NO", "TRIAL_NO"], kind="stable")
    # Collect the distinct reference values.
    ref = d["REFERENCE_VALUE"].dropna().unique()
    # If there is more than one master, do the next line.
    if len(ref) > 1:
        # Refuse because one study should use one master.
        raise InvalidInput(f"the readings belong to {len(ref)} different masters (reference values {sorted(float(r) for r in ref)[:5]}): one study, one master")
    # Start a block that catches bad input.
    try:
        # Calculate the stability and return it with the counts.
        return Outcome(msa.gauge_stability(d["VALUE"].to_numpy(dtype="float64"), float(ref[0]) if len(ref) == 1 else None), q, _counts(len(rd), n_bad))
    # If the calculation says the input is wrong, catch that error.
    except ValueError as e:
        # Turn it into a clear "invalid input" answer.
        raise InvalidInput(str(e)) from None


# The two kinds of audit entries that start or end a stability period.
_STAB_ACTIONS = ("GAUGE_STABILITY_FROZEN", "GAUGE_MASTER_REPLACED")


# Define a helper that finds the latest stability event of a study; it waits for the database.
async def _stability_period_state(study_id: int) -> str | None:
    # Description text: the newest audit entry decides, or nothing.
    """The latest gauge-stability event of the study (audit entries; the newest decides): 'GAUGE_STABILITY_FROZEN', 'GAUGE_MASTER_REPLACED' or None."""
    # Start with no event found.
    best = None
    # Go through each kind of event.
    for act in _STAB_ACTIONS:
        # Load the audit entries of that kind.
        fr = (await repo.fetch_audit_by_action(act)).frame
        # Go through each audit entry.
        for _, r in fr.iterrows():
            # If the entry belongs to this study, do the next lines.
            if str(r["ENTITY_TYPE"]) == "MSA_STUDY" and str(r["ENTITY_ID"]) == str(study_id):
                # Read the time of the entry.
                at = pd.Timestamp(r["EVENT_AT"])
                # If it is the first one or newer than the best so far, do the next line.
                if best is None or at > best[0]:
                    # Remember it as the best.
                    best = (at, act)
    # Return nothing if none was found, otherwise the kind of the latest event.
    return None if best is None else best[1]


# Define the function that checks whether stability limits may be frozen; it waits for the database.
async def stability_freeze_check(study_id: int) -> Outcome:
    # Description text: it needs at least 20 readings without a trend and no limits already frozen.
    """Gate for freezing the gauge-stability limits: a baseline of at least 20 readings without a significant trend (409 BASELINE_NOT_STABLE), and no frozen limits
    already open in the current master period (409 LIMITS_ALREADY_FROZEN; a master-replaced event opens a new period)."""
    # Calculate the stability of the study.
    out = await stability(study_id)
    # Take the data out of the result.
    d = out.data
    # If the limits cannot be frozen, do the next lines.
    if not d["can_freeze"]:
        # Say why: fewer than 20 readings or a significant trend.
        why = "fewer than 20 readings (trial limits)" if d["limits"]["is_trial"] else "the baseline has a significant trend"
        # Refuse with a 409 error that carries the status, the trend p value and the trial flag.
        raise PreconditionFailed("BASELINE_NOT_STABLE", f"The gauge-stability limits cannot be frozen: {why}", status=d["status"], mann_kendall_p=d["drift"]["mann_kendall_p"], is_trial=d["limits"]["is_trial"])
    # If the limits were already frozen for the current master, do the next line.
    if await _stability_period_state(study_id) == "GAUGE_STABILITY_FROZEN":
        # Refuse because the limits are already frozen; a new master opens a new period.
        raise PreconditionFailed("LIMITS_ALREADY_FROZEN", "Gauge-stability limits are already frozen for the current master: record a master-replaced event to open a new period")
    # Return the stability result.
    return out


# Define the function that checks a study before a master is replaced; it waits for the database.
async def master_replaced_check(study_id: int) -> str:
    # Load the study to prove it exists.
    study, _rd, _spec, q = await _study(study_id)
    # Return the query id.
    return q


# Define the function that calculates measurement uncertainty.
def uncertainty(req) -> Outcome:
    # Start a block that catches bad input.
    try:
        # Calculate the uncertainty from the sources and return it; "calc" shows no database query was used.
        return Outcome(msa.measurement_uncertainty([s.model_dump() for s in req.sources], req.tolerance, req.coverage_factor), "calc")
    # If the calculation says the input is wrong, catch that error.
    except ValueError as e:
        # Turn it into a clear "invalid input" answer.
        raise InvalidInput(str(e)) from None


# Import the pattern tools under a private name.
import re as _re
# Import the date type under a private name.
from datetime import date as _date

# The kinds of studies that are allowed.
STUDY_TYPES = ("GRR", "BIAS", "LINEARITY", "TYPE1", "ATTRIBUTE", "STABILITY")
# A pattern for valid operator labels: letters, digits, space, underscore, dot and dash, up to 50 characters.
LABEL_RE = _re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.\- ]{0,49}$")
# The largest number of readings one study may hold.
MAX_STUDY_READINGS = 5000


# Define the function that checks a study before it is saved; it waits for the database.
async def check_study(req) -> tuple[int, int, int]:
    # Description text: it returns the number of parts, operators and trials.
    """The checks of a study before it is used. Returns the numbers of parts, operators and trials."""
    # If the parameter does not exist, do the next line.
    if (await repo.fetch_parameter(req.param_id)).row is None:
        # Refuse with a "parameter not found" error.
        raise ParameterNotFound(req.param_id)
    # If the study type is not allowed, do the next line.
    if req.study_type not in STUDY_TYPES:
        # Refuse and list the allowed types.
        raise InvalidInput(f"study_type must be one of {list(STUDY_TYPES)}")
    # If the study date is in the future, do the next line.
    if req.study_date is not None and req.study_date > _date.today():
        # Refuse because the date is in the future.
        raise InvalidInput("the study date is in the future")
    # If there are no readings or too many, do the next line.
    if not req.readings or len(req.readings) > MAX_STUDY_READINGS:
        # Refuse and say how many readings are allowed.
        raise InvalidInput(f"a study holds 1 to {MAX_STUDY_READINGS} readings")
    # Start an empty set of cells already seen.
    seen = set()
    # Go through each reading.
    for r in req.readings:
        # If the operator label is not valid, do the next line.
        if not LABEL_RE.match(r.operator_id):
            # Refuse and say what a valid label looks like.
            raise InvalidInput(f"operator_id {r.operator_id[:30]!r} is not a valid label (letters, digits, space, _ . - ; at most 50 characters)")
        # Build the cell key from part, operator and trial.
        key = (r.part_no, r.operator_id, r.trial_no)
        # If this cell was already seen, do the next line.
        if key in seen:
            # Refuse because the cell is duplicated.
            raise InvalidInput(f"duplicate cell: part {r.part_no}, operator {r.operator_id}, trial {r.trial_no}")
        # Remember this cell.
        seen.add(key)
    # Return the number of distinct parts, operators and trials.
    return len({k[0] for k in seen}), len({k[1] for k in seen}), len({k[2] for k in seen})


# Define the function that saves a new study; it waits for the database.
async def create_study(req, user: str) -> Outcome:
    # Description text: the study and its readings are saved with bound parameters; labels are checked and duplicates refused.
    """Store a study (MSA_STUDY) and its readings (FACT_MSA_READING) with bound parameters. Operator labels are validated identifiers (letters, digits,
    space, '_', '.', '-'; at most 50); part and trial numbers are positive; a duplicate (part, operator, trial) cell is refused."""
    # Check the study and get the numbers of parts, operators and trials.
    n_parts, n_ops, n_trials = await check_study(req)
    # Save the study and all its readings in the database.
    res = await repo.insert_msa_study(req.param_id, req.study_type, req.study_date, n_parts, n_ops, n_trials,
                                      # Pass the part, operator, trial, value, rating and reference value of each reading.
                                      [(r.part_no, r.operator_id, r.trial_no, r.value, r.rating, r.reference_value) for r in req.readings])
    # Return the new study id, the parameter, the type and the counts.
    return Outcome({"study_id": int(res.row["STUDY_ID"]), "param_id": req.param_id, "study_type": req.study_type, "n_parts": n_parts,
                    # Add the number of operators, trials and readings and who created it, with the query id.
                    "n_operators": n_ops, "n_trials": n_trials, "n_readings": len(req.readings), "created_by": user}, res.query_id)
