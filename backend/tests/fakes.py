# Explain that this file is an in-memory fake of the database layer, so route tests need no database.
"""In-memory stand-in for app.db.repo used by route tests (no database)."""
# Import json to convert settings and lists to and from text.
import json
# Import datetime to build fixed dates and times.
from datetime import datetime

# Import pandas to build table-like data frames for the fake query results.
import pandas as pd

# Import the real repo module so its functions can be replaced by fakes.
from app.db import repo


# Define a helper that builds a table of readings from a list of values.
def measurements_frame(values, start="2026-01-01 00:00:00", step_minutes=1, first_id=1000):
    # Convert the start time text into a pandas timestamp.
    t0 = pd.Timestamp(start)
    # Start building a data frame, which is a table with named columns.
    df = pd.DataFrame({
        # Create a MEASUREMENT_ID column that counts up from the first id.
        "MEASUREMENT_ID": [first_id + i for i in range(len(values))],
        # Fill the parameter, machine and product columns with fixed example values.
        "PARAM_ID": 1, "MACHINE_ID": "M1", "PRODUCT_ID": None,
        # Create the MEASURED_AT column, one reading per time step after the start time.
        "MEASURED_AT": [t0 + pd.Timedelta(minutes=step_minutes * i) for i in range(len(values))],
        # Fill the subgroup, sequence and lot columns with fixed example values.
        "SUBGROUP_ID": None, "SEQ_IN_SUBGROUP": None, "LOT_ID": "L1",
        # Store each value as a decimal number and mark every quality as 192, which means good.
        "VALUE": [float(v) for v in values], "QUALITY": 192,
    })
    # Make sure the time column has the date-time type, even when there are no rows.
    df["MEASURED_AT"] = pd.to_datetime(df["MEASURED_AT"])  # keeps datetime64 dtype even when empty
    # Return the finished table.
    return df


# List the column names that a control limits row has, used to build limits tables.
LIMIT_COLS = ["LIMIT_ID", "CHART_ID", "CL", "UCL", "LCL", "SIGMA", "SIGMA_METHOD", "N_POINTS", "LIMIT_SOURCE",
              # Continue the list of limit column names.
              "VALID_FROM", "VALID_TO", "LOCKED_BY", "LOCKED_AT", "CONSTANTS_VERSION", "SOURCE_QUERY_ID", "BASELINE_FROM", "BASELINE_TO"]


# Define the fake repo class that stands in for the real database functions.
class FakeRepo:
    # Define the constructor, which takes the pytest patcher and the starting test data.
    def __init__(self, monkeypatch, values=(), chart=None, limits=None, parameter=True):
        # Store the list of reading values the fake will return.
        self.values = list(values)
        # Store the chart row the fake will return, or None.
        self.chart = chart
        # Store the saved limits rows, starting with an empty list when none are given.
        self.limits = limits or []        # list of dict rows (CTRL_LIMITS columns)
        # Store whether the parameter should be found or not.
        self.parameter = parameter
        # Start an empty list to record limits that the code saves.
        self.inserted_limits = []
        # Start an empty list to record charts that the code saves.
        self.inserted_charts = []
        # Start an empty list of chart rules.
        self.rules = []
        # Start an empty list of excluded measurement ids.
        self.excluded_ids = []       # MEASUREMENT_IDs returned by select_exclusion_ids
        # Start an empty dictionary of values that override the parameter row.
        self.parameter_overrides = {}  # e.g. {"TARGET": 13.0, "UOM": None}
        # Remember the last arguments used to fetch measurements, so tests can check them.
        self.last_measurement_args = None
        # Hold an optional table of inspection data, empty at the start.
        self.inspections = None      # DataFrame for V_INSPECTION, optional
        # Start an empty list that records every audit call.
        self.audit_log = []          # kwargs of every insert_audit call
        # Start an empty dictionary of acknowledged signals.
        self.acks = {}               # signal_id -> (user, at, note)
        # Hold the MSA study header, empty at the start.
        self.msa_study = None        # dict header, or None
        # Start an empty list of MSA readings.
        self.msa_readings = []       # (PART_NO, OPERATOR_ID, TRIAL_NO, VALUE, RATING, REFERENCE_VALUE)
        # Start an empty list of defect classes.
        self.defect_classes = []     # (DEFECT_CLASS_ID, NAME, WEIGHT)
        # Start an empty list of defect counts.
        self.defect_counts = []      # (INSPECTION_ID, DEFECT_CLASS_ID, DEFECT_COUNT)
        # Start an empty list of events.
        self.events = []             # FACT_EVENT rows as dicts (EVENT_TYPE, STARTED_AT, ENDED_AT, ...)
        # Start an empty dictionary of reasons for exclusions, keyed by measurement id.
        self.exclusion_reasons = {}  # MEASUREMENT_ID -> REASON (None = a row without a reason)
        # Start an empty list that records exclusion calls.
        self.exclusion_calls = []    # ('set'|'clear', measurement_id, ...)
        # Start an empty list that records uploads.
        self.uploads = []            # (frame, replace) passed to upload_readings
        # Hold an error to raise on upload, none at the start.
        self.upload_error = None
        # Start an empty list of stored signals.
        self.stored_signals = []     # rows as insert_signals receives them
        # Start an empty list that records pre-control decisions.
        self.precontrol_log = []     # rows insert_precontrol_decisions receives
        # Start an empty list that records value corrections.
        self.corrections = []        # (measurement_id, original, new, reason, by, at) as insert_correction receives them
        # Start an empty list that records signal write calls.
        self.signal_calls = []
        # Set the APP_CONFIG setting so that quality code 192 counts as good.
        monkeypatch.setenv("APP_CONFIG", json.dumps({"GOOD_QUALITY_CODES": [192]}))
        # Loop over the names of the repo functions that will be replaced by fakes.
        for name in ("update_parameter_flags", "update_parameter_spec", "insert_msa_study", "fetch_parameter", "fetch_chart", "fetch_measurements", "select_exclusion_ids", "select_corrections", "insert_correction", "insert_precontrol_decisions", "insert_event",
                     # Continue the list of function names.
                     "fetch_limits", "insert_limits", "insert_chart", "fetch_chart_rules", "insert_signals",
                     # Continue the list of function names.
                     "fetch_signals", "fetch_inspections", "upload_readings", "upload_inspections", "upload_events", "upload_defects", "upload_defect_records", "fetch_account", "create_account", "create_session", "fetch_session", "delete_session", "fetch_events",
                     # Continue the list of function names.
                     "select_exclusion_reasons", "fetch_measurement", "set_exclusion", "clear_exclusion",
                     # Finish the list of function names.
                     "update_chart_config", "fetch_defect_classes", "fetch_defect_counts", "fetch_msa_study", "replace_chart_rules", "insert_audit", "fetch_signal", "acknowledge_signal"):
            # Replace each real repo function with this class's own fake version of it.
            monkeypatch.setattr(repo, name, getattr(self, "_" + name))

    # Define the fake that returns a parameter row.
    async def _fetch_parameter(self, param_id):
        # Work out whether the parameter should be found, based on the id and the settings.
        ok = self.parameter and (param_id == 1 or param_id in getattr(self, "values_by_param", {}))
        # Build the parameter row, or None when it is not found.
        row = {"PARAM_ID": param_id, "MACHINE_ID": "M1", "TAG": "T1", "UOM": "mm", "LSL": 1.0, "USL": 9.0,
               # Continue the row with more example fields and the none option.
               "TARGET": None, "RESOLUTION": 0.01, "IS_ONE_SIDED": False, "IS_CONTROL_MATERIAL": False, "EXPECTED_DRIFT": False, "IS_CUSTOMER_CRITICAL": False} if ok else None
        # Check whether this parameter has its own special spec values.
        if row is not None and param_id in getattr(self, "param_specs", {}):
            # If so, apply those spec values to the row.
            row.update(self.param_specs[param_id])
        # Check that a row exists.
        if row is not None:
            # Apply any override values the test asked for.
            row.update(self.parameter_overrides)
        # Return the row wrapped in the result type the real code expects.
        return repo.DictResult(row, "q-param")

    # Define the fake that returns a chart row.
    async def _fetch_chart(self, chart_id):
        # Return the stored chart if the id matches, otherwise return an empty result.
        return repo.DictResult(self.chart if chart_id == (self.chart or {}).get("CHART_ID") else None, "q-chart")

    # Define the fake that returns readings between two times.
    async def _fetch_measurements(self, param_id, from_ts, to_ts, machine_id=None, product_id=None, limit=None):
        # Remember the arguments used, so tests can check them later.
        self.last_measurement_args = (param_id, machine_id, product_id)
        # Pick the values for this parameter, using the per-parameter values if the test set them.
        vals = self.values_by_param.get(param_id, self.values) if getattr(self, "values_by_param", None) else self.values
        # Build the readings table, or use a ready-made table if the test gave one.
        df = measurements_frame(vals, first_id=1000 * param_id) if getattr(self, "frame_override", None) is None else self.frame_override
        # Keep only the rows between the start and end times.
        df = df[(df["MEASURED_AT"] >= pd.Timestamp(from_ts)) & (df["MEASURED_AT"] < pd.Timestamp(to_ts))]
        # Check whether a machine filter applies to a ready-made table.
        if machine_id is not None and getattr(self, "frame_override", None) is not None:
            # If so, keep only the rows of that machine.
            df = df[df["MACHINE_ID"] == machine_id]
        # Return the rows, cut to the limit if there is one.
        return repo.FrameResult(df if limit is None else df.head(limit), "q-meas")

    # Define the fake that returns the ids of excluded readings.
    async def _select_exclusion_ids(self, *a):
        # Return a table of the excluded measurement ids.
        return repo.FrameResult(pd.DataFrame({"MEASUREMENT_ID": pd.Series(self.excluded_ids, dtype="int64")}), "q-excl")

    # Define the fake that returns saved limits in a time range.
    async def _fetch_limits(self, chart_id, from_ts, to_ts):
        # Build a table from the stored limits rows.
        df = pd.DataFrame(self.limits, columns=LIMIT_COLS)
        # Loop over the three time columns.
        for c in ("VALID_FROM", "VALID_TO", "LOCKED_AT"):
            # Convert that column to date-time values.
            df[c] = pd.to_datetime(df[c], format="mixed", utc=(c == "LOCKED_AT"))
            # Check whether this is the locked-at column.
            if c == "LOCKED_AT":
                # Remove the time zone from it, so all times compare the same way.
                df[c] = df[c].dt.tz_localize(None)
        # same rule as the real query: [VALID_FROM, VALID_TO) overlaps [from_ts, to_ts); NULL VALID_TO is open-ended
        # Build a yes-or-no filter for rows of this chart that overlap the time range.
        keep = (df["CHART_ID"] == chart_id) & (df["VALID_FROM"] < pd.Timestamp(to_ts)) & \
               (df["VALID_TO"].isna() | (df["VALID_TO"] > pd.Timestamp(from_ts)))
        # Keep the matching rows in order and number them again from 0.
        df = df[keep].sort_values(["VALID_FROM", "LIMIT_ID"]).reset_index(drop=True)
        # Return the limits table.
        return repo.FrameResult(df, "q-limits")

    # Define the fake that saves new limits.
    async def _insert_limits(self, **kw):
        # Check whether the caller wants to save only if no locked open limit exists, and one already does.
        if kw.get("only_if_none_open") and any(r.get("LOCKED_BY") and r.get("VALID_TO") is None for r in self.limits if r.get("CHART_ID") == kw["chart_id"]):
            # If so, return an empty result and save nothing.
            return repo.InsertLimitsResult(None, "q-insert-limits")
        # Record the new limits in the list for tests to inspect.
        self.inserted_limits.append(kw)
        # Make a new limit id by adding the number of saved limits to 500.
        lid = 500 + len(self.inserted_limits)
        # Add the new limits row to the stored limits.
        self.limits.append({"LIMIT_ID": lid, "CHART_ID": kw["chart_id"], "CL": kw["cl"], "UCL": kw["ucl"],
                            # Continue the row with the lower limit, sigma and method.
                            "LCL": kw["lcl"], "SIGMA": kw["sigma"], "SIGMA_METHOD": kw["sigma_method"],
                            # Continue the row with the number of points and the source.
                            "N_POINTS": kw["n_points"], "LIMIT_SOURCE": kw["limit_source"],
                            # Continue the row with the valid-from time, valid-to time and who locked it.
                            "VALID_FROM": kw["valid_from"], "VALID_TO": kw["valid_to"], "LOCKED_BY": kw["locked_by"],
                            # Continue the row with the lock time and constants version.
                            "LOCKED_AT": kw["locked_at"], "CONSTANTS_VERSION": kw["constants_version"],
                            # Finish the row with the query id and the baseline start and end.
                            "SOURCE_QUERY_ID": kw["source_query_id"], "BASELINE_FROM": kw.get("baseline_from"), "BASELINE_TO": kw.get("baseline_to")})
        # Return the new limit id inside the result type.
        return repo.InsertLimitsResult(lid, "q-insert-limits")

    # Define the fake that saves a new chart.
    async def _insert_chart(self, **kw):
        # Record the chart in the list for tests to inspect.
        self.inserted_charts.append(kw)
        # Return a fixed new chart id of 77.
        return repo.InsertChartResult(77, "q-insert-chart")

    # Define the fake that returns the rules of a chart.
    async def _fetch_chart_rules(self, chart_id):
        # Return the rules as a table with three columns.
        return repo.FrameResult(pd.DataFrame(self.rules, columns=["RULE_CODE", "ENABLED", "PARAMS"]), "q-rules")


# Define a helper that builds a standard chart row for tests.
def chart_row(**kw):
    # Create a dictionary of default chart fields.
    row = {"CHART_ID": 10, "PARAM_ID": 1, "CHART_TYPE": "I_MR", "SUBGROUP_MODE": "column", "SUBGROUP_SIZE": None,
           # Continue with the rule set and baseline start.
           "SUBGROUP_SECONDS": None, "RULE_SET": "WE", "BASELINE_FROM": pd.Timestamp("2026-01-01 00:00"),
           # Continue with the baseline end and the chart settings.
           "BASELINE_TO": pd.Timestamp("2026-01-01 00:10"), "LAMBDA": None, "EWMA_L": None, "CUSUM_K": None,
           # Finish with the active and critical flags.
           "CUSUM_H": None, "IS_ACTIVE": True, "IS_CRITICAL": False}
    # Replace defaults with any values the test passed in.
    row.update(kw)
    # Return the chart row.
    return row


# Define a function that builds the fake signal methods.
def _signals_methods():
    # Define the fake that saves signals.
    async def _insert_signals(self, chart_id, rows, window=None):
        # Record the call so tests can check it.
        self.signal_calls.append((chart_id, list(rows), window))
        # Replace the stored signals with the new ones.
        self.stored_signals = list(rows)  # window replace: the new evaluation replaces the old one
        # Return a result with the number of rows written.
        return repo.SignalsWriteResult(len(rows), 0, 0, "q-insert-signals")

    # Define the fake that returns signals in a time range.
    async def _fetch_signals(self, chart_id, param_id, from_ts, to_ts, rule_code=None):
        # Build a dictionary that maps each point id to its time.
        times = {1000 + i: pd.Timestamp("2026-01-01") + pd.Timedelta(minutes=i) for i in range(500)}
        # Start the list of signal records.
        recs = [
            # Build one record per stored signal, starting with the id and rule.
            {"SIGNAL_ID": i, "POINT_ID": r["point_id"], "MEASURED_AT": times[r["point_id"]], "RULE_CODE": r["rule_code"],
             # Continue with the side, severity and pattern points as text.
             "SIDE": r["side"], "SEVERITY": r["severity"], "PATTERN_POINT_IDS": json.dumps(r["pattern_point_ids"]),
             # Continue with the limit id, detected time and who acknowledged.
             "LIMIT_ID": r["limit_id"], "DETECTED_AT": r["detected_at"], "ACKNOWLEDGED_BY": (self.acks.get(i) or (None,))[0],
             # Finish with the acknowledgement time and note.
             "ACKNOWLEDGED_AT": (self.acks.get(i) or (None, None))[1], "ACKNOWLEDGE_NOTE": (self.acks.get(i) or (None, None, None))[2]}
            # Loop over the stored signals, keeping only the wanted rule.
            for i, r in enumerate(self.stored_signals) if rule_code is None or r["rule_code"] == rule_code
        ]
        # Name the columns of the result table.
        cols = ["SIGNAL_ID", "POINT_ID", "MEASURED_AT", "RULE_CODE", "SIDE", "SEVERITY", "PATTERN_POINT_IDS",
                # Continue the column names.
                "LIMIT_ID", "DETECTED_AT", "ACKNOWLEDGED_BY", "ACKNOWLEDGED_AT", "ACKNOWLEDGE_NOTE"]
        # Return the signals as a table.
        return repo.FrameResult(pd.DataFrame(recs, columns=cols), "q-fetch-signals")

    # Return the two fake functions to the caller.
    return _insert_signals, _fetch_signals


# Attach the two signal fakes to the FakeRepo class.
FakeRepo._insert_signals, FakeRepo._fetch_signals = _signals_methods()


# Define the fake that returns inspections in a time range.
async def _fetch_inspections(self, param_id, from_ts, to_ts, limit=None):
    # Use the test's inspection table, or an empty table with the right columns.
    df = self.inspections if self.inspections is not None else pd.DataFrame(
        # Continue the column names of the empty table.
        columns=["INSPECTION_ID", "PARAM_ID", "INSPECTED_AT", "SAMPLE_SIZE", "DEFECTIVES", "DEFECTS", "OPPORTUNITIES", "UNITS"])
    # Check whether the table has any rows.
    if len(df):
        # Convert the inspected times to date-times.
        t = pd.to_datetime(df["INSPECTED_AT"])
        # Keep only the rows between the start and end times.
        df = df[(t >= pd.Timestamp(from_ts)) & (t < pd.Timestamp(to_ts))]
    # Return the rows, cut to the limit if there is one.
    return repo.FrameResult(df if limit is None else df.head(limit), "q-insp")


# Attach this fake to the FakeRepo class.
FakeRepo._fetch_inspections = _fetch_inspections


# Define the fake that uploads readings.
async def _upload_readings(self, frame, replace=False):
    # Check whether the test asked for an upload error.
    if self.upload_error is not None:
        # If so, raise that error.
        raise self.upload_error
    # Record the uploaded table and the replace flag.
    self.uploads.append((frame, replace))
    # List the unique machine and tag pairs in the upload.
    pairs = list(frame[["MACHINE_ID", "TAG"]].drop_duplicates().itertuples(index=False, name=None))
    # Build a parameter entry for each pair with a made-up id.
    params = [{"param_id": 10 + i, "machine_id": m, "tag": t} for i, (m, t) in enumerate(pairs)]
    # Return an upload result with the row count, the parameters and the first time.
    return repo.UploadResult(len(frame), params, frame["TS"].min().to_pydatetime(),
                             # Continue with the last time and the query id.
                             frame["TS"].max().to_pydatetime(), "q-upload")


# Attach this fake to the FakeRepo class.
FakeRepo._upload_readings = _upload_readings


# Define the fake that uploads inspections.
async def _upload_inspections(self, frame):
    # Check whether the test asked for an upload error.
    if self.upload_error is not None:
        # If so, raise that error.
        raise self.upload_error
    # Add the uploaded table to the list of inspection uploads.
    self.inspection_uploads = getattr(self, "inspection_uploads", []) + [frame]
    # List the unique machine and tag pairs in the upload.
    pairs = list(frame[["MACHINE_ID", "TAG"]].drop_duplicates().itertuples(index=False, name=None))
    # Build a parameter entry for each pair with a made-up id.
    params = [{"param_id": 10 + i, "machine_id": m, "tag": t} for i, (m, t) in enumerate(pairs)]
    # Return an upload result with the counts and the time range.
    return repo.UploadResult(len(frame), params, frame["TS"].min().to_pydatetime(), frame["TS"].max().to_pydatetime(), "q-upload")


# Attach this fake to the FakeRepo class.
FakeRepo._upload_inspections = _upload_inspections


# Define a factory that builds a fake upload function for one kind of record.
def _records(kind, first, items):
    # Define the fake upload function itself.
    async def upload(self, frame):
        # Check whether the test asked for an upload error.
        if self.upload_error is not None:
            # If so, raise that error.
            raise self.upload_error
        # Add the uploaded table to the list for this kind of record.
        setattr(self, f"{kind}_uploads", getattr(self, f"{kind}_uploads", []) + [frame])
        # Return a records upload result with the counts and the time range.
        return repo.RecordsUploadResult(len(frame), items, frame[first].min().to_pydatetime(), frame[first].max().to_pydatetime(), "q-upload")
    # Return the fake upload function.
    return upload


# Define the fake that uploads inspections, events and defects together.
async def _upload_defect_records(self, inspections, events, defects):
    # Check whether the test asked for an upload error.
    if self.upload_error is not None:
        # If so, raise that error.
        raise self.upload_error
    # Record the three tables in the list of record uploads.
    self.record_uploads = getattr(self, "record_uploads", []) + [(inspections, events, defects)]
    # Keep only the tables that were really given.
    parts = [f for f in (inspections, events, defects) if f is not None]
    # Return a result with the total row count and a fixed time range.
    return repo.RecordsUploadResult(sum(len(f) for f in parts), ["inspections of M1 / T1"], datetime(2026, 1, 1), datetime(2026, 1, 2), "q-upload")


# Attach this fake to the FakeRepo class.
FakeRepo._upload_defect_records = _upload_defect_records


# Define the fake that looks up an account by email.
async def _fetch_account(self, email):
    # Return the stored account for that email, or none.
    return repo.DictResult(self.__dict__.setdefault("accounts", {}).get(email), "q-account")


# Define the fake that creates an account.
async def _create_account(self, email, name, password_hash, at):
    # Get the accounts dictionary, creating it if it does not exist.
    accounts = self.__dict__.setdefault("accounts", {})
    # Check whether this email already has an account.
    if email in accounts:
        # If so, return False because it was not created.
        return False
    # Store the new account with its email, name and password hash.
    accounts[email] = {"EMAIL": email, "FULL_NAME": name, "PASSWORD_HASH": password_hash}
    # Return True because the account was created.
    return True


# Define the fake that creates a login session.
async def _create_session(self, token_hash, email, at, expires):
    # Store the session by its token hash with the email and expiry time.
    self.__dict__.setdefault("sessions", {})[token_hash] = (email, expires)


# Define the fake that looks up a login session.
async def _fetch_session(self, token_hash, now):
    # Look up the session by its token hash.
    found = self.__dict__.setdefault("sessions", {}).get(token_hash)
    # Check whether it is missing or already expired.
    if found is None or found[1] <= now:
        # If so, return an empty result.
        return repo.DictResult(None, "q-session")
    # Otherwise return the email and full name of the account.
    return repo.DictResult({"EMAIL": found[0], "FULL_NAME": self.__dict__["accounts"][found[0]]["FULL_NAME"]}, "q-session")


# Define the fake that deletes a login session.
async def _delete_session(self, token_hash):
    # Remove the session if it exists.
    self.__dict__.setdefault("sessions", {}).pop(token_hash, None)


# Attach the five account and session fakes to the FakeRepo class.
FakeRepo._fetch_account, FakeRepo._create_account, FakeRepo._create_session, FakeRepo._fetch_session, FakeRepo._delete_session = (
    # Continue with the fake functions on the right side of the assignment.
    _fetch_account, _create_account, _create_session, _fetch_session, _delete_session)
# Attach a fake events upload built by the factory.
FakeRepo._upload_events = _records("events", "STARTED_AT", ["M1 / BREAKDOWN"])
# Attach a fake defects upload built by the factory.
FakeRepo._upload_defects = _records("defects", "TS", ["M1 / CHECK: SCRATCH"])


# Define the fake that returns events for a machine.
async def _fetch_events(self, machine_id, from_ts, to_ts):
    # Name the event columns.
    cols = ["EVENT_ID", "MACHINE_ID", "EVENT_TYPE", "STARTED_AT", "ENDED_AT", "NOTE"]
    # Build a table of the stored events.
    df = pd.DataFrame(self.events, columns=cols)
    # Convert the started-at column to date-times.
    df["STARTED_AT"] = pd.to_datetime(df["STARTED_AT"])
    # Return the events table.
    return repo.FrameResult(df, "q-events")


# Attach this fake to the FakeRepo class.
FakeRepo._fetch_events = _fetch_events


# Define the fake that returns the reasons for exclusions.
async def _select_exclusion_reasons(self, param_id, t_from, t_to, machine_id, product_id):
    # Build a table with the measurement ids and the reasons.
    df = pd.DataFrame({"MEASUREMENT_ID": pd.Series(list(self.exclusion_reasons), dtype="int64"),
                       # Continue with the reasons column.
                       "REASON": pd.Series(list(self.exclusion_reasons.values()), dtype=object)})
    # Return the table.
    return repo.FrameResult(df, "q-reasons")


# Define the fake that returns one measurement.
async def _fetch_measurement(self, measurement_id):
    # Work out which measurement ids exist.
    known = {1000 + i for i in range(len(self.values))}
    # Build the row for the measurement, or none if its id is unknown.
    row = {"MEASUREMENT_ID": measurement_id, "PARAM_ID": 1, "MACHINE_ID": "M1", "PRODUCT_ID": "P1",
           # Continue the row with the time, value and quality.
           "MEASURED_AT": pd.Timestamp("2026-01-01"), "VALUE": float(self.values[measurement_id - 1000]), "QUALITY": 192} if measurement_id in known else None
    # Return the row inside the result type.
    return repo.DictResult(row, "q-meas-one")


# Define the fake that excludes a measurement.
async def _set_exclusion(self, measurement_id, reason, excluded_by, excluded_at):
    # Record the call so tests can check it.
    self.exclusion_calls.append(("set", measurement_id, reason, excluded_by, excluded_at))
    # Store the reason for this measurement.
    self.exclusion_reasons[measurement_id] = reason
    # Check whether the measurement is not yet in the excluded list.
    if measurement_id not in self.excluded_ids:
        # If so, add it to the list.
        self.excluded_ids.append(measurement_id)
    # Return a result saying one row was changed.
    return repo.ExecResult(1, "q-set-excl")


# Define the fake that removes an exclusion.
async def _clear_exclusion(self, measurement_id):
    # Record the call so tests can check it.
    self.exclusion_calls.append(("clear", measurement_id))
    # Remove the stored reason for this measurement.
    self.exclusion_reasons.pop(measurement_id, None)
    # Return a result saying one row was changed.
    return repo.ExecResult(1, "q-clear-excl")


# Attach this fake to the FakeRepo class.
FakeRepo._select_exclusion_reasons = _select_exclusion_reasons
# Attach this fake to the FakeRepo class.
FakeRepo._fetch_measurement = _fetch_measurement
# Attach this fake to the FakeRepo class.
FakeRepo._set_exclusion = _set_exclusion
# Attach this fake to the FakeRepo class.
FakeRepo._clear_exclusion = _clear_exclusion


# Define the fake that changes the lambda and L settings of a chart.
async def _update_chart_config(self, chart_id, lam, ewma_l):
    # Check whether there is no chart or the id does not match.
    if self.chart is None or chart_id != self.chart["CHART_ID"]:
        # If so, return an empty result.
        return repo.DictResult(None, "q-cfg")
    # Check whether a new lambda value was given.
    if lam is not None:
        # If so, store it in the chart.
        self.chart["LAMBDA"] = lam
    # Check whether a new EWMA L value was given.
    if ewma_l is not None:
        # If so, store it in the chart.
        self.chart["EWMA_L"] = ewma_l
    # Return the chart id with its current lambda and L values.
    return repo.DictResult({"CHART_ID": chart_id, "LAMBDA": self.chart["LAMBDA"], "EWMA_L": self.chart["EWMA_L"]}, "q-cfg")


# Attach this fake to the FakeRepo class.
FakeRepo._update_chart_config = _update_chart_config


# Define a helper that builds a table of inspection data.
def inspections_frame(defectives, sizes, start="2026-01-01 00:00:00", step_minutes=1, first_id=5000, defects=None):
    # Convert the start time text into a timestamp.
    t0 = pd.Timestamp(start)
    # Start building the data frame.
    return pd.DataFrame({
        # Add the inspection ids and the parameter id.
        "INSPECTION_ID": [first_id + i for i in range(len(defectives))], "PARAM_ID": 1,
        # Add the inspection times, one per time step.
        "INSPECTED_AT": pd.to_datetime([t0 + pd.Timedelta(minutes=step_minutes * i) for i in range(len(defectives))]),
        # Add the sample sizes, defectives and optional defects, and leave the rest empty.
        "SAMPLE_SIZE": list(sizes), "DEFECTIVES": list(defectives), "DEFECTS": list(defects) if defects is not None else None, "OPPORTUNITIES": None, "UNITS": None})


# Define the fake that returns the defect classes.
async def _fetch_defect_classes(self, param_id):
    # Return the classes as a table with three columns.
    return repo.FrameResult(pd.DataFrame(self.defect_classes, columns=["DEFECT_CLASS_ID", "NAME", "WEIGHT"]), "q-classes")


# Define the fake that returns the defect counts for the inspections in a time range.
async def _fetch_defect_counts(self, param_id, from_ts, to_ts):
    # Build a table from the stored defect counts.
    df = pd.DataFrame(self.defect_counts, columns=["INSPECTION_ID", "DEFECT_CLASS_ID", "DEFECT_COUNT"])
    # Find the inspection ids that fall in the time range.
    ids = set(self._fetch_inspections_sync(from_ts, to_ts))
    # Return only the counts of those inspections.
    return repo.FrameResult(df[df["INSPECTION_ID"].isin(ids)], "q-counts")


# Define a helper that returns inspection ids in a time range.
def _fetch_inspections_sync(self, from_ts, to_ts):
    # Get the stored inspection table.
    df = self.inspections
    # Check whether there is no table or it is empty.
    if df is None or not len(df):
        # If so, return an empty list.
        return []
    # Convert the inspected times to date-times.
    t = pd.to_datetime(df["INSPECTED_AT"])
    # Return the ids of the inspections inside the range.
    return df[(t >= pd.Timestamp(from_ts)) & (t < pd.Timestamp(to_ts))]["INSPECTION_ID"].tolist()


# Attach the two defect fakes to the FakeRepo class.
FakeRepo._fetch_defect_classes, FakeRepo._fetch_defect_counts = _fetch_defect_classes, _fetch_defect_counts
# Attach the helper to the FakeRepo class.
FakeRepo._fetch_inspections_sync = _fetch_inspections_sync


# Define the fake that returns an MSA study.
async def _fetch_msa_study(self, study_id):
    # Name the columns of the readings table.
    cols = ["STUDY_ID", "PART_NO", "OPERATOR_ID", "TRIAL_NO", "VALUE", "RATING", "REFERENCE_VALUE"]
    # Check whether there is no study or its id does not match.
    if self.msa_study is None or self.msa_study["STUDY_ID"] != study_id:
        # If so, return an empty result with no readings.
        return repo.MsaStudyResult(None, pd.DataFrame(columns=cols), "q-msa")
    # Build the readings table from the stored readings.
    df = pd.DataFrame([(study_id,) + tuple(r) for r in self.msa_readings], columns=cols)
    # Return the study header and its readings.
    return repo.MsaStudyResult(self.msa_study, df, "q-msa")


# Attach this fake to the FakeRepo class.
FakeRepo._fetch_msa_study = _fetch_msa_study


# Define the fake that replaces the rules of a chart.
async def _replace_chart_rules(self, chart_id, rule_set, rows):
    # Import json under another name inside this function.
    import json as _json
    # Rebuild the rules list, reading the parameters from text when they exist.
    self.rules = [(c, e, None if p in (None, "null") else _json.loads(p)) for c, e, p in rows]
    # Check whether a chart is stored.
    if self.chart is not None:
        # If so, update its rule set.
        self.chart["RULE_SET"] = rule_set
    # Return the chart id and the new rule set.
    return repo.DictResult({"CHART_ID": chart_id, "RULE_SET": rule_set}, "q-replace-rules")


# Attach this fake to the FakeRepo class.
FakeRepo._replace_chart_rules = _replace_chart_rules


# Define the fake that writes an audit row.
async def _insert_audit(self, **kw):
    # Store the audit details in the list for tests to inspect.
    self.audit_log.append(kw)
    # Return a result saying the audit was written.
    return repo.DictResult({"audited": True}, "q-audit")


# Define the fake that returns one signal.
async def _fetch_signal(self, chart_id, signal_id):
    # Check whether the signal id is out of range.
    if not 0 <= signal_id < len(self.stored_signals):
        # If so, return an empty result.
        return repo.DictResult(None, "q-sig")
    # Get the stored signal.
    r = self.stored_signals[signal_id]
    # Get its acknowledgement, if any.
    a = self.acks.get(signal_id)
    # Return a row with the signal's id, point, rule, side and severity.
    return repo.DictResult({"SIGNAL_ID": signal_id, "CHART_ID": chart_id, "POINT_ID": r["point_id"], "RULE_CODE": r["rule_code"], "SIDE": r["side"],
                            # Continue with who acknowledged, when and the note.
                            "SEVERITY": r["severity"], "ACKNOWLEDGED_BY": a[0] if a else None, "ACKNOWLEDGED_AT": a[1] if a else None,
                            # Finish the row with the note.
                            "ACKNOWLEDGE_NOTE": a[2] if a else None}, "q-sig")


# Define the fake that acknowledges a signal.
async def _acknowledge_signal(self, chart_id, signal_id, user, note, at):
    # Check whether the signal was already acknowledged.
    if signal_id in self.acks:
        # If so, return zero updated rows.
        return repo.DictResult({"updated": 0}, "q-ack")
    # Store who acknowledged it, when and the note.
    self.acks[signal_id] = (user, at, note)
    # Return one updated row.
    return repo.DictResult({"updated": 1}, "q-ack")


# Attach the three fakes to the FakeRepo class.
FakeRepo._insert_audit, FakeRepo._fetch_signal, FakeRepo._acknowledge_signal = _insert_audit, _fetch_signal, _acknowledge_signal


# ---- SPC logic sheet: signal life cycle, charts of a parameter, exclusions, plans, revisions ----------------------------------------
# List the names of the signal fields that can change during a signal's life.
_SIG_FIELDS = ("ACKNOWLEDGED_BY", "ACKNOWLEDGED_AT", "ACKNOWLEDGE_NOTE", "STATUS", "CAUSE_CODE", "ACTION_TEXT", "VERIFICATION", "CLOSED_BY", "CLOSED_AT")


# Define a helper that builds a full signal row.
def _sig_row(self, i, r):
    # Copy the stored state of this signal.
    st = dict(self.sig_state.get(i, {}))
    # Check whether this signal has an acknowledgement.
    if i in self.acks:
        # If so, copy the acknowledgement fields into the state.
        st["ACKNOWLEDGED_BY"], st["ACKNOWLEDGED_AT"], st["ACKNOWLEDGE_NOTE"] = self.acks[i]
    # Return a row with the signal's details.
    return {"SIGNAL_ID": i, "CHART_ID": (self.chart or {}).get("CHART_ID", 10), "POINT_ID": r["point_id"], "RULE_CODE": r["rule_code"], "SIDE": r["side"], "SEVERITY": r["severity"],
            # Continue the row with the limit id, detected time and the state fields.
            "LIMIT_ID": r["limit_id"], "DETECTED_AT": r["detected_at"], **{k: st.get(k) for k in _SIG_FIELDS}}


# Define the newer fake that returns signals in a time range.
async def _fetch_signals2(self, chart_id, param_id, from_ts, to_ts, rule_code=None):
    # Build a dictionary that maps each point id to its time.
    times = {1000 + i: pd.Timestamp("2026-01-01") + pd.Timedelta(minutes=i) for i in range(500)}
    # Start an empty list of records.
    recs = []
    # Loop over the stored signals.
    for i, r in enumerate(self.stored_signals):
        # Check whether a rule filter is set and this signal does not match.
        if rule_code is not None and r["rule_code"] != rule_code:
            # If so, skip to the next signal.
            continue
        # Add the signal's row with its time and pattern points.
        recs.append({**self._sig_row(i, r), "MEASURED_AT": times[r["point_id"]], "PATTERN_POINT_IDS": json.dumps(r["pattern_point_ids"])})
    # Name the columns of the result.
    cols = ["SIGNAL_ID", "POINT_ID", "MEASURED_AT", "RULE_CODE", "SIDE", "SEVERITY", "PATTERN_POINT_IDS", "LIMIT_ID", "DETECTED_AT", *_SIG_FIELDS]
    # Return the signals as a table.
    return repo.FrameResult(pd.DataFrame(recs, columns=cols), "q-fetch-signals")


# Define the newer fake that returns one signal.
async def _fetch_signal2(self, chart_id, signal_id):
    # Check whether the signal id is out of range.
    if not 0 <= signal_id < len(self.stored_signals):
        # If so, return an empty result.
        return repo.DictResult(None, "q-sig")
    # Return the full row of that signal.
    return repo.DictResult(self._sig_row(signal_id, self.stored_signals[signal_id]), "q-sig")


# Define the fake that finds a signal without needing the chart id.
async def _fetch_signal_any(self, signal_id):
    # Reuse the other fake with no chart id.
    return await self._fetch_signal2(None, signal_id)


# Define the fake that returns signals of several charts.
async def _fetch_signals_of_charts(self, chart_ids, status=None):
    # Build a row for each stored signal.
    rows = [self._sig_row(i, r) for i, r in enumerate(self.stored_signals)]
    # Check whether only open signals are wanted.
    if status == "open":
        # If so, keep the rows with no status or the open status.
        rows = [r for r in rows if r["STATUS"] in (None, "open")]
    # Otherwise check whether another status was given.
    elif status:
        # If so, keep only the rows with that status.
        rows = [r for r in rows if r["STATUS"] == status]
    # Return the rows as a table.
    return repo.FrameResult(pd.DataFrame(rows, columns=["SIGNAL_ID", "CHART_ID", "POINT_ID", "RULE_CODE", "SIDE", "SEVERITY", "LIMIT_ID", "DETECTED_AT", *_SIG_FIELDS]), "q-sigs")


# Define the fake that updates a signal.
async def _update_signal(self, signal_id, fields, require_status=None):
    # Get the stored state of the signal, creating it if needed.
    cur = self.sig_state.setdefault(signal_id, {})
    # Check whether a status is required and the signal does not have it.
    if require_status is not None and cur.get("STATUS") not in require_status:
        # If so, return zero updated rows.
        return repo.DictResult({"updated": 0}, "q-upd")
    # Apply the new field values.
    cur.update(fields)
    # Keep the acknowledgement list in step with the state.
    self.acks[signal_id] = (cur.get("ACKNOWLEDGED_BY"), cur.get("ACKNOWLEDGED_AT"), cur.get("ACKNOWLEDGE_NOTE"))
    # Return one updated row.
    return repo.DictResult({"updated": 1}, "q-upd")


# Define the fake that withdraws all signals of one point.
async def _withdraw_signals_of_point(self, chart_ids, point_id, closed_by, at, reason):
    # Start a counter of withdrawn signals at zero.
    n = 0
    # Loop over the stored signals.
    for i, r in enumerate(self.stored_signals):
        # Check whether the signal belongs to this point and is not already closed.
        if int(r["point_id"]) == int(point_id) and self.sig_state.get(i, {}).get("STATUS") not in ("closed", "closed_no_cause"):
            # If so, mark it closed with the excluded-point cause and the reason.
            self.sig_state.setdefault(i, {}).update(STATUS="closed", CAUSE_CODE="EXCLUDED_POINT", ACTION_TEXT=reason, CLOSED_BY=closed_by, CLOSED_AT=at)
            # Add one to the counter.
            n += 1
    # Return how many signals were withdrawn.
    return repo.DictResult({"withdrawn": n}, "q-withdraw")


# Define the fake that returns the charts of a parameter.
async def _fetch_charts_of_param(self, param_id):
    # Pick the stored chart if it belongs to that parameter.
    rows = [self.chart] if self.chart and self.chart.get("PARAM_ID") == param_id else []
    # Return the chart rows as a table.
    return repo.FrameResult(pd.DataFrame(rows, columns=list(chart_row().keys())), "q-charts")


# Define the fake that returns the charts of a machine.
async def _fetch_charts_of_machine(self, machine_id):
    # Pick the stored chart if there is one.
    rows = [self.chart] if self.chart else []
    # Return the chart rows as a table.
    return repo.FrameResult(pd.DataFrame(rows, columns=list(chart_row().keys())), "q-charts-m")


# Define the fake that returns one event.
async def _fetch_event(self, event_id):
    # Loop over the stored events.
    for r in self.events:
        # Check whether this event has the wanted id.
        if r[0] == event_id:
            # If so, return its details.
            return repo.DictResult({"EVENT_ID": r[0], "MACHINE_ID": r[1], "EVENT_TYPE": r[2], "STARTED_AT": pd.Timestamp(r[3]), "ENDED_AT": None if r[4] is None else pd.Timestamp(r[4]), "NOTE": r[5]}, "q-ev")
    # If no event matched, return an empty result.
    return repo.DictResult(None, "q-ev")


# Define the fake that excludes a measurement and saves a code.
async def _set_exclusion_with_code(self, measurement_id, reason, excluded_by, excluded_at, code, event_id):
    # Record the call so tests can check it.
    self.exclusion_calls.append(("set", measurement_id, reason, excluded_by, excluded_at))
    # Store the code and the event id for this measurement.
    self.exclusion_meta[measurement_id] = {"code": code, "event_id": event_id}
    # Store the reason for this measurement.
    self.exclusion_reasons[measurement_id] = reason
    # Check whether the measurement is not yet in the excluded list.
    if measurement_id not in self.excluded_ids:
        # If so, add it to the list.
        self.excluded_ids.append(measurement_id)
    # Return a result saying one row was changed.
    return repo.ExecResult(1, "q-set-excl")


# Define the fake that returns the exclusions of a parameter.
async def _fetch_exclusions_of_param(self, param_id):
    # Build the readings table from the test values.
    f = measurements_frame(self.values)
    # Build one row per exclusion with the time, value and reason.
    rows = [{"MEASUREMENT_ID": int(m), "MEASURED_AT": f.loc[f["MEASUREMENT_ID"] == m, "MEASURED_AT"].iloc[0], "VALUE": float(f.loc[f["MEASUREMENT_ID"] == m, "VALUE"].iloc[0]), "REASON": r,
             # Continue each row with the code, event id, who excluded and when.
             "CODE": self.exclusion_meta.get(m, {}).get("code"), "EVENT_ID": self.exclusion_meta.get(m, {}).get("event_id"), "EXCLUDED_BY": "alice", "EXCLUDED_AT": pd.Timestamp("2026-01-02")}
            # Loop over the stored reasons, keeping only measurements that exist.
            for m, r in self.exclusion_reasons.items() if (f["MEASUREMENT_ID"] == m).any()]
    # Return the rows as a table.
    return repo.FrameResult(pd.DataFrame(rows, columns=["MEASUREMENT_ID", "MEASURED_AT", "VALUE", "REASON", "CODE", "EVENT_ID", "EXCLUDED_BY", "EXCLUDED_AT"]), "q-excls")


# Define the fake that returns the reaction plan of a chart.
async def _fetch_reaction_plan(self, chart_id):
    # Return the plan steps as a table.
    return repo.FrameResult(pd.DataFrame(self.reaction_plan, columns=["SEVERITY", "STEP_NO", "STEP_TEXT"]), "q-plan")


# Define the fake that replaces the reaction plan.
async def _replace_reaction_plan(self, chart_id, steps):
    # Store the new list of steps.
    self.reaction_plan = list(steps)
    # Return the number of steps.
    return repo.DictResult({"steps": len(steps)}, "q-plan-w")


# Define the fake that switches a chart on or off.
async def _set_chart_active(self, chart_id, active):
    # Check whether a chart is stored.
    if self.chart is not None:
        # If so, set its active flag.
        self.chart["IS_ACTIVE"] = active
    # Return the new active value.
    return repo.DictResult({"active": active}, "q-active")


# Define the fake that returns the MSA studies of a parameter.
async def _fetch_msa_studies_of_param(self, param_id):
    # Return the studies as a table.
    return repo.FrameResult(pd.DataFrame(self.msa_studies, columns=["STUDY_ID", "PARAM_ID", "STUDY_TYPE", "STUDY_DATE", "N_PARTS", "N_OPERATORS", "N_TRIALS"]), "q-msas")


# Define the fake that closes a limit by setting its end time.
async def _close_limit(self, limit_id, valid_to):
    # Loop over the stored limits.
    for r in self.limits:
        # Check whether this is the wanted limit and it is still open.
        if r["LIMIT_ID"] == limit_id and r.get("VALID_TO") is None:
            # If so, set its valid-to time.
            r["VALID_TO"] = valid_to
            # Return one updated row.
            return repo.DictResult({"updated": 1}, "q-close")
    # If nothing matched, return zero updated rows.
    return repo.DictResult({"updated": 0}, "q-close")


# Define the fake that saves a limit revision request.
async def _insert_revision(self, **kw):
    # Make a new revision id from the number of stored revisions.
    rid = len(self.revisions) + 1
    # Store the revision with who asked, when and the status.
    self.revisions[rid] = {"REVISION_ID": rid, "CHART_ID": kw["chart_id"], "REQUESTED_BY": kw["requested_by"], "REQUESTED_AT": kw["requested_at"], "STATUS": kw["status"],
                           # Continue with the change event, justification and baseline start.
                           "CHANGE_EVENT_ID": kw["change_event_id"], "JUSTIFICATION": kw["justification"], "BASELINE_FROM": kw["baseline_from"], "BASELINE_TO": kw["baseline_to"],
                           # Finish with the baseline end and the empty approval fields.
                           "APPROVED_BY": None, "APPROVED_AT": None, "LIMIT_ID": None}
    # Return the new revision id.
    return repo.DictResult({"revision_id": rid}, "q-rev")


# Define the fake that returns one revision.
async def _fetch_revision(self, revision_id):
    # Return the stored revision, or none.
    return repo.DictResult(self.revisions.get(revision_id), "q-rev")


# Define the fake that updates a revision.
async def _update_revision(self, revision_id, fields):
    # Apply the new field values.
    self.revisions[revision_id].update(fields)
    # Return one updated row.
    return repo.DictResult({"updated": 1}, "q-rev-u")


# Collect the newer fake functions in a dictionary by name.
_NEW = {"_sig_row": _sig_row, "_fetch_signals": _fetch_signals2, "_fetch_signal2": _fetch_signal2, "_fetch_signal": _fetch_signal2, "_fetch_signal_any": _fetch_signal_any,
        # Continue the dictionary.
        "_fetch_signals_of_charts": _fetch_signals_of_charts, "_update_signal": _update_signal, "_withdraw_signals_of_point": _withdraw_signals_of_point,
        # Continue the dictionary.
        "_fetch_charts_of_param": _fetch_charts_of_param, "_fetch_charts_of_machine": _fetch_charts_of_machine, "_fetch_event": _fetch_event,
        # Continue the dictionary.
        "_set_exclusion_with_code": _set_exclusion_with_code, "_fetch_exclusions_of_param": _fetch_exclusions_of_param, "_fetch_reaction_plan": _fetch_reaction_plan,
        # Continue the dictionary.
        "_replace_reaction_plan": _replace_reaction_plan, "_set_chart_active": _set_chart_active, "_fetch_msa_studies_of_param": _fetch_msa_studies_of_param,
        # Finish the dictionary.
        "_close_limit": _close_limit, "_insert_revision": _insert_revision, "_fetch_revision": _fetch_revision, "_update_revision": _update_revision}
# Loop over each name and function in the dictionary.
for _k, _v in _NEW.items():
    # Attach each one to the FakeRepo class.
    setattr(FakeRepo, _k, _v)
# List the names of the repo functions that are replaced by the newer fakes.
_PATCHED = ("fetch_signal_any", "fetch_signals_of_charts", "update_signal", "withdraw_signals_of_point", "fetch_charts_of_param", "fetch_charts_of_machine", "fetch_event",
            # Continue the list of names.
            "set_exclusion_with_code", "fetch_exclusions_of_param", "fetch_reaction_plan", "replace_reaction_plan", "set_chart_active", "fetch_msa_studies_of_param", "close_limit",
            # Finish the list of names.
            "insert_revision", "fetch_revision", "update_revision")
# Keep the old constructor so the new one can call it.
_orig_init = FakeRepo.__init__


# Define a new constructor that sets up extra fake data.
def _init(self, monkeypatch, *a, **k):
    # Start empty stores for signal state, exclusion codes, reaction plan, MSA studies and revisions.
    self.sig_state, self.exclusion_meta, self.reaction_plan, self.msa_studies, self.revisions = {}, {}, [], [], {}
    # Call the old constructor to do the earlier setup.
    _orig_init(self, monkeypatch, *a, **k)
    # Set APP_CONFIG again, with the freeze and exclusion guards turned off.
    monkeypatch.setenv("APP_CONFIG", json.dumps({"GOOD_QUALITY_CODES": [192], "FREEZE_GUARDS": False, "EXCLUSION_GUARDS": False}))
    # Loop over the names of the newer functions.
    for name in _PATCHED:
        # Replace each real repo function with the fake version.
        monkeypatch.setattr(repo, name, getattr(self, "_" + name))


# Make the new constructor the one that FakeRepo uses.
FakeRepo.__init__ = _init


# Define the fake that saves a notice.
async def _insert_notice(self, chart_id, limit_id, kind, details, created_by, created_at):
    # Add the notice to the list with a new id and its details.
    self.notices.append({"NOTICE_ID": len(self.notices) + 1, "CHART_ID": chart_id, "LIMIT_ID": limit_id, "KIND": kind, "DETAILS": details, "CREATED_AT": created_at, "CREATED_BY": created_by})
    # Return a result saying one row was inserted.
    return repo.DictResult({"inserted": 1}, "q-notice")


# Define the fake that returns the notices of a chart.
async def _fetch_notices(self, chart_id):
    # Keep only the notices of this chart.
    rows = [n for n in self.notices if n["CHART_ID"] == chart_id]
    # Return the notices as a table.
    return repo.FrameResult(pd.DataFrame(rows, columns=["NOTICE_ID", "CHART_ID", "LIMIT_ID", "KIND", "DETAILS", "CREATED_AT", "CREATED_BY"]), "q-notices")


# Define the fake that replaces the defect classes.
async def _replace_defect_classes(self, param_id, classes):
    # Loop over the new classes, each with a name and a weight.
    for name, weight in classes:
        # Loop over the stored classes with their positions.
        for i, (cid, n, _w) in enumerate(self.defect_classes):
            # Check whether the stored class has the same name.
            if n == name:
                # If so, update its weight.
                self.defect_classes[i] = (cid, n, weight)
                # Stop the inner loop because the class was found.
                break
        # If the loop ended without finding the class, run the next line.
        else:
            # Add the class with a new id.
            self.defect_classes.append((max([c[0] for c in self.defect_classes], default=0) + 1, name, weight))
    # Return the list of classes.
    return repo.DictResult({"rows": list(self.defect_classes)}, "q-dc")


# Attach this fake to the FakeRepo class.
FakeRepo._replace_defect_classes = _replace_defect_classes


# Define the fake that saves a control material lot.
async def _insert_control_lot(self, param_id, row, created_by, created_at):
    # Add the lot to the stored lots with its id, level and assigned values.
    self.control_lots.append({"LOT_ID": row["lot_id"], "PARAM_ID": param_id, "LEVEL_ID": row["level_id"], "ASSIGNED_MEAN": row["assigned_mean"], "ASSIGNED_SD": row["assigned_sd"],
                              # Continue with the validity dates, source, reason and who created it.
                              "VALID_FROM": row.get("valid_from"), "VALID_TO": row.get("valid_to"), "SOURCE": row.get("source"), "REASON": row["reason"], "CREATED_BY": created_by,
                              # Finish with a made-up creation time.
                              "CREATED_AT": pd.Timestamp("2026-01-01") + pd.Timedelta(seconds=len(self.control_lots))})
    # Return a result saying one row was inserted.
    return repo.DictResult({"inserted": 1}, "q-cl")


# Define the fake that returns control lots of a parameter.
async def _fetch_control_lots(self, param_id):
    # Name the columns of the result.
    cols = ["LOT_ID", "PARAM_ID", "LEVEL_ID", "ASSIGNED_MEAN", "ASSIGNED_SD", "VALID_FROM", "VALID_TO", "SOURCE", "REASON", "CREATED_BY", "CREATED_AT"]
    # Keep only the lots of this parameter, newest first.
    rows = [r for r in self.control_lots if r["PARAM_ID"] == param_id][::-1]
    # Return the lots as a table.
    return repo.FrameResult(pd.DataFrame(rows, columns=cols), "q-cl")


# Attach the two lot fakes to the FakeRepo class.
FakeRepo._insert_control_lot, FakeRepo._fetch_control_lots = _insert_control_lot, _fetch_control_lots


# Define the fake that returns audit rows for one action.
async def _fetch_audit_by_action(self, action):
    # Build one row per audit entry with the time, actor, role and action.
    rows = [{"EVENT_AT": pd.Timestamp("2026-01-01") + pd.Timedelta(seconds=i), "ACTOR": a["actor"], "ACTOR_ROLE": a["role"], "ACTION": a["action"], "ENTITY_TYPE": a["entity_type"], "ENTITY_ID": a["entity_id"],
             # Continue with the details, keeping only the wanted action, newest first.
             "DETAILS": a["details"]} for i, a in enumerate(self.audit_log) if a["action"] == action][::-1]     # newest first, like the table
    # Return the rows as a table.
    return repo.FrameResult(pd.DataFrame(rows, columns=["EVENT_AT", "ACTOR", "ACTOR_ROLE", "ACTION", "ENTITY_TYPE", "ENTITY_ID", "DETAILS"]), "q-audit-by")


# Loop over three more fakes with their names.
for _n, _f in (("_insert_notice", _insert_notice), ("_fetch_notices", _fetch_notices), ("_fetch_audit_by_action", _fetch_audit_by_action)):
    # Attach each one to the FakeRepo class.
    setattr(FakeRepo, _n, _f)
# Add the three new names to the list of replaced functions.
_PATCHED = _PATCHED + ("insert_notice", "fetch_notices", "fetch_audit_by_action")
# Keep the current constructor so the next one can call it.
_init2 = FakeRepo.__init__


# Define another constructor that adds more fake data.
def _init3(self, monkeypatch, *a, **k):
    # Start an empty list of notices.
    self.notices = []
    # Start an empty list of control lots.
    self.control_lots = []
    # Call the earlier constructor.
    _init2(self, monkeypatch, *a, **k)
    # Replace the real defect classes function with the fake.
    monkeypatch.setattr(repo, "replace_defect_classes", self._replace_defect_classes)
    # Replace the real control lot insert function with the fake.
    monkeypatch.setattr(repo, "insert_control_lot", self._insert_control_lot)
    # Replace the real control lot fetch function with the fake.
    monkeypatch.setattr(repo, "fetch_control_lots", self._fetch_control_lots)
    # Loop over the names of the notice and audit functions.
    for name in ("insert_notice", "fetch_notices", "fetch_audit_by_action"):
        # Replace each real repo function with the fake version.
        monkeypatch.setattr(repo, name, getattr(self, "_" + name))


# Make this constructor the one that FakeRepo uses.
FakeRepo.__init__ = _init3


# Define the fake that returns the latest correction of each reading.
async def _select_corrections(self, param_id, t_from, t_to, machine_id, product_id):
    # Start an empty dictionary of latest values.
    latest = {}
    # Loop over the stored corrections in order.
    for mid, _o, new, *_ in self.corrections:
        # Keep the newest value for each measurement.
        latest[mid] = new
    # Return the ids and new values as a table.
    return repo.FrameResult(pd.DataFrame({"MEASUREMENT_ID": pd.Series(list(latest), dtype="int64"), "NEW_VALUE": pd.Series(list(latest.values()), dtype="float64")}), "q-corr")


# Define the fake that saves a correction.
async def _insert_correction(self, measurement_id, original_value, new_value, reason, corrected_by, corrected_at):
    # Record the correction in the list.
    self.corrections.append((measurement_id, original_value, new_value, reason, corrected_by, corrected_at))
    # Return a result saying one row was inserted.
    return repo.DictResult({"inserted": 1}, "q-ins-corr")


# Attach the two correction fakes to the FakeRepo class.
FakeRepo._select_corrections, FakeRepo._insert_correction = _select_corrections, _insert_correction


# Define the fake that saves pre-control decisions.
async def _insert_precontrol_decisions(self, param_id, rows, logged_by, logged_at):
    # Add each row to the log, together with the parameter id and who logged it.
    self.precontrol_log.extend({**r, "param_id": param_id, "logged_by": logged_by} for r in rows)
    # Return the number of rows inserted.
    return repo.DictResult({"inserted": len(rows)}, "q-pc-log")


# Attach this fake to the FakeRepo class.
FakeRepo._insert_precontrol_decisions = _insert_precontrol_decisions


# Define the fake that saves an event.
async def _insert_event(self, machine_id, event_type, started_at, ended_at, note):
    # Make a new event id by adding the number of events to 9000.
    eid = 9000 + len(self.events)
    # Add the event to the list.
    self.events.append([eid, machine_id, event_type, started_at, ended_at, note])
    # Return the new event id.
    return repo.DictResult({"EVENT_ID": eid}, "q-ins-event")


# Attach this fake to the FakeRepo class.
FakeRepo._insert_event = _insert_event


# Define the fake that saves an MSA study.
async def _insert_msa_study(self, param_id, study_type, study_date, n_parts, n_operators, n_trials, readings):
    # Remember the study details so tests can check them.
    self.msa_inserted = {"param_id": param_id, "study_type": study_type, "n_parts": n_parts, "n_operators": n_operators, "n_trials": n_trials, "readings": list(readings)}
    # Return a fixed study id of 77.
    return repo.DictResult({"STUDY_ID": 77}, "q-msa-insert")


# Attach this fake to the FakeRepo class.
FakeRepo._insert_msa_study = _insert_msa_study


# Define the fake that updates the spec limits of a parameter.
async def _update_parameter_spec(self, param_id, lsl, usl, target):
    # Store the new lower, upper and target values as overrides.
    self.parameter_overrides.update({"LSL": lsl, "USL": usl, "TARGET": target})
    # Record the call in a list for tests to inspect.
    self.spec_updates = getattr(self, "spec_updates", []) + [(param_id, lsl, usl, target)]
    # Return one updated row.
    return repo.DictResult({"updated": 1}, "q-spec")


# Attach this fake to the FakeRepo class.
FakeRepo._update_parameter_spec = _update_parameter_spec


# Define the fake that updates the flags of a parameter.
async def _update_parameter_flags(self, param_id, changes):
    # Store the new flag values as overrides.
    self.parameter_overrides.update(changes)
    # Record the call in a list for tests to inspect.
    self.flag_updates = getattr(self, "flag_updates", []) + [(param_id, dict(changes))]
    # Return one updated row.
    return repo.DictResult({"updated": 1}, "q-flags")


# Attach this fake to the FakeRepo class.
FakeRepo._update_parameter_flags = _update_parameter_flags
