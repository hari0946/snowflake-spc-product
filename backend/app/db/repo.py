# Describe this file: the only place that talks to Snowflake, using SQL that only selects, inserts, updates and deletes.
"""The ONLY module that imports snowflake.connector.

- Inside SPCS (token file present): OAuth with the session token, re-read for every NEW connection.
- Local development: password or key-pair from environment variables.
- Blocking calls run via run_in_threadpool over a small connection pool.
- Parameters use the connector's default %(name)s style; results via fetch_pandas_all().
- SQL here is SELECT / INSERT / UPDATE / DELETE only (filter and sort; no statistics).
"""
# Import asyncio, for running tasks side by side without waiting.
import asyncio
# Import contextvars, to keep a value that belongs to one request only.
import contextvars
# Import json, to read and write JSON text.
import json
# Import os, to read environment variables and check files.
import os
# Import queue, for the list of idle database connections.
import queue
# Import threading, for locks that stop two threads using the same thing at once.
import threading
# Import time, to measure how old a connection is.
import time
# Import contextmanager, to make "with" blocks that clean up after themselves.
from contextlib import contextmanager
# Import dataclass, to make simple result classes that only hold values.
from dataclasses import dataclass
# Import datetime tools for working with dates and time zones.
from datetime import datetime, timezone
# Import type hints for flexible value types.
from typing import Any, Callable, Iterator, Sequence

# Import pandas to hold query results as tables.
import pandas as pd
# Import the Snowflake connector, the library that talks to the database.
import snowflake.connector
# Import the tools that read a private key file.
from cryptography.hazmat.primitives import serialization
# Import run_in_threadpool, which runs slow database calls without blocking the app.
from fastapi.concurrency import run_in_threadpool

# Import the settings reader.
from app.config import get_settings
# Import the error type for failed conditions.
from app.errors import PreconditionFailed

# Set the place where Snowflake puts its session token inside the container.
TOKEN_PATH = "/snowflake/session/token"


# Define an error raised when readings already exist for a machine and tag.
class DataExists(PreconditionFailed):
    # Describe the error: it returns HTTP status 409 unless the caller asked to replace.
    """409: some (MACHINE_ID, TAG) already has uploaded rows and replace was not requested."""

    # Define how the error is created from the list of machine and tag pairs.
    def __init__(self, pairs: list[tuple[str, str]]) -> None:
        # Create the error with a code and a message that tells the caller to send replace=true.
        super().__init__("DATA_EXISTS", f"Uploaded readings already exist for {pairs}; send replace=true to reload them")



# Make the next class a simple frozen (unchangeable) data holder.
@dataclass(frozen=True)
# Define the result of a query that returns a table.
class FrameResult:
    # Store the table of rows.
    frame: pd.DataFrame
    # Store the id Snowflake gave to the query.
    query_id: str


# Make the next class a simple frozen data holder.
@dataclass(frozen=True)
# Define the result of a statement that changes rows.
class ExecResult:
    # Store how many rows were affected.
    rowcount: int
    # Store the id Snowflake gave to the statement.
    query_id: str


# Make the next class a simple frozen data holder.
@dataclass(frozen=True)
# Define the result of a query that returns one row.
class DictResult:
    # Store the row as a dictionary, or nothing if it does not exist.
    row: dict[str, Any] | None  # None when the object does not exist (the route decides 404)
    # Store the query id.
    query_id: str


# Make the next class a simple frozen data holder.
@dataclass(frozen=True)
# Define the result of loading a measurement system study.
class MsaStudyResult:
    # Store the study header, or nothing if it does not exist.
    study: dict[str, Any] | None
    # Store the study readings.
    readings: pd.DataFrame
    # Store the id of the last query run.
    query_id: str  # last query run (readings query; study query if the study does not exist)


# Make the next class a simple frozen data holder.
@dataclass(frozen=True)
# Define the result of storing a limit row.
class InsertLimitsResult:
    # Store the new limit id.
    limit_id: int | None
    # Store the query id.
    query_id: str


# Make the next class a simple frozen data holder.
@dataclass(frozen=True)
# Define the result of storing signals.
class SignalsWriteResult:
    # Store how many signals were inserted.
    inserted: int
    # Store how many were deleted.
    deleted: int
    # Store how many already existed and were skipped.
    skipped_existing: int
    # Store the id of the last statement.
    query_id: str  # last data statement of the transaction


# Define a function that says whether the app runs inside Snowflake's container service.
def in_spcs() -> bool:
    # Return true if the token file exists.
    return os.path.exists(TOKEN_PATH)


# Define a function that works out which warehouse (compute) to use.
def _warehouse() -> str:
    # Describe where the name comes from.
    """Warehouse from APP_CONFIG.warehouse. Locally, when APP_CONFIG is absent or has no 'warehouse',
    SNOWFLAKE_WAREHOUSE is used instead. Inside SPCS APP_CONFIG.warehouse is required."""
    # Read the app settings from the environment, or use an empty dictionary.
    cfg = json.loads(os.environ["APP_CONFIG"]) if "APP_CONFIG" in os.environ else {}
    # Check whether the settings name a warehouse.
    if cfg.get("warehouse"):
        # If so, return it.
        return cfg["warehouse"]
    # Check whether the app runs inside the container service.
    if in_spcs():
        # If so, stop because the warehouse must be set.
        raise KeyError("APP_CONFIG.warehouse")
    # Read the warehouse from the local settings.
    wh = get_settings().snowflake_warehouse
    # Check whether it is missing.
    if not wh:
        # If so, stop with an error.
        raise KeyError("APP_CONFIG.warehouse or SNOWFLAKE_WAREHOUSE")
    # Return the warehouse name.
    return wh


# Define a function that reads a private key file as bytes.
def _private_key_der(path: str, passphrase: str | None) -> bytes:
    # Open the key file for reading in binary mode.
    with open(path, "rb") as f:
        # Load the private key, using the passphrase if there is one.
        key = serialization.load_pem_private_key(
            # Pass the file content and the passphrase.
            f.read(), password=passphrase.encode() if passphrase else None
        )
    # Return the key in the format the connector needs.
    return key.private_bytes(
        # Use the DER encoding.
        encoding=serialization.Encoding.DER,
        # Use the PKCS8 format.
        format=serialization.PrivateFormat.PKCS8,
        # Do not encrypt the output.
        encryption_algorithm=serialization.NoEncryption(),
    )


# Define a function that opens a new database connection.
def get_connection(with_database: bool = True) -> snowflake.connector.SnowflakeConnection:
    # Describe the function.
    """Open a NEW connection. Reads the SPCS token file on every call (it is refreshed)."""
    # Check whether the app runs inside the container service.
    if in_spcs():
        # If so, open the token file.
        with open(TOKEN_PATH) as f:
            # Read the token.
            token = f.read()
        # Build the connection settings.
        kwargs: dict[str, Any] = dict(
            # Set the host from the environment.
            host=os.environ["SNOWFLAKE_HOST"],
            # Set the account from the environment.
            account=os.environ["SNOWFLAKE_ACCOUNT"],
            # Use token-based login.
            authenticator="oauth",
            # Pass the token.
            token=token,
            # Pass the warehouse.
            warehouse=_warehouse(),
        )
        # Check whether a database is wanted.
        if with_database:
            # If so, add the database name.
            kwargs["database"] = os.environ["SNOWFLAKE_DATABASE"]
            # Add the schema name.
            kwargs["schema"] = os.environ["SNOWFLAKE_SCHEMA"]
        # Open and return the connection.
        return snowflake.connector.connect(**kwargs)

    # Read the app settings.
    s = get_settings()
    # Build the connection settings from the account, user and warehouse.
    kwargs = dict(account=s.snowflake_account, user=s.snowflake_user, warehouse=_warehouse())
    # Check whether a password is set.
    if s.snowflake_password:
        # If so, use it.
        kwargs["password"] = s.snowflake_password
    # Otherwise, check whether a private key path is set.
    elif s.snowflake_private_key_path:
        # If so, add the private key to the settings.
        kwargs["private_key"] = _private_key_der(
            # Read it from the file with the passphrase.
            s.snowflake_private_key_path, s.snowflake_private_key_passphrase
        )
    # Otherwise.
    else:
        # Stop with an error saying which setting is missing.
        raise RuntimeError("Set SNOWFLAKE_PASSWORD or SNOWFLAKE_PRIVATE_KEY_PATH for local runs")
    # Check whether a role is set.
    if s.snowflake_role:
        # If so, add it.
        kwargs["role"] = s.snowflake_role
    # Check whether a database is wanted.
    if with_database:
        # If so, add the database name.
        kwargs["database"] = s.spc_database
        # Add the schema name.
        kwargs["schema"] = s.spc_schema
    # Open and return the connection.
    return snowflake.connector.connect(**kwargs)


# Define a small pool that keeps a few connections ready for reuse.
class _Pool:
    # Describe the pool.
    """Small bounded pool. Connections older than max_age are replaced (fresh token read)."""

    # Define how the pool is created, with its size and maximum age.
    def __init__(self, size: int, max_age: float) -> None:
        # Create the list of idle connections.
        self._idle: queue.LifoQueue = queue.LifoQueue()
        # Create a limit on how many connections can be in use.
        self._slots = threading.BoundedSemaphore(size)
        # Remember the maximum age.
        self._max_age = max_age

    # Define a method that takes a connection from the pool.
    def _take(self):
        # Repeat until a connection is found.
        while True:
            # Start a block to catch errors.
            try:
                # Take an idle connection and the time it was made.
                conn, born = self._idle.get_nowait()
            # If there are none idle, handle that.
            except queue.Empty:
                # Open a new connection.
                return get_connection(), time.monotonic()
            # Check whether the connection is too old.
            if time.monotonic() - born > self._max_age:
                # If so, close it.
                _close(conn)
                # Try the next one.
                continue
            # Return the connection.
            return conn, born

    # Make the next method usable in a "with" block.
    @contextmanager
    # Define the method that lends out a connection.
    def connection(self) -> Iterator[snowflake.connector.SnowflakeConnection]:
        # Wait for a free slot.
        self._slots.acquire()
        # Start with no connection.
        conn = born = None
        # Start a block to clean up afterwards.
        try:
            # Take a connection.
            conn, born = self._take()
            # Hand it to the caller.
            yield conn
        # If the SQL was bad, handle that.
        except snowflake.connector.errors.ProgrammingError:
            # Pass the error on, because the connection is still healthy.
            raise  # bad SQL, connection is still healthy
        # If any other error happens, handle it.
        except BaseException:
            # Close the connection, since it may be broken.
            _close(conn)
            # Forget it.
            conn = None
            # Pass the error on.
            raise
        # In every case, clean up.
        finally:
            # Check whether the connection is still usable.
            if conn is not None:
                # If so, put it back in the pool.
                self._idle.put((conn, born))
            # Free the slot.
            self._slots.release()

    # Define a method that closes all idle connections.
    def close(self) -> None:
        # Repeat until none are left.
        while True:
            # Start a block to catch errors.
            try:
                # Take an idle connection.
                conn, _ = self._idle.get_nowait()
            # If there are none, handle that.
            except queue.Empty:
                # Stop.
                return
            # Close the connection.
            _close(conn)


# Define a helper that closes a connection quietly.
def _close(conn: Any) -> None:
    # Check whether there is no connection.
    if conn is None:
        # If so, do nothing.
        return
    # Start a block to catch errors.
    try:
        # Close the connection.
        conn.close()
    # If closing fails, ignore it.
    except Exception:
        # Do nothing.
        pass


# Hold the one shared pool, empty at first.
_pool: _Pool | None = None
# Create a lock so only one thread creates the pool.
_pool_lock = threading.Lock()


# Define a function that gives the shared pool, creating it if needed.
def _get_pool() -> _Pool:
    # Use the shared pool variable.
    global _pool
    # Take the lock.
    with _pool_lock:
        # Check whether the pool does not exist yet.
        if _pool is None:
            # Read the settings when running locally.
            s = get_settings() if not in_spcs() else None
            # Work out the pool size.
            size = int(os.environ.get("DB_POOL_SIZE", s.db_pool_size if s else 4))
            # Work out the longest age of a connection.
            age = float(os.environ.get("DB_CONN_MAX_AGE_SECONDS", s.db_conn_max_age_seconds if s else 900))
            # Create the pool.
            _pool = _Pool(size, age)
        # Return the pool.
        return _pool


# Define a function that closes the shared pool.
def close_pool() -> None:
    # Use the shared pool variable.
    global _pool
    # Take the lock.
    with _pool_lock:
        # Check whether the pool exists.
        if _pool is not None:
            # If so, close its connections.
            _pool.close()
            # Forget the pool.
            _pool = None


# Define a function that runs a query and returns a table.
def _fetch_frame(sql: str, params: dict[str, Any] | None) -> FrameResult:
    # Borrow a connection from the pool.
    with _get_pool().connection() as conn:
        # Open a cursor, the object that runs SQL.
        cur = conn.cursor()
        # Start a block to clean up afterwards.
        try:
            # Run the SQL with its values.
            cur.execute(sql, params)
            # Read all the rows into a table.
            frame = cur.fetch_pandas_all()
            # Return the table with the query id.
            return FrameResult(frame, cur.sfqid)
        # In every case, clean up.
        finally:
            # Close the cursor.
            cur.close()


# Define a function that runs one statement for many rows.
def _execute_many(sql: str, rows: Sequence[dict[str, Any]]) -> ExecResult:
    # Borrow a connection from the pool.
    with _get_pool().connection() as conn:
        # Open a cursor.
        cur = conn.cursor()
        # Start a block to clean up afterwards.
        try:
            # Run the statement once for each row.
            cur.executemany(sql, list(rows))
            # Return the number of rows and the query id.
            return ExecResult(len(rows), cur.sfqid)
        # In every case, clean up.
        finally:
            # Close the cursor.
            cur.close()


# Hold the cache of reads shared inside one request, empty at first.
_shared_reads: contextvars.ContextVar[dict | None] = contextvars.ContextVar("shared_reads", default=None)


# Make the next function usable in a "with" block.
@contextmanager
# Define the function that opens the shared-reads mode.
def shared_reads() -> Iterator[None]:
    # Describe the mode: identical reads happen once and are shared.
    """While this is open (one combined request), identical reads are made once and shared, also between reads running at the same time. Everything is
    dropped when it closes: nothing is reused by a later request. Only reads pass through fetch_frame. Never open it around a write."""
    # Start a new empty cache.
    token = _shared_reads.set({})
    # Start a block to clean up afterwards.
    try:
        # Run the work inside the block.
        yield
    # In every case, clean up.
    finally:
        # Drop the cache.
        _shared_reads.reset(token)


# Define an async function that runs a query and returns a table.
async def fetch_frame(sql: str, params: dict[str, Any] | None = None) -> FrameResult:
    # Check whether shared reads are on.
    shared = _shared_reads.get()
    # If they are off.
    if shared is None:
        # Run the query on a worker thread and return the result.
        return await run_in_threadpool(_fetch_frame, sql, params)
    # Build a key from the SQL and its values.
    key = (sql, repr(sorted((params or {}).items())))
    # Look for a read already started with the same key.
    task = shared.get(key)
    # Check whether there is none.
    if task is None:
        # If so, start the read and remember it.
        task = shared[key] = asyncio.ensure_future(run_in_threadpool(_fetch_frame, sql, params))
    # Start a block to catch errors.
    try:
        # Wait for the result without cancelling the shared read.
        result = await asyncio.shield(task)
    # If the read failed, handle the error.
    except Exception:
        # Check whether the failed read is still the remembered one.
        if shared.get(key) is task:                  # a failed read is not reused
            # If so, forget it so it is not reused.
            del shared[key]
        # Pass the error on.
        raise
    # Return a copy of the table, so every reader gets its own.
    return FrameResult(result.frame.copy(), result.query_id)        # every reader gets its own copy


# Define an async function that runs one statement for many rows.
async def execute_many(sql: str, rows: Sequence[dict[str, Any]]) -> ExecResult:
    # Run it on a worker thread and return the result.
    return await run_in_threadpool(_execute_many, sql, rows)


# ---- readings -------------------------------------------------------------------------------

# Define an async function that stores readings.
async def insert_readings(rows: Sequence[dict[str, Any]]) -> ExecResult:
    # Run an INSERT for all the rows.
    return await execute_many(
        # Name the table and the columns to fill.
        "INSERT INTO READINGS (SENSOR_ID, MEASURED_AT, VALUE, SUBGROUP_ID) "
        # Say which value goes into each column.
        "VALUES (%(sensor_id)s, %(measured_at)s, %(value)s, %(subgroup_id)s)",
        # Pass the rows.
        rows,
    )


# Define an async function that reads recent readings of a sensor.
async def select_readings(sensor_id: str, limit: int) -> FrameResult:
    # Run a SELECT query.
    return await fetch_frame(
        # Name the columns to read.
        "SELECT READING_ID, SENSOR_ID, MEASURED_AT, VALUE, SUBGROUP_ID, INGESTED_AT "
        # Choose the sensor, newest first, up to the limit.
        "FROM READINGS WHERE SENSOR_ID = %(sensor_id)s ORDER BY MEASURED_AT DESC LIMIT %(limit)s",
        # Pass the sensor id and the limit.
        {"sensor_id": sensor_id, "limit": limit},
    )


# Define a helper that turns a time into a plain UTC time.
def _utc_naive(ts: Any) -> Any:
    # Describe why.
    """TIMESTAMP_NTZ columns hold UTC: aware datetimes are converted, naive ones are taken as UTC."""
    # Check whether the time has a time zone.
    if isinstance(ts, datetime) and ts.tzinfo is not None:
        # If so, convert it to UTC and drop the label.
        return ts.astimezone(timezone.utc).replace(tzinfo=None)
    # Otherwise, return it as it is.
    return ts


# Define a helper that turns the first row of a table into a dictionary.
def _row_dict(frame: pd.DataFrame) -> dict[str, Any] | None:
    # Check whether the table is empty.
    if len(frame) == 0:
        # If so, return nothing.
        return None
    # Take the first row, replace missing values with None and return it as a dictionary.
    return frame.iloc[[0]].astype(object).where(frame.iloc[[0]].notna(), None).iloc[0].to_dict()


# Define an async helper that fetches one row.
async def _fetch_row(sql: str, params: dict[str, Any]) -> DictResult:
    # Run the query.
    res = await fetch_frame(sql, params)
    # Return the first row with the query id.
    return DictResult(_row_dict(res.frame), res.query_id)


# Define a function that runs work inside a database transaction.
def _run_transaction(work: Callable[[Any], tuple[Any, str]]) -> Any:
    # Describe it: begin, commit, and roll back on error.
    """BEGIN ... COMMIT on one pooled connection; ROLLBACK on any error.
    `work(cursor)` returns (result, last_data_statement_query_id)."""
    # Borrow a connection from the pool.
    with _get_pool().connection() as conn:
        # Open a cursor.
        cur = conn.cursor()
        # Start a block to clean up afterwards.
        try:
            # Begin the transaction.
            cur.execute("BEGIN")
            # Start a block to catch errors.
            try:
                # Do the work.
                result = work(cur)
                # Save all the changes.
                cur.execute("COMMIT")
                # Return the result.
                return result
            # If anything goes wrong, handle it.
            except BaseException:
                # Start a block to catch errors.
                try:
                    # Undo all the changes.
                    cur.execute("ROLLBACK")
                # If undoing fails, handle it.
                except Exception:
                    # Ignore it.
                    pass
                # Pass the original error on.
                raise
        # In every case, clean up.
        finally:
            # Close the cursor.
            cur.close()


# ---- reads ----------------------------------------------------------------------------------

# Name the columns read for each measurement.
_MEASUREMENT_COLS = (
    # List the first group of columns.
    "MEASUREMENT_ID, PARAM_ID, MACHINE_ID, PRODUCT_ID, MEASURED_AT, SUBGROUP_ID, "
    # List the second group of columns.
    "SEQ_IN_SUBGROUP, LOT_ID, VALUE, QUALITY"
)
# Name the columns read for each inspection.
_INSPECTION_COLS = (
    # List the inspection columns.
    "INSPECTION_ID, PARAM_ID, INSPECTED_AT, SAMPLE_SIZE, DEFECTIVES, DEFECTS, OPPORTUNITIES, UNITS"
)


# Define a helper that builds the WHERE part of a measurement query.
def _window_filter(alias: str, machine_id: Any, product_id: Any, t_from: Any, t_to: Any, param_id: Any):
    # Start the condition text.
    sql = (
        # Filter on the parameter and the start time.
        f"{alias}PARAM_ID = %(param_id)s AND {alias}MEASURED_AT >= %(t_from)s "
        # Filter on the end time.
        f"AND {alias}MEASURED_AT < %(t_to)s"
    )
    # Prepare the values for those filters.
    params: dict[str, Any] = {"param_id": param_id, "t_from": _utc_naive(t_from), "t_to": _utc_naive(t_to)}
    # Check whether a machine was given.
    if machine_id is not None:
        # If so, add a machine filter.
        sql += f" AND {alias}MACHINE_ID = %(machine_id)s"
        # Add the machine value.
        params["machine_id"] = machine_id
    # Check whether a product was given.
    if product_id is not None:
        # If so, add a product filter.
        sql += f" AND {alias}PRODUCT_ID = %(product_id)s"
        # Add the product value.
        params["product_id"] = product_id
    # Return the condition and its values.
    return sql, params


# Define an async function that fetches measurements.
async def fetch_measurements(
    # Take the parameter id.
    param_id: Any,
    # Take the start time.
    from_ts: datetime,
    # Take the end time.
    to_ts: datetime,
    # Take the optional machine.
    machine_id: Any = None,
    # Take the optional product.
    product_id: Any = None,
    # Take the optional row limit.
    limit: int | None = None,
# Say that the function returns a table result.
) -> FrameResult:
    # Describe the time window and the order.
    """MEASURED_AT >= from_ts and < to_ts, ORDER BY MEASURED_AT, MEASUREMENT_ID.
    `limit` is optional; callers that enforce MAX_ROWS pass MAX_ROWS + 1."""
    # Build the filter.
    where, params = _window_filter("", machine_id, product_id, from_ts, to_ts, param_id)
    # Build the query on the measurement view, ordered by time.
    sql = f"SELECT {_MEASUREMENT_COLS} FROM V_MEASUREMENT WHERE {where} ORDER BY MEASURED_AT, MEASUREMENT_ID"
    # Check whether a limit was given.
    if limit is not None:
        # If so, add it to the query.
        sql += " LIMIT %(limit)s"
        # Add its value.
        params["limit"] = limit
    # Run the query and return the result.
    return await fetch_frame(sql, params)


# PREVIEW records: counts or machine stops a person types for ONE read. While that request runs they are what the read returns; no row is read or written.
# Hold the inspection counts typed in for a preview, empty at first.
_preview_inspections: contextvars.ContextVar = contextvars.ContextVar("preview_inspections", default=None)
# Hold the machine stops typed in for a preview, empty at first.
_preview_events: contextvars.ContextVar = contextvars.ContextVar("preview_events", default=None)


# Make the next function usable in a "with" block.
@contextmanager
# Define the function that sets preview inspection counts.
def preview_inspections(param_id: int, rows: list[dict]):
    # Describe the rows.
    """`rows`: sample_size, defectives, defects, opportunities, units (the last four may be None)."""
    # Build a table from the typed rows.
    frame = pd.DataFrame([{"INSPECTION_ID": i + 1, "PARAM_ID": param_id, "INSPECTED_AT": pd.Timestamp("1970-01-01") + pd.Timedelta(minutes=i), "SAMPLE_SIZE": r["sample_size"],
                           # Add the defect counts.
                           "DEFECTIVES": r.get("defectives"), "DEFECTS": r.get("defects"), "OPPORTUNITIES": r.get("opportunities"), "UNITS": r.get("units")} for i, r in enumerate(rows)])
    # Loop over the number columns.
    for c in ("SAMPLE_SIZE", "DEFECTIVES", "DEFECTS", "OPPORTUNITIES", "UNITS"):
        # Turn each into decimal numbers.
        frame[c] = frame[c].astype("float64")
    # Remember the table for this request.
    token = _preview_inspections.set((param_id, frame))
    # Start a block to clean up afterwards.
    try:
        # Run the work inside the block.
        yield
    # In every case, clean up.
    finally:
        # Forget the table.
        _preview_inspections.reset(token)


# Make the next function usable in a "with" block.
@contextmanager
# Define the function that sets preview machine stops.
def preview_events(machine_id: str, events: list[tuple]):
    # Describe the events.
    """`events`: (event_type, started_at, ended_at or None)."""
    # Build a table from the typed events.
    frame = pd.DataFrame([(i + 1, machine_id, kind, start, end, None) for i, (kind, start, end) in enumerate(events)],
                         # Name its columns.
                         columns=["EVENT_ID", "MACHINE_ID", "EVENT_TYPE", "STARTED_AT", "ENDED_AT", "NOTE"])
    # Remember the table for this request.
    token = _preview_events.set((machine_id, frame))
    # Start a block to clean up afterwards.
    try:
        # Run the work inside the block.
        yield
    # In every case, clean up.
    finally:
        # Forget the table.
        _preview_events.reset(token)


# Define an async function that fetches inspections.
async def fetch_inspections(
    # Take the parameter id, the times and the limit.
    param_id: Any, from_ts: datetime, to_ts: datetime, limit: int | None = None
# Say that the function returns a table result.
) -> FrameResult:
    # Describe the time window and the order.
    """INSPECTED_AT >= from_ts and < to_ts, ORDER BY INSPECTED_AT, INSPECTION_ID.
    V_INSPECTION has no machine or product column, so there is no such filter."""
    # Check whether preview inspections exist for this request.
    preview = _preview_inspections.get()
    # Check whether they are for this parameter.
    if preview is not None and preview[0] == param_id:
        # If so, return a copy of them.
        return FrameResult(preview[1].copy(), "preview")
    # Prepare the values for the query.
    params: dict[str, Any] = {"param_id": param_id, "t_from": _utc_naive(from_ts), "t_to": _utc_naive(to_ts)}
    # Start building the query text.
    sql = (
        # Select the inspection columns for the parameter.
        f"SELECT {_INSPECTION_COLS} FROM V_INSPECTION WHERE PARAM_ID = %(param_id)s "
        # Filter on the time window and order by time.
        "AND INSPECTED_AT >= %(t_from)s AND INSPECTED_AT < %(t_to)s ORDER BY INSPECTED_AT, INSPECTION_ID"
    )
    # Check whether a limit was given.
    if limit is not None:
        # If so, add it to the query.
        sql += " LIMIT %(limit)s"
        # Add its value.
        params["limit"] = limit
    # Run the query and return the result.
    return await fetch_frame(sql, params)


# Define an async function that fetches the defect classes of a parameter.
async def fetch_defect_classes(param_id: Any) -> FrameResult:
    # Describe the columns.
    """DIM_DEFECT_CLASS rows of a parameter: DEFECT_CLASS_ID, NAME, WEIGHT."""
    # Run a query on the defect class table for the parameter.
    return await fetch_frame("SELECT DEFECT_CLASS_ID, NAME, WEIGHT FROM DIM_DEFECT_CLASS WHERE PARAM_ID = %(param_id)s ORDER BY DEFECT_CLASS_ID",
                             # Pass the parameter id.
                             {"param_id": param_id})


# Define an async function that fetches the defect counts per class.
async def fetch_defect_counts(param_id: Any, from_ts: datetime, to_ts: datetime) -> FrameResult:
    # Describe the columns.
    """Per-class defect counts (INSPECTION_ID, DEFECT_CLASS_ID, DEFECT_COUNT) of the inspections in [from_ts, to_ts)."""
    # Run a query.
    return await fetch_frame(
        # Select the counts from the defect count table.
        "SELECT d.INSPECTION_ID, d.DEFECT_CLASS_ID, d.DEFECT_COUNT FROM INSPECTION_DEFECT_COUNT d "
        # Join it to the inspections of the parameter.
        "JOIN V_INSPECTION i ON i.INSPECTION_ID = d.INSPECTION_ID WHERE i.PARAM_ID = %(param_id)s "
        # Filter on the time window and order the rows.
        "AND i.INSPECTED_AT >= %(t_from)s AND i.INSPECTED_AT < %(t_to)s ORDER BY d.INSPECTION_ID, d.DEFECT_CLASS_ID",
        # Pass the parameter and the times.
        {"param_id": param_id, "t_from": _utc_naive(from_ts), "t_to": _utc_naive(to_ts)})


# Define an async function that fetches the ids of excluded measurements.
async def select_exclusion_ids(
    # Take the parameter, the times, the machine and the product.
    param_id: Any, t_from: Any, t_to: Any, machine_id: Any, product_id: Any
# Say that the function returns a table result.
) -> FrameResult:
    # Build the filter for the measurement view.
    where, params = _window_filter("m.", machine_id, product_id, t_from, t_to, param_id)
    # Run a query.
    return await fetch_frame(
        # Select the excluded measurement ids from the exclusion table.
        "SELECT e.MEASUREMENT_ID FROM CTRL_EXCLUSION e "
        # Join it to the measurement view and apply the filter.
        f"JOIN V_MEASUREMENT m ON m.MEASUREMENT_ID = e.MEASUREMENT_ID WHERE {where}",
        # Pass the filter values.
        params,
    )


# Define an async function that fetches the list of parameters.
async def fetch_parameter_catalog() -> FrameResult:
    # Describe the result: each parameter with its products, times and counts.
    """Read only: every parameter with, per PRODUCT_ID in V_MEASUREMENT, the first and last reading time and the number of readings (all qualities). A parameter without
    readings gives one row with NULL product, times and count. It selects only columns every released schema has."""
    # Run a query.
    return await fetch_frame(
        # Select the parameter columns and the reading summary.
        "SELECT p.PARAM_ID, p.MACHINE_ID, p.TAG, p.UOM, m.PRODUCT_ID, m.FIRST_AT, m.LAST_AT, m.N_READINGS FROM DIM_PARAMETER p "
        # Join a summary of the readings for each parameter and product.
        "LEFT JOIN (SELECT PARAM_ID, PRODUCT_ID, MIN(MEASURED_AT) AS FIRST_AT, MAX(MEASURED_AT) AS LAST_AT, COUNT(*) AS N_READINGS FROM V_MEASUREMENT "
        # Limit it to readings that belong to a parameter and group them.
        "WHERE PARAM_ID IS NOT NULL GROUP BY PARAM_ID, PRODUCT_ID) m ON m.PARAM_ID = p.PARAM_ID "
        # Order the rows and pass no values.
        "ORDER BY p.MACHINE_ID, p.TAG, p.PARAM_ID, m.PRODUCT_ID", {})


# Specification limits a person TYPES for one read: they exist only while that request runs, for that one parameter, and are never written.
# Hold the specification limits typed in for one request, empty at first.
_typed_limits: contextvars.ContextVar = contextvars.ContextVar("typed_limits", default=None)


# Make the next function usable in a "with" block.
@contextmanager
# Define the function that sets the typed limits.
def typed_limits(param_id: int, limits: dict):
    # Describe the allowed limits.
    """`limits`: any of LSL, USL, TARGET, RESOLUTION. A value that is not given stays as stored. Nested uses add parameters."""
    # Keep only the limits that were given.
    given = {k: v for k, v in limits.items() if v is not None}
    # Read the limits set by any outer use.
    outer = _typed_limits.get() or {}
    # Remember the combined limits for this request.
    token = _typed_limits.set({**outer, param_id: given} if given else (outer or None))
    # Start a block to clean up afterwards.
    try:
        # Run the work inside the block.
        yield
    # In every case, clean up.
    finally:
        # Forget the typed limits.
        _typed_limits.reset(token)


# Define an async function that fetches a parameter.
async def fetch_parameter(param_id: Any) -> DictResult:
    # Read the stored parameter.
    result = await _stored_parameter(param_id)
    # Read the typed limits.
    typed = _typed_limits.get()
    # Check whether typed limits exist for this parameter.
    if typed is not None and result.row is not None and param_id in typed:
        # If so, return the stored row with the typed limits on top.
        return DictResult({**result.row, **typed[param_id]}, result.query_id)
    # Otherwise, return the stored row.
    return result


# Define an async function that fetches the stored parameter.
async def _stored_parameter(param_id: Any) -> DictResult:
    # Fetch one row.
    return await _fetch_row(
        # Select the parameter columns.
        "SELECT PARAM_ID, MACHINE_ID, TAG, UOM, LSL, USL, TARGET, RESOLUTION, IS_ONE_SIDED, IS_CONTROL_MATERIAL, EXPECTED_DRIFT, IS_CUSTOMER_CRITICAL "
        # Filter on the parameter id.
        "FROM DIM_PARAMETER WHERE PARAM_ID = %(param_id)s",
        # Pass the parameter id.
        {"param_id": param_id},
    )


# Define an async function that saves the specification of a parameter.
async def update_parameter_spec(param_id: int, lsl: float | None, usl: float | None, target: float | None) -> DictResult:
    # Describe it: bound values, one parameter per call.
    """The specification of a parameter (DIM_PARAMETER): bound parameters, one parameter per call."""
    # Define the work to run inside a transaction.
    def work(cur):
        # Run an UPDATE that sets the three specification values.
        cur.execute("UPDATE DIM_PARAMETER SET LSL = %(lsl)s, USL = %(usl)s, TARGET = %(target)s WHERE PARAM_ID = %(param_id)s",
                    # Pass the values.
                    {"lsl": lsl, "usl": usl, "target": target, "param_id": param_id})
        # Snowflake does not enforce that PARAM_ID is unique. Anything but exactly one changed row is rolled back.
        # Check whether the number of changed rows is not exactly one.
        if int(cur.rowcount or 0) != 1:
            # If so, stop and undo, because the parameter id is not unique.
            raise PreconditionFailed("PARAM_ID_NOT_UNIQUE", f"The change would affect {int(cur.rowcount or 0)} parameter rows instead of one. Nothing was saved. Ask your database "
                                     # Add advice and details to the error.
                                     "administrator to check the parameter numbering.", param_id=param_id, rows=int(cur.rowcount or 0))
        # Return the result.
        return DictResult({"updated": 1}, cur.sfqid), cur.sfqid
    # Run the work in a transaction on a worker thread.
    return await run_in_threadpool(lambda: _run_transaction(work)[0])


# Define an async function that saves the flags of a parameter.
async def update_parameter_flags(param_id: int, changes: dict) -> DictResult:
    # Describe it and the fixed list of allowed columns.
    """Set the boolean flags of a parameter (bound values; the column names come from a fixed allow-list)."""
    # List the allowed flag columns.
    allowed = ("IS_CONTROL_MATERIAL", "EXPECTED_DRIFT", "IS_CUSTOMER_CRITICAL")
    # Keep only the allowed ones.
    cols = [c for c in changes if c in allowed]
    # Check whether there are none.
    if not cols:
        # If so, stop with an error.
        raise ValueError("no known flag")

    # Define the work to run inside a transaction.
    def work(cur):
        # Build the SET part of the query for the chosen columns.
        sets = ", ".join(f"{c} = %({c.lower()})s" for c in cols)
        # Run the UPDATE with the flag values.
        cur.execute(f"UPDATE DIM_PARAMETER SET {sets} WHERE PARAM_ID = %(param_id)s", {**{c.lower(): bool(changes[c]) for c in cols}, "param_id": param_id})
        # Return the number of rows updated.
        return DictResult({"updated": int(cur.rowcount or 0)}, cur.sfqid), cur.sfqid
    # Run the work in a transaction on a worker thread.
    return await run_in_threadpool(lambda: _run_transaction(work)[0])


# A PREVIEW chart exists only while one request runs: its settings come from that request and no row is read or written. Its id can never be a stored one.
# Set the id used by the temporary preview chart, which is never a stored id.
PREVIEW_CHART_ID = -1
# Hold the preview chart settings for one request, empty at first.
_preview_chart: contextvars.ContextVar = contextvars.ContextVar("preview_chart", default=None)


# Make the next function usable in a "with" block.
@contextmanager
# Define the function that sets the preview chart.
def preview_chart(row: dict):
    # Remember the chart for this request.
    token = _preview_chart.set({**row, "CHART_ID": PREVIEW_CHART_ID})
    # Start a block to clean up afterwards.
    try:
        # Run the work inside the block.
        yield
    # In every case, clean up.
    finally:
        # Forget the chart.
        _preview_chart.reset(token)


# Hold the preview limits for one request, empty at first.
_preview_limits: contextvars.ContextVar = contextvars.ContextVar("preview_limits", default=None)
# List the columns of a limit row.
_LIMIT_COLUMNS = ["LIMIT_ID", "CHART_ID", "CL", "UCL", "LCL", "SIGMA", "SIGMA_METHOD", "N_POINTS", "LIMIT_SOURCE", "VALID_FROM", "VALID_TO", "LOCKED_BY", "LOCKED_AT",
                  # Finish the list of columns.
                  "CONSTANTS_VERSION", "SOURCE_QUERY_ID", "BASELINE_FROM", "BASELINE_TO"]


# Make the next function usable in a "with" block.
@contextmanager
# Define the function that keeps preview limits in memory.
def preview_limits():
    # Describe that nothing is written to the database.
    """While open, limits 'frozen' for the temporary preview chart are kept in memory (insert_limits appends here, fetch_limits reads from here): nothing is
    written to the database."""
    # Start an empty list of limits for this request.
    token = _preview_limits.set([])
    # Start a block to clean up afterwards.
    try:
        # Run the work inside the block.
        yield
    # In every case, clean up.
    finally:
        # Forget the limits.
        _preview_limits.reset(token)


# Define an async function that fetches a chart.
async def fetch_chart(chart_id: Any) -> DictResult:
    # Read the preview chart.
    preview = _preview_chart.get()
    # Check whether this is the preview chart.
    if preview is not None and chart_id == PREVIEW_CHART_ID:
        # If so, return it.
        return DictResult(dict(preview), "preview")
    # Otherwise, fetch one row.
    return await _fetch_row(
        # Select the first chart columns.
        "SELECT CHART_ID, PARAM_ID, CHART_TYPE, SUBGROUP_MODE, SUBGROUP_SIZE, SUBGROUP_SECONDS, RULE_SET, "
        # Select the other chart columns.
        "BASELINE_FROM, BASELINE_TO, LAMBDA, EWMA_L, CUSUM_K, CUSUM_H, IS_ACTIVE, IS_CRITICAL, MACHINE_ID, PRODUCT_ID "
        # Filter on the chart id.
        "FROM CTRL_CHART_CONFIG WHERE CHART_ID = %(chart_id)s",
        # Pass the chart id.
        {"chart_id": chart_id},
    )


# Define an async function that fetches the limits of a chart.
async def fetch_limits(chart_id: Any, from_ts: datetime, to_ts: datetime) -> FrameResult:
    # Describe the time overlap rule.
    """Limit rows whose [VALID_FROM, VALID_TO) overlaps [from_ts, to_ts); NULL VALID_TO is open-ended."""
    # Read the preview limits.
    kept = _preview_limits.get()
    # Check whether this is the preview chart.
    if kept is not None and chart_id == PREVIEW_CHART_ID:
        # If so, build a table from them.
        frame = pd.DataFrame(kept, columns=_LIMIT_COLUMNS)
        # Check whether the table has rows.
        if len(frame):
            # If so, turn the times into plain times.
            lo, hi = pd.Timestamp(_utc_naive(from_ts)), pd.Timestamp(_utc_naive(to_ts))
            # Keep only the rows that overlap the window.
            frame = frame[(pd.to_datetime(frame["VALID_FROM"]) < hi) & (frame["VALID_TO"].isna() | (pd.to_datetime(frame["VALID_TO"]) > lo))].reset_index(drop=True)
        # Return the table.
        return FrameResult(frame, "preview")
    # Otherwise, run a query.
    return await fetch_frame(
        # Select the first limit columns.
        "SELECT LIMIT_ID, CHART_ID, CL, UCL, LCL, SIGMA, SIGMA_METHOD, N_POINTS, LIMIT_SOURCE, VALID_FROM, "
        # Select the other limit columns.
        "VALID_TO, LOCKED_BY, LOCKED_AT, CONSTANTS_VERSION, SOURCE_QUERY_ID, BASELINE_FROM, BASELINE_TO FROM CTRL_LIMITS "
        # Filter on the chart and the end of the window.
        "WHERE CHART_ID = %(chart_id)s AND VALID_FROM < %(t_to)s "
        # Keep open-ended limits and those still valid, ordered by time.
        "AND (VALID_TO IS NULL OR VALID_TO > %(t_from)s) ORDER BY VALID_FROM, LIMIT_ID",
        # Pass the chart id and the times.
        {"chart_id": chart_id, "t_from": _utc_naive(from_ts), "t_to": _utc_naive(to_ts)},
    )


# Define an async function that fetches the events of a machine.
async def fetch_events(machine_id: Any, from_ts: datetime, to_ts: datetime) -> FrameResult:
    # Describe the time overlap rule.
    """Events overlapping the window: STARTED_AT < to_ts and (ENDED_AT is NULL or ENDED_AT >= from_ts)."""
    # Read the preview events.
    preview = _preview_events.get()
    # Check whether they are for this machine.
    if preview is not None and preview[0] == machine_id:
        # If so, take the table.
        f = preview[1]
        # Find the events that overlap the window.
        inside = (pd.to_datetime(f["STARTED_AT"]) < pd.Timestamp(_utc_naive(to_ts))) & (f["ENDED_AT"].isna() | (pd.to_datetime(f["ENDED_AT"]) >= pd.Timestamp(_utc_naive(from_ts))))
        # Return those events in order.
        return FrameResult(f[inside].sort_values(["STARTED_AT", "EVENT_ID"]).reset_index(drop=True), "preview")
    # Otherwise, run a query.
    return await fetch_frame(
        # Select the event columns from the event view.
        "SELECT EVENT_ID, MACHINE_ID, EVENT_TYPE, STARTED_AT, ENDED_AT, NOTE FROM V_EVENT "
        # Filter on the machine and the end of the window.
        "WHERE MACHINE_ID = %(machine_id)s AND STARTED_AT < %(t_to)s "
        # Keep open-ended events and those still running, ordered by time.
        "AND (ENDED_AT IS NULL OR ENDED_AT >= %(t_from)s) ORDER BY STARTED_AT, EVENT_ID",
        # Pass the machine and the times.
        {"machine_id": machine_id, "t_from": _utc_naive(from_ts), "t_to": _utc_naive(to_ts)},
    )


# A PREVIEW gauge study exists only while one request runs: its readings come from that request and no row is read or written. Its id can never be stored.
# Set the id used by the temporary preview study, which is never a stored id.
PREVIEW_STUDY_ID = -1
# Hold the preview study for one request, empty at first.
_preview_study: contextvars.ContextVar = contextvars.ContextVar("preview_study", default=None)


# Make the next function usable in a "with" block.
@contextmanager
# Define the function that sets the preview study.
def preview_study(header: dict, readings: list[tuple]):
    # Describe the readings.
    """`readings`: (part_no, operator_id, trial_no, value, rating, reference_value), as insert_msa_study takes them."""
    # List the columns of a study reading.
    cols = ["STUDY_ID", "PART_NO", "OPERATOR_ID", "TRIAL_NO", "VALUE", "RATING", "REFERENCE_VALUE"]
    # Build a sorted table of the readings.
    frame = pd.DataFrame([(PREVIEW_STUDY_ID, *r) for r in readings], columns=cols).sort_values(["PART_NO", "OPERATOR_ID", "TRIAL_NO"], kind="stable").reset_index(drop=True)
    # Loop over the number columns.
    for c in ("VALUE", "RATING", "REFERENCE_VALUE"):
        # Turn each into decimal numbers.
        frame[c] = frame[c].astype("float64")
    # Remember the study for this request.
    token = _preview_study.set(({**header, "STUDY_ID": PREVIEW_STUDY_ID}, frame))
    # Start a block to clean up afterwards.
    try:
        # Run the work inside the block.
        yield
    # In every case, clean up.
    finally:
        # Forget the study.
        _preview_study.reset(token)


# Define an async function that fetches a measurement system study.
async def fetch_msa_study(study_id: Any) -> MsaStudyResult:
    # Describe the result: the header and the readings.
    """Study header plus its readings (ORDER BY PART_NO, OPERATOR_ID, TRIAL_NO)."""
    # Read the preview study.
    preview = _preview_study.get()
    # Check whether this is the preview study.
    if preview is not None and study_id == PREVIEW_STUDY_ID:
        # If so, return a copy of it.
        return MsaStudyResult(dict(preview[0]), preview[1].copy(), "preview")
    # Otherwise, fetch the study header.
    study = await _fetch_row(
        # Select the header columns.
        "SELECT STUDY_ID, PARAM_ID, STUDY_TYPE, STUDY_DATE, N_PARTS, N_OPERATORS, N_TRIALS "
        # Filter on the study id.
        "FROM MSA_STUDY WHERE STUDY_ID = %(study_id)s",
        # Pass the study id.
        {"study_id": study_id},
    )
    # List the columns of a study reading.
    cols = ["STUDY_ID", "PART_NO", "OPERATOR_ID", "TRIAL_NO", "VALUE", "RATING", "REFERENCE_VALUE"]
    # Check whether the study does not exist.
    if study.row is None:
        # If so, return an empty result.
        return MsaStudyResult(None, pd.DataFrame(columns=cols), study.query_id)
    # Otherwise, fetch the readings.
    rd = await fetch_frame(
        # Select the columns from the reading table for the study.
        f"SELECT {', '.join(cols)} FROM FACT_MSA_READING WHERE STUDY_ID = %(study_id)s "
        # Order the rows.
        "ORDER BY PART_NO, OPERATOR_ID, TRIAL_NO",
        # Pass the study id.
        {"study_id": study_id},
    )
    # Return the header and the readings.
    return MsaStudyResult(study.row, rd.frame, rd.query_id)


# ---- writes (each in ONE transaction) -------------------------------------------------------

# Name the columns written for a limit row.
_LIMIT_COLS = (
    # List the first group of columns.
    "CHART_ID, CL, UCL, LCL, SIGMA, SIGMA_METHOD, N_POINTS, LIMIT_SOURCE, VALID_FROM, VALID_TO, "
    # List the second group of columns.
    "LOCKED_BY, LOCKED_AT, CONSTANTS_VERSION, SOURCE_QUERY_ID, BASELINE_FROM, BASELINE_TO"
)


# Define a function that stores a limit row.
def _insert_limits(p: dict[str, Any]) -> InsertLimitsResult:
    # Read whether to insert only if no open limit exists.
    only_if_none_open = bool(p.pop("only_if_none_open", False))

    # Define the work to run inside a transaction.
    def work(cur):
        # Build the list of values to insert.
        values = ("%(chart_id)s, %(cl)s, %(ucl)s, %(lcl)s, %(sigma)s, %(sigma_method)s, %(n_points)s, %(limit_source)s, %(valid_from)s, %(valid_to)s, "
                  # Finish the list of values.
                  "%(locked_by)s, %(locked_at)s, %(constants_version)s, %(source_query_id)s, %(baseline_from)s, %(baseline_to)s")
        # Check whether the insert is only allowed when no open limit exists.
        if only_if_none_open:      # one statement: of two concurrent freezes only one finds no open frozen row, the other inserts nothing
            # If so, insert in one statement that checks that no open frozen limit exists.
            cur.execute(f"INSERT INTO CTRL_LIMITS ({_LIMIT_COLS}) SELECT {values} WHERE NOT EXISTS (SELECT 1 FROM CTRL_LIMITS WHERE CHART_ID = %(chart_id)s "
                        # Finish the check.
                        "AND VALID_TO IS NULL AND LOCKED_BY IS NOT NULL)", p)
            # Check whether nothing was inserted.
            if (cur.rowcount or 0) == 0:
                # If so, return a result with no limit id.
                return InsertLimitsResult(None, cur.sfqid), cur.sfqid
        # Otherwise.
        else:
            # Insert the limit row.
            cur.execute(f"INSERT INTO CTRL_LIMITS ({_LIMIT_COLS}) VALUES ({values})", p)
        # Remember the query id.
        qid = cur.sfqid
        # Read the new id back inside the same transaction (AUTOINCREMENT has no RETURNING).
        # Read the new limit id back in the same transaction.
        cur.execute(
            # Select the id for the chart.
            "SELECT LIMIT_ID FROM CTRL_LIMITS WHERE CHART_ID = %(chart_id)s "
            # Match the row by its source query and lock time.
            "AND EQUAL_NULL(SOURCE_QUERY_ID, %(source_query_id)s) AND EQUAL_NULL(LOCKED_AT, %(locked_at)s) "
            # Match its locker and start time.
            "AND EQUAL_NULL(LOCKED_BY, %(locked_by)s) AND EQUAL_NULL(VALID_FROM, %(valid_from)s) "
            # Take the newest match.
            "ORDER BY LIMIT_ID DESC LIMIT 1",
            # Pass the values.
            p,
        )
        # Read the row found.
        row = cur.fetchone()
        # Return the new limit id with the query id.
        return InsertLimitsResult(int(row[0]), qid), qid

    # Run the work in a transaction and return the result.
    return _run_transaction(work)[0]


# Define an async function that stores a limit row.
async def insert_limits(
    # Take all the values by name only.
    *,
    # Take the chart id.
    chart_id: int,
    # Take the centre line.
    cl: float | None,
    # Take the upper limit.
    ucl: float | None,
    # Take the lower limit.
    lcl: float | None,
    # Take the sigma.
    sigma: float | None,
    # Take the sigma method.
    sigma_method: str | None,
    # Take the number of points.
    n_points: int | None,
    # Take the limit source.
    limit_source: str | None,
    # Take the start of validity.
    valid_from: datetime | None,
    # Take the end of validity.
    valid_to: datetime | None,
    # Take who locked it.
    locked_by: str | None,
    # Take when it was locked.
    locked_at: datetime | None,
    # Take the version of the constants.
    constants_version: str | None,
    # Take the id of the query it came from.
    source_query_id: str | None,
    # Take the start of the baseline.
    baseline_from: datetime | None = None,
    # Take the end of the baseline.
    baseline_to: datetime | None = None,
    # Take whether to insert only if no open limit exists.
    only_if_none_open: bool = False,
# Say that the function returns a limit result.
) -> InsertLimitsResult:
    # Describe the function and its options.
    """Append of one CTRL_LIMITS row (older rows are not closed here). baseline_from / baseline_to: the window the limits were computed from, stored on
    the row so the limits can be traced to their data. only_if_none_open: insert only when the chart has no open frozen row (limit_id None when it had one:
    the loser of two concurrent freezes)."""
    # Read the preview limits.
    kept = _preview_limits.get()
    # Check whether this is the preview chart.
    if kept is not None and chart_id == PREVIEW_CHART_ID:           # a preview: kept in memory, never written
        # If so, add the limit to the list in memory.
        kept.append({"LIMIT_ID": len(kept) + 1, "CHART_ID": chart_id, "CL": cl, "UCL": ucl, "LCL": lcl, "SIGMA": sigma, "SIGMA_METHOD": sigma_method, "N_POINTS": n_points,
                     # Add the source, the validity times and the locker.
                     "LIMIT_SOURCE": limit_source, "VALID_FROM": _utc_naive(valid_from), "VALID_TO": None if valid_to is None else _utc_naive(valid_to),
                     # Add the lock time, the constants version and the source query.
                     "LOCKED_BY": locked_by, "LOCKED_AT": _utc_naive(locked_at), "CONSTANTS_VERSION": constants_version, "SOURCE_QUERY_ID": source_query_id,
                     # Add the baseline times.
                     "BASELINE_FROM": _utc_naive(baseline_from), "BASELINE_TO": _utc_naive(baseline_to)})
        # Return the result without writing anything.
        return InsertLimitsResult(len(kept), "preview")
    # Collect the values for the query.
    params = dict(
        # Add the chart, the limits and the sigma.
        chart_id=chart_id, cl=cl, ucl=ucl, lcl=lcl, sigma=sigma, sigma_method=sigma_method,
        # Add the points, the source and the start of validity.
        n_points=n_points, limit_source=limit_source, valid_from=_utc_naive(valid_from),
        # Add the end of validity, the locker and the lock time.
        valid_to=_utc_naive(valid_to), locked_by=locked_by, locked_at=_utc_naive(locked_at),
        # Add the constants version and the source query.
        constants_version=constants_version, source_query_id=source_query_id,
        # Add the baseline times and the insert option.
        baseline_from=_utc_naive(baseline_from), baseline_to=_utc_naive(baseline_to), only_if_none_open=only_if_none_open,
    )
    # Run the insert on a worker thread and return the result.
    return await run_in_threadpool(_insert_limits, params)


# Set the number of signals inserted in one statement.
_SIGNAL_CHUNK = 100


# Define a helper that turns missing values into None.
def _norm(v: Any) -> Any:
    # Return None for a missing value, otherwise the value.
    return None if v is None or (not isinstance(v, str) and pd.isna(v)) else v


# Define a helper that builds the key of a signal.
def _signal_key(point_id: Any, rule_code: Any, side: Any) -> tuple:
    # Return the point id, the rule code and the side.
    return (int(point_id), _norm(rule_code), _norm(side))


# List the life-cycle columns kept when signals are replaced.
_KEPT_ON_REPLACE = ("ACKNOWLEDGED_BY", "ACKNOWLEDGED_AT", "ACKNOWLEDGE_NOTE", "STATUS", "CAUSE_CODE", "ACTION_TEXT", "VERIFICATION", "CLOSED_BY", "CLOSED_AT")


# Define a function that works out which signals a replace would leave.
def signals_after_window_replace(stored: Sequence[dict[str, Any]], records: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    # Describe the function.
    """What a window replace by _insert_signals(window=...) WOULD leave in the window, worked out in memory; nothing is read or written.
    `stored` are the chart's stored signals whose point lies in the window, `records` the new evaluation. Same rule as the SQL: one row per new
    (POINT_ID, RULE_CODE, SIDE); the life-cycle fields survive when an old row of that key was acknowledged or had a STATUS; old keys that are not
    detected again are gone. SIGNAL_ID is the stored id of the key, or None for a signal that has never been stored.
    Keep this in step with _insert_signals (tests/test_stability_read_only.py compares the two)."""
    # Start an empty dictionary of old ids.
    old_ids: dict[tuple, Any] = {}
    # Start an empty dictionary of kept life-cycle values.
    kept: dict[tuple, dict[str, Any]] = {}
    # Loop over the stored signals.
    for r in stored:
        # Build the key of the signal.
        key = _signal_key(r["POINT_ID"], r["RULE_CODE"], r["SIDE"])
        # Remember the stored id of the key.
        old_ids.setdefault(key, r["SIGNAL_ID"])
        # Check whether the signal was acknowledged or has a status.
        if _norm(r["ACKNOWLEDGED_BY"]) is not None or _norm(r["STATUS"]) is not None:
            # If so, keep its life-cycle values.
            kept[key] = {c: _norm(r[c]) for c in _KEPT_ON_REPLACE}
    # Start an empty dictionary of the new signals.
    out: dict[tuple, dict[str, Any]] = {}
    # Loop over the new evaluation.
    for r in records:
        # Build the key of the signal.
        key = _signal_key(r["point_id"], r["rule_code"], r["side"])
        # Check whether the key is new.
        if key not in out:
            # If so, add it with its old id and its point, rule and side.
            out[key] = {"SIGNAL_ID": old_ids.get(key), "POINT_ID": key[0], "RULE_CODE": key[1], "SIDE": key[2],
                        # Add the kept life-cycle values, or empty ones.
                        **kept.get(key, dict.fromkeys(_KEPT_ON_REPLACE))}
    # Return the new signals as a list.
    return list(out.values())


# Define a function that stores signals.
def _insert_signals(chart_id: Any, rows: list[dict[str, Any]], window: tuple[Any, Any, Any] | None) -> SignalsWriteResult:
    # de-duplicate the incoming rows on the key (first one wins)
    # Start an empty dictionary of unique incoming signals.
    seen: dict[tuple, dict[str, Any]] = {}
    # Loop over the incoming rows.
    for r in rows:
        # Keep the first row for each key.
        seen.setdefault(_signal_key(r["point_id"], r["rule_code"], r["side"]), r)
    # Turn them into a list.
    incoming = list(seen.items())

    # Define the work to run inside a transaction.
    def work(cur):
        # Copy the incoming list.
        inc = list(incoming)
        # Start with no query id.
        qid = None
        # Start with no deleted signals.
        deleted = 0
        # Start with an empty set of existing keys.
        existing: set[tuple] = set()
        # Check whether a window was given.
        if window is not None:
            # If so, read the parameter and the times.
            param_id, t_from, t_to = window
            # Read the signals in that window, keeping their life-cycle data.
            cur.execute(                                   # acknowledgements survive the re-evaluation of the window
                # Select the signal columns.
                "SELECT POINT_ID, RULE_CODE, SIDE, ACKNOWLEDGED_BY, ACKNOWLEDGED_AT, ACKNOWLEDGE_NOTE, STATUS, CAUSE_CODE, ACTION_TEXT, VERIFICATION, CLOSED_BY, CLOSED_AT, DETECTED_AT "
                # From the signal table for the chart, where the point is in a list.
                "FROM CTRL_SIGNAL WHERE CHART_ID = %(chart_id)s AND POINT_ID IN ("
                # The list is the measurements of the parameter.
                "SELECT MEASUREMENT_ID FROM V_MEASUREMENT WHERE PARAM_ID = %(param_id)s "
                # Limited to the time window.
                "AND MEASURED_AT >= %(t_from)s AND MEASURED_AT < %(t_to)s)",
                # Pass the values.
                {"chart_id": chart_id, "param_id": param_id, "t_from": _utc_naive(t_from), "t_to": _utc_naive(t_to)},
            )
            # Read the old signals.
            old = [tuple(r) for r in cur.fetchall()]
            # Remember when each old signal was first detected.
            first_seen = {_signal_key(r[0], r[1], r[2]): r[12] for r in old if len(r) > 12 and r[12] is not None}         # a re-evaluation keeps when a signal was first detected
            # Remember the acknowledged or in-progress signals.
            acks = [r[:12] for r in old if r[3] is not None or r[6] is not None]
            # Turn the incoming signals into a dictionary.
            rows_by_key = dict(inc)
            # Loop over the first-detected times.
            for k, at in first_seen.items():
                # Check whether the signal comes in again.
                if k in rows_by_key:
                    # If so, keep its old detection time.
                    rows_by_key[k] = {**rows_by_key[k], "detected_at": at}
            # Turn the dictionary back into a list.
            inc = list(rows_by_key.items())
            # Delete the old signals in the window.
            cur.execute(
                # Delete from the signal table for the chart, where the point is in a list.
                "DELETE FROM CTRL_SIGNAL WHERE CHART_ID = %(chart_id)s AND POINT_ID IN ("
                # The list is the measurements of the parameter.
                "SELECT MEASUREMENT_ID FROM V_MEASUREMENT WHERE PARAM_ID = %(param_id)s "
                # Limited to the time window.
                "AND MEASURED_AT >= %(t_from)s AND MEASURED_AT < %(t_to)s)",
                # Pass the values.
                {"chart_id": chart_id, "param_id": param_id, "t_from": _utc_naive(t_from), "t_to": _utc_naive(t_to)},
            )
            # Count the deleted signals.
            deleted = cur.rowcount or 0
            # Remember the query id.
            qid = cur.sfqid
        # Otherwise, check whether there are incoming signals.
        elif inc:
            # Collect their point ids.
            ids = [k[0] for k, _ in inc]
            # Read the existing signals in that range.
            cur.execute(
                # Select the point, rule and side from the signal table for the chart.
                "SELECT POINT_ID, RULE_CODE, SIDE FROM CTRL_SIGNAL WHERE CHART_ID = %(chart_id)s "
                # Limit it to the point id range.
                "AND POINT_ID >= %(lo)s AND POINT_ID <= %(hi)s",
                # Pass the values.
                {"chart_id": chart_id, "lo": min(ids), "hi": max(ids)},
            )
            # Read the rows into a table.
            frame = cur.fetch_pandas_all()
            # Remember the query id.
            qid = cur.sfqid
            # Collect the keys of the existing signals.
            existing = {_signal_key(a, b, c) for a, b, c in frame[["POINT_ID", "RULE_CODE", "SIDE"]].itertuples(index=False)}
        # Keep the signals that do not exist yet.
        todo = [r for k, r in inc if k not in existing]
        # Loop over them in chunks.
        for i in range(0, len(todo), _SIGNAL_CHUNK):
            # Take one chunk.
            chunk = todo[i : i + _SIGNAL_CHUNK]
            # Start the list of select statements and the values.
            selects, params = [], {"chart_id": chart_id}
            # Loop over the signals in the chunk.
            for j, r in enumerate(chunk):
                # Add a select statement.
                selects.append(
                    # Fill the chart, point, rule, side and severity.
                    f"SELECT %(chart_id)s, %(point_id{j})s, %(rule_code{j})s, %(side{j})s, %(severity{j})s, "
                    # Fill the pattern, the limit and the detection time.
                    f"PARSE_JSON(%(pattern{j})s), %(limit_id{j})s, %(detected_at{j})s"
                )
                # Add the values of this signal.
                params.update({
                    # Add the point, rule and side.
                    f"point_id{j}": int(r["point_id"]), f"rule_code{j}": r["rule_code"], f"side{j}": r["side"],
                    # Add the severity.
                    f"severity{j}": r["severity"],
                    # Add the pattern of points as JSON.
                    f"pattern{j}": json.dumps([int(x) for x in (r.get("pattern_point_ids") or [])]),
                    # Add the limit id and the detection time.
                    f"limit_id{j}": r["limit_id"], f"detected_at{j}": _utc_naive(r["detected_at"]),
                })
            # Insert the chunk of signals.
            cur.execute(
                # Name the table and the columns to fill.
                "INSERT INTO CTRL_SIGNAL (CHART_ID, POINT_ID, RULE_CODE, SIDE, SEVERITY, PATTERN_POINT_IDS, "
                # Fill them with the selects joined together.
                "LIMIT_ID, DETECTED_AT) " + " UNION ALL ".join(selects),
                # Pass the values.
                params,
            )
            # Remember the query id.
            qid = cur.sfqid
        # Check whether a window was given.
        if window is not None:
            # If so, loop over the saved life-cycle data.
            for pid, code, side, by, at, note, st, cause, act, ver, cby, cat in acks:
                # Put the life-cycle data back on the new signals.
                cur.execute(
                    # Set who acknowledged it, when, the note, the status and the cause.
                    "UPDATE CTRL_SIGNAL SET ACKNOWLEDGED_BY = %(by)s, ACKNOWLEDGED_AT = %(at)s, ACKNOWLEDGE_NOTE = %(note)s, STATUS = %(st)s, CAUSE_CODE = %(cause)s, "
                    # Set the action, the verification and who closed it and when.
                    "ACTION_TEXT = %(act)s, VERIFICATION = %(ver)s, CLOSED_BY = %(cby)s, CLOSED_AT = %(cat)s "
                    # Match the signal by chart, point, rule and side.
                    "WHERE CHART_ID = %(chart_id)s AND POINT_ID = %(pid)s AND EQUAL_NULL(RULE_CODE, %(code)s) AND EQUAL_NULL(SIDE, %(side)s)",
                    # Pass the values.
                    {"chart_id": chart_id, "pid": int(pid), "code": code, "side": side, "by": by, "at": at, "note": note, "st": st, "cause": cause, "act": act, "ver": ver,
                     # Pass the closing values.
                     "cby": cby, "cat": cat})
        # Build the result with the counts.
        res = SignalsWriteResult(len(todo), deleted, len(inc) - len(todo), qid or "")
        # Return the result with its query id.
        return res, res.query_id

    # Run the work in a transaction and return the result.
    return _run_transaction(work)[0]


# Define an async function that stores signals.
async def insert_signals(
    # Take the chart id.
    chart_id: int,
    # Take the rows.
    rows: Sequence[dict[str, Any]],
    # Take the optional window.
    window: tuple[Any, datetime, datetime] | None = None,
# Say that the function returns a signals result.
) -> SignalsWriteResult:
    # Describe the rows and the two modes.
    """Rows are dicts with point_id, rule_code, side, severity, pattern_point_ids, limit_id, detected_at.
    Key = (CHART_ID, POINT_ID, RULE_CODE, SIDE).
    - window=None: read the chart's existing keys over the rows' POINT_ID range and insert only missing ones
      (POINT_ID is a hash, so the range is just a cheap superset filter).
    - window=(param_id, from_ts, to_ts): DELETE the chart's signals whose point lies in that parameter's
      time window [from_ts, to_ts), then INSERT all rows - same transaction. The caller guarantees that
      the rows belong to the window.
    """
    # Run the work on a worker thread and return the result.
    return await run_in_threadpool(_insert_signals, chart_id, list(rows), window)


# Define an async function that fetches stored signals in a time window.
async def fetch_signals(
    # Take the chart, the parameter, the times and an optional rule code.
    chart_id: Any, param_id: Any, from_ts: datetime, to_ts: datetime, rule_code: str | None = None
# Say that the function returns a table result.
) -> FrameResult:
    # Describe the window and the order.
    """Stored signals whose point lies in [from_ts, to_ts); ORDER BY point time, point, rule, side."""
    # Prepare the values for the query.
    params: dict[str, Any] = {"chart_id": chart_id, "param_id": param_id,
                              # Add the start and end times as plain UTC times.
                              "t_from": _utc_naive(from_ts), "t_to": _utc_naive(to_ts)}
    # Start building the query text.
    sql = (
        # Select the signal columns and the time of the point.
        "SELECT s.SIGNAL_ID, s.POINT_ID, m.MEASURED_AT, s.RULE_CODE, s.SIDE, s.SEVERITY, s.PATTERN_POINT_IDS, "
        # Select the life-cycle columns of the signal, joined to the measurements.
        "s.LIMIT_ID, s.DETECTED_AT, s.ACKNOWLEDGED_BY, s.ACKNOWLEDGED_AT, s.ACKNOWLEDGE_NOTE, s.STATUS, s.CAUSE_CODE, s.ACTION_TEXT, s.VERIFICATION, s.CLOSED_BY, s.CLOSED_AT FROM CTRL_SIGNAL s JOIN V_MEASUREMENT m ON m.MEASUREMENT_ID = s.POINT_ID "
        # Filter on the chart and the parameter.
        "WHERE s.CHART_ID = %(chart_id)s AND m.PARAM_ID = %(param_id)s "
        # Filter on the time window.
        "AND m.MEASURED_AT >= %(t_from)s AND m.MEASURED_AT < %(t_to)s"
    )
    # Check whether a rule code was given.
    if rule_code is not None:
        # If so, add a filter on that rule.
        sql += " AND s.RULE_CODE = %(rule_code)s"
        # Add its value.
        params["rule_code"] = rule_code
    # Order the signals by time, point, rule and side.
    sql += " ORDER BY m.MEASURED_AT, s.POINT_ID, s.RULE_CODE, s.SIDE"
    # Run the query and return the result.
    return await fetch_frame(sql, params)


# Define an async function that fetches one signal of a chart.
async def fetch_signal(chart_id: Any, signal_id: Any) -> DictResult:
    # Describe the function.
    """One stored signal of a chart (row None if it does not exist)."""
    # Fetch one row.
    return await _fetch_row(
        # Select the signal columns.
        "SELECT SIGNAL_ID, CHART_ID, POINT_ID, RULE_CODE, SIDE, SEVERITY, ACKNOWLEDGED_BY, ACKNOWLEDGED_AT, ACKNOWLEDGE_NOTE "
        # Filter on the chart and the signal id.
        "FROM CTRL_SIGNAL WHERE CHART_ID = %(chart_id)s AND SIGNAL_ID = %(signal_id)s",
        # Pass the chart id and the signal id.
        {"chart_id": chart_id, "signal_id": signal_id})


# Define a function that records who acknowledged a signal.
def _acknowledge_signal(chart_id: Any, signal_id: Any, user: str, note: str | None, at: datetime) -> DictResult:
    # Define the work to run inside a transaction.
    def work(cur):
        # Run an UPDATE on the signal table.
        cur.execute(
            # Set who acknowledged it, when, the note and the status.
            "UPDATE CTRL_SIGNAL SET ACKNOWLEDGED_BY = %(u)s, ACKNOWLEDGED_AT = %(at)s, ACKNOWLEDGE_NOTE = %(n)s, STATUS = COALESCE(STATUS, 'acknowledged') "
            # Only update the signal if nobody has acknowledged it yet.
            "WHERE CHART_ID = %(c)s AND SIGNAL_ID = %(s)s AND ACKNOWLEDGED_BY IS NULL",
            # Pass the values.
            {"u": user, "at": _utc_naive(at), "n": note, "c": chart_id, "s": signal_id})
        # Remember the query id.
        qid = cur.sfqid
        # Return how many rows were updated.
        return DictResult({"updated": cur.rowcount or 0}, qid), qid
    # Run the work in a transaction and return the result.
    return _run_transaction(work)[0]


# Define an async function that acknowledges a signal.
async def acknowledge_signal(chart_id: Any, signal_id: Any, user: str, note: str | None, at: datetime) -> DictResult:
    # Describe that only an unacknowledged signal is updated.
    """Record who acknowledged a signal and when; only an unacknowledged signal is updated (row {'updated': 0|1})."""
    # Run it on a worker thread and return the result.
    return await run_in_threadpool(_acknowledge_signal, chart_id, signal_id, user, note, at)


# Define a function that writes one audit log row.
def _insert_audit(p: dict[str, Any]) -> DictResult:
    # Define the work to run inside a transaction.
    def work(cur):
        # Run an INSERT on the audit log table.
        cur.execute(
            # Name the columns to fill.
            "INSERT INTO AUDIT_LOG (EVENT_AT, ACTOR, ACTOR_ROLE, ACTION, ENTITY_TYPE, ENTITY_ID, DETAILS, QUERY_ID) "
            # Fill them with the values, turning the details into JSON.
            "SELECT %(event_at)s, %(actor)s, %(role)s, %(action)s, %(entity_type)s, %(entity_id)s, PARSE_JSON(%(details)s), %(query_id)s", p)
        # Remember the query id.
        qid = cur.sfqid
        # Return that the audit row was written.
        return DictResult({"audited": True}, qid), qid
    # Run the work in a transaction and return the result.
    return _run_transaction(work)[0]


# Define an async function that writes an audit log row.
async def insert_audit(*, actor: str | None, role: str | None, action: str, entity_type: str, entity_id: Any,
                       # Take the details and the query id as optional values.
                       details: dict[str, Any] | None = None, query_id: str | None = None) -> DictResult:
    # Describe what an audit row records.
    """Append one AUDIT_LOG row (who, role, what, on which entity, with which facts, and the query id of the write it describes)."""
    # Collect the values, with the current time.
    params = dict(event_at=_utc_naive(datetime.now(timezone.utc)), actor=actor, role=role, action=action, entity_type=entity_type,
                  # Add the entity id as text and the details as JSON.
                  entity_id=None if entity_id is None else str(entity_id), details=json.dumps(details or {}, default=str), query_id=query_id)
    # Run the insert on a worker thread and return the result.
    return await run_in_threadpool(_insert_audit, params)


# Define an async function that fetches the rules of a chart.
async def fetch_chart_rules(chart_id: Any) -> FrameResult:
    # Describe the function.
    """CTRL_CHART_RULE rows of a chart (used for rule_set 'CUSTOM')."""
    # Read the preview chart.
    preview = _preview_chart.get()
    # Check whether this is the preview chart.
    if preview is not None and chart_id == PREVIEW_CHART_ID:         # the temporary chart of a preview has only the rules the request gave it
        # If so, return its rules as a table.
        return FrameResult(pd.DataFrame(preview.get("RULES") or [], columns=["RULE_CODE", "ENABLED", "PARAMS"]), "preview")
    # Otherwise, run a query.
    return await fetch_frame(
        # Select the rule columns for the chart, ordered by rule.
        "SELECT RULE_CODE, ENABLED, PARAMS FROM CTRL_CHART_RULE WHERE CHART_ID = %(chart_id)s ORDER BY RULE_CODE",
        # Pass the chart id.
        {"chart_id": chart_id},
    )


# Make the next class a simple frozen data holder.
@dataclass(frozen=True)
# Define the result of storing a chart.
class InsertChartResult:
    # Store the new chart id.
    chart_id: int
    # Store the query id.
    query_id: str


# Define a function that stores a chart.
def _insert_chart(p: dict[str, Any]) -> InsertChartResult:
    # Define the work to run inside a transaction.
    def work(cur):
        # Run an INSERT on the chart table.
        cur.execute(
            # Name the first columns to fill.
            "INSERT INTO CTRL_CHART_CONFIG (PARAM_ID, CHART_TYPE, SUBGROUP_MODE, SUBGROUP_SIZE, SUBGROUP_SECONDS, "
            # Name the other columns and start the values.
            "RULE_SET, BASELINE_FROM, BASELINE_TO, LAMBDA, EWMA_L, CUSUM_K, CUSUM_H, MACHINE_ID, PRODUCT_ID) VALUES (%(param_id)s, "
            # Fill the type, mode, size and seconds.
            "%(chart_type)s, %(subgroup_mode)s, %(subgroup_size)s, %(subgroup_seconds)s, %(rule_set)s, "
            # Fill the baseline, the chart settings, the machine and the product.
            "%(baseline_from)s, %(baseline_to)s, %(lambda_)s, %(ewma_l)s, %(cusum_k)s, %(cusum_h)s, %(machine_id)s, %(product_id)s)",
            # Pass the values.
            p,
        )
        # Remember the query id.
        qid = cur.sfqid
        # Read the new chart id back in the same transaction.
        cur.execute(
            # Select the id of a chart with the same parameter and type.
            "SELECT CHART_ID FROM CTRL_CHART_CONFIG WHERE PARAM_ID = %(param_id)s AND CHART_TYPE = %(chart_type)s "
            # Match the rule set and the subgroup mode.
            "AND RULE_SET = %(rule_set)s AND EQUAL_NULL(SUBGROUP_MODE, %(subgroup_mode)s) "
            # Match the subgroup size and seconds.
            "AND EQUAL_NULL(SUBGROUP_SIZE, %(subgroup_size)s) AND EQUAL_NULL(SUBGROUP_SECONDS, %(subgroup_seconds)s) "
            # Match the baseline times.
            "AND EQUAL_NULL(BASELINE_FROM, %(baseline_from)s) AND EQUAL_NULL(BASELINE_TO, %(baseline_to)s) "
            # Take the newest match.
            "ORDER BY CHART_ID DESC LIMIT 1",
            # Pass the values.
            p,
        )
        # Return the new chart id with the query id.
        return InsertChartResult(int(cur.fetchone()[0]), qid), qid

    # Run the work in a transaction and return the result.
    return _run_transaction(work)[0]


# Define an async function that stores a chart.
async def insert_chart(
    # Take the parameter, the type, the subgroup settings and the rule set.
    *, param_id: int, chart_type: str, subgroup_mode: str, subgroup_size: int | None,
    # Take the subgroup seconds, the rule set and the baseline start.
    subgroup_seconds: int | None, rule_set: str, baseline_from: datetime | None,
    # Take the baseline end and the chart settings.
    baseline_to: datetime | None, lambda_: float | None, ewma_l: float | None,
    # Take the other settings and the optional machine and product.
    cusum_k: float | None, cusum_h: float | None, machine_id: str | None = None, product_id: str | None = None,
# Say that the function returns a chart result.
) -> InsertChartResult:
    # Collect the values.
    params = dict(
        # Add the parameter, type, mode and size.
        param_id=param_id, chart_type=chart_type, subgroup_mode=subgroup_mode, subgroup_size=subgroup_size,
        # Add the seconds, the rule set and the baseline start.
        subgroup_seconds=subgroup_seconds, rule_set=rule_set, baseline_from=_utc_naive(baseline_from),
        # Add the baseline end and the chart settings.
        baseline_to=_utc_naive(baseline_to), lambda_=lambda_, ewma_l=ewma_l, cusum_k=cusum_k, cusum_h=cusum_h,
        # Add the machine and the product.
        machine_id=machine_id, product_id=product_id,
    )
    # Run the insert on a worker thread and return the result.
    return await run_in_threadpool(_insert_chart, params)


# ---- CSV upload -----------------------------------------------------------------------------

# Make the next class a simple frozen data holder.
@dataclass(frozen=True)
# Define the result of uploading readings.
class UploadResult:
    # Store how many rows were loaded.
    rows_loaded: int
    # Store the parameters that were found or made.
    parameters: list[dict[str, Any]]   # [{param_id, machine_id, tag}]
    # Store the first time in the file.
    first_ts: datetime
    # Store the last time in the file.
    last_ts: datetime
    # Store the query id.
    query_id: str


# Set the number of rows inserted in one statement.
_UPLOAD_CHUNK = 5000


# Define a function that uploads readings in one transaction.
def _upload_readings(rows: list[dict[str, Any]], pairs: list[tuple[str, str]], replace: bool,
                     # Take the times, the specification limits and whether lot ids are included.
                     first_ts: datetime, last_ts: datetime, limits: dict[tuple[str, str], tuple] | None = None, with_lot: bool = False) -> UploadResult:
    # Use an empty dictionary of limits if none were given.
    limits = limits or {}

    # Define the work to run inside a transaction.
    def work(cur):
        # Start an empty list of pairs that already have readings.
        existing = []
        # Loop over each machine and tag pair.
        for m, t in pairs:
            # Count the uploaded readings of the pair.
            cur.execute("SELECT COUNT(*) FROM UPLOADED_READINGS WHERE MACHINE_ID = %(m)s AND TAG = %(t)s",
                        # Pass the machine and the tag.
                        {"m": m, "t": t})
            # Check whether there are any.
            if cur.fetchone()[0]:
                # If so, remember the pair.
                existing.append((m, t))
        # Check whether some exist and replacing was not asked for.
        if existing and not replace:
            # If so, stop with a "data exists" error.
            raise DataExists(existing)
        # Loop over the pairs that exist.
        for m, t in existing:
            # Delete their old uploaded readings.
            cur.execute("DELETE FROM UPLOADED_READINGS WHERE MACHINE_ID = %(m)s AND TAG = %(t)s", {"m": m, "t": t})
        # Start an empty set of newly added parameters.
        added = set()
        # Loop over each pair.
        for m, t in pairs:
            # Count the parameters with this machine and tag.
            cur.execute("SELECT COUNT(*) FROM DIM_PARAMETER WHERE MACHINE_ID = %(m)s AND TAG = %(t)s",
                        # Pass the machine and the tag.
                        {"m": m, "t": t})
            # Read the specification limits given for the pair.
            lsl, usl, target = limits.get((m, t), (None, None, None))
            # Check whether the parameter does not exist yet.
            if not cur.fetchone()[0]:
                # Check whether no limits were given.
                if lsl is None and usl is None and target is None:
                    # If so, insert the parameter with just the machine and the tag.
                    cur.execute("INSERT INTO DIM_PARAMETER (MACHINE_ID, TAG) VALUES (%(m)s, %(t)s)", {"m": m, "t": t})
                # Otherwise.
                else:                                   # a new measurement is saved with the specification limits the file gives
                    # Insert the parameter with the specification limits from the file.
                    cur.execute("INSERT INTO DIM_PARAMETER (MACHINE_ID, TAG, LSL, USL, TARGET) VALUES (%(m)s, %(t)s, %(lsl)s, %(usl)s, %(tg)s)",
                                # Pass the machine, the tag and the limits.
                                {"m": m, "t": t, "lsl": lsl, "usl": usl, "tg": target})
                # Remember that this parameter is new.
                added.add((m, t))
            # Otherwise, check whether limits were given for an existing parameter.
            elif lsl is not None or usl is not None or target is not None:     # limits of a measurement that exists are changed only by Save limits
                # If so, read the stored limits.
                cur.execute("SELECT LSL, USL, TARGET FROM DIM_PARAMETER WHERE MACHINE_ID = %(m)s AND TAG = %(t)s ORDER BY PARAM_ID LIMIT 1", {"m": m, "t": t})
                # Take the row.
                stored = cur.fetchone()
                # Define a small function that compares two limits, treating none as equal to none.
                same = lambda a, b: (a is None and b is None) or (a is not None and b is not None and float(a) == float(b))      # noqa: E731
                # Check whether the limits differ from the stored ones.
                if not all(same(a, b) for a, b in zip((lsl, usl, target), stored)):
                    # If so, stop with an error, because limits are only changed with Save limits.
                    raise PreconditionFailed("LIMITS_DIFFER", f"{m} / {t} exists already with other specification limits ({stored[0]}, {stored[1]}, target {stored[2]}). "
                                             # Add the advice and the message that nothing was saved.
                                             "Nothing was saved. Change limits only with Save limits on Statistics, or leave the limit columns empty.")
        # Start with no query id.
        qid = None
        # Loop over the rows in chunks.
        for i in range(0, len(rows), _UPLOAD_CHUNK):
            # Check whether lot ids are included.
            if with_lot:
                # If so, insert a chunk of readings with the lot id.
                cur.executemany("INSERT INTO UPLOADED_READINGS (MACHINE_ID, TAG, TS, VALUE, QUALITY, PRODUCT_ID, LOT_ID) "
                                # Fill the values and pass the chunk.
                                "VALUES (%(m)s, %(t)s, %(ts)s, %(v)s, %(q)s, %(p)s, %(l)s)", rows[i:i + _UPLOAD_CHUNK])
            # Otherwise.
            else:
                # Insert a chunk of readings without the lot id.
                cur.executemany(
                    # Name the table and the columns to fill.
                    "INSERT INTO UPLOADED_READINGS (MACHINE_ID, TAG, TS, VALUE, QUALITY, PRODUCT_ID) "
                    # Fill the values and pass the chunk.
                    "VALUES (%(m)s, %(t)s, %(ts)s, %(v)s, %(q)s, %(p)s)", rows[i:i + _UPLOAD_CHUNK])
            # Remember the query id.
            qid = cur.sfqid
        # Start an empty list of parameters.
        params = []
        # Loop over each pair.
        for m, t in pairs:
            # Read the parameter id.
            cur.execute("SELECT PARAM_ID FROM DIM_PARAMETER WHERE MACHINE_ID = %(m)s AND TAG = %(t)s "
                        # Pass the machine and the tag.
                        "ORDER BY PARAM_ID LIMIT 1", {"m": m, "t": t})
            # Add the parameter to the list.
            params.append({"param_id": int(cur.fetchone()[0]), "machine_id": m, "tag": t})
        # Snowflake numbers PARAM_ID itself and does not enforce that it is unique. A new parameter whose number is already in use would share that
        # parameter's readings, so the whole file is rolled back.
        # Loop over the parameters.
        for p in params:
            # Check whether the parameter is new.
            if (p["machine_id"], p["tag"]) in added:
                # If so, count the parameters that share its id.
                cur.execute("SELECT COUNT(*) FROM DIM_PARAMETER WHERE PARAM_ID = %(id)s", {"id": p["param_id"]})
                # Check whether more than one has it.
                if cur.fetchone()[0] > 1:
                    # If so, stop and undo, because the id is already in use.
                    raise PreconditionFailed("PARAM_ID_IN_USE", f"The database gave the new parameter {p['machine_id']} / {p['tag']} the ID {p['param_id']}, which is already "
                                             # Add advice and details to the error.
                                             "in use. Nothing was saved. Ask your database administrator to correct the parameter numbering.", param_id=p["param_id"])
        # Remember the query id.
        qid = cur.sfqid
        # Return the result with the counts and times.
        return UploadResult(len(rows), params, first_ts, last_ts, qid), qid

    # Run the work in a transaction and return the result.
    return _run_transaction(work)[0]


# Define an async function that uploads readings from a table.
async def upload_readings(frame: pd.DataFrame, replace: bool = False) -> UploadResult:
    # Describe the function.
    """Insert parsed CSV rows (columns MACHINE_ID, TAG, TS, VALUE, QUALITY) into UPLOADED_READINGS and register
    every new (MACHINE_ID, TAG) in DIM_PARAMETER, in ONE transaction. A (MACHINE_ID, TAG) that already has uploaded
    rows raises DataExists unless replace=True (its old uploaded rows are then deleted first)."""
    # Collect the distinct machine and tag pairs.
    pairs = list(frame[["MACHINE_ID", "TAG"]].drop_duplicates().itertuples(index=False, name=None))
    # Take the product ids, or empty values if there are none.
    products = frame["PRODUCT_ID"].tolist() if "PRODUCT_ID" in frame.columns else [None] * len(frame)
    # Work out whether lot ids are present.
    with_lot = "LOT_ID" in frame.columns
    # Take the lot ids, or empty values if there are none.
    lots = frame["LOT_ID"].tolist() if with_lot else [None] * len(frame)
    # Define a small function that cleans a value into text or none.
    clean = lambda v: None if v is None or (not isinstance(v, str) and pd.isna(v)) else str(v)       # noqa: E731
    # Build one dictionary per row.
    rows = [{"m": r.MACHINE_ID, "t": r.TAG, "ts": r.TS.to_pydatetime(),
             # Add the value, the quality, the product and the lot.
             "v": None if pd.isna(r.VALUE) else float(r.VALUE), "q": int(r.QUALITY), "p": clean(p), **({"l": clean(lot)} if with_lot else {})}
            # Loop over the rows with their products and lots.
            for r, p, lot in zip(frame.itertuples(index=False), products, lots)]
    # Start an empty dictionary of limits.
    limits = {}
    # Check whether the file has limit columns.
    if any(c in frame.columns for c in ("LSL", "USL", "TARGET")):
        # If so, loop over each machine and tag group.
        for (m, t), group in frame.groupby(["MACHINE_ID", "TAG"], sort=False):
            # Define a small function that picks the first value of a column.
            pick = lambda c: None if c not in group.columns or group[c].dropna().empty else float(group[c].dropna().iloc[0])      # noqa: E731
            # Store the limits of the pair.
            limits[(m, t)] = (pick("LSL"), pick("USL"), pick("TARGET"))
    # Run the upload on a worker thread.
    return await run_in_threadpool(_upload_readings, rows, pairs, replace,
                                   # Pass the first and last times, the limits and the lot flag.
                                   frame["TS"].min().to_pydatetime(), frame["TS"].max().to_pydatetime(), limits, with_lot)


# Define a helper that builds the work of an inspection upload.
def _inspections_work(rows: list[dict[str, Any]], pairs: list[tuple[str, str]], first_ts: datetime, last_ts: datetime):
    # Define the work to run inside a transaction.
    def work(cur):
        # Start an empty list of pairs that already have inspections.
        existing = []
        # Loop over each machine and tag pair.
        for m, t in pairs:
            # Count the inspections of the pair.
            cur.execute("SELECT COUNT(*) FROM INSPECTIONS WHERE MACHINE_ID = %(m)s AND TAG = %(t)s", {"m": m, "t": t})
            # Check whether there are any.
            if cur.fetchone()[0]:
                # If so, remember the pair.
                existing.append((m, t))
        # Check whether some exist.
        if existing:                                   # inspection records are never replaced or deleted from here
            # If so, stop, because inspection records are never replaced.
            raise DataExists(existing)
        # Start an empty set of newly added parameters.
        added = set()
        # Loop over each pair.
        for m, t in pairs:
            # Count the parameters with this machine and tag.
            cur.execute("SELECT COUNT(*) FROM DIM_PARAMETER WHERE MACHINE_ID = %(m)s AND TAG = %(t)s", {"m": m, "t": t})
            # Check whether the parameter does not exist yet.
            if not cur.fetchone()[0]:
                # If so, insert it.
                cur.execute("INSERT INTO DIM_PARAMETER (MACHINE_ID, TAG) VALUES (%(m)s, %(t)s)", {"m": m, "t": t})
                # Remember that this parameter is new.
                added.add((m, t))
        # Loop over the rows in chunks.
        for i in range(0, len(rows), _UPLOAD_CHUNK):
            # Insert a chunk of inspections.
            cur.executemany(
                # Name the table and the columns to fill.
                "INSERT INTO INSPECTIONS (MACHINE_ID, TAG, TS, SAMPLE_SIZE, DEFECTIVES, DEFECTS, OPPORTUNITIES) "
                # Fill the values and pass the chunk.
                "VALUES (%(m)s, %(t)s, %(ts)s, %(n)s, %(d)s, %(f)s, %(o)s)", rows[i:i + _UPLOAD_CHUNK])
        # Start an empty list of parameters.
        params = []
        # Loop over each pair.
        for m, t in pairs:
            # Read the parameter id.
            cur.execute("SELECT PARAM_ID FROM DIM_PARAMETER WHERE MACHINE_ID = %(m)s AND TAG = %(t)s ORDER BY PARAM_ID LIMIT 1", {"m": m, "t": t})
            # Add the parameter to the list.
            params.append({"param_id": int(cur.fetchone()[0]), "machine_id": m, "tag": t})
        # Loop over the parameters.
        for p in params:                               # the same guard as the readings upload: a new parameter must have a number of its own
            # Check whether the parameter is new.
            if (p["machine_id"], p["tag"]) in added:
                # If so, count the parameters that share its id.
                cur.execute("SELECT COUNT(*) FROM DIM_PARAMETER WHERE PARAM_ID = %(id)s", {"id": p["param_id"]})
                # Check whether more than one has it.
                if cur.fetchone()[0] > 1:
                    # If so, stop and undo, because the id is already in use.
                    raise PreconditionFailed("PARAM_ID_IN_USE", f"The database gave the new parameter {p['machine_id']} / {p['tag']} the ID {p['param_id']}, which is already "
                                             # Add advice and details to the error.
                                             "in use. Nothing was saved. Ask your database administrator to correct the parameter numbering.", param_id=p["param_id"])
        # Remember the query id.
        qid = cur.sfqid
        # Return the result with the counts and times.
        return UploadResult(len(rows), params, first_ts, last_ts, qid), qid

    # Return the work.
    return work


# Define a function that uploads inspections in one transaction.
def _upload_inspections(rows, pairs, first_ts, last_ts) -> UploadResult:
    # Run the work in a transaction and return the result.
    return _run_transaction(_inspections_work(rows, pairs, first_ts, last_ts))[0]


# Define an async function that uploads inspections from a table.
async def upload_inspections(frame: pd.DataFrame) -> UploadResult:
    # Describe the function.
    """Insert parsed inspection counts (MACHINE_ID, TAG, TS, SAMPLE_SIZE, DEFECTIVES, DEFECTS, OPPORTUNITIES) into INSPECTIONS and register every new
    (MACHINE_ID, TAG) in DIM_PARAMETER, in ONE transaction. A (MACHINE_ID, TAG) that already has inspection records raises DataExists: nothing is replaced."""
    # Collect the distinct machine and tag pairs.
    pairs = list(frame[["MACHINE_ID", "TAG"]].drop_duplicates().itertuples(index=False, name=None))
    # Define a small function that turns a value into a whole number or none.
    cell = lambda v: None if pd.isna(v) else int(v)                # noqa: E731
    # Build one dictionary per row with its counts.
    rows = [{"m": r.MACHINE_ID, "t": r.TAG, "ts": r.TS.to_pydatetime(), "n": cell(r.SAMPLE_SIZE), "d": cell(r.DEFECTIVES), "f": cell(r.DEFECTS), "o": cell(r.OPPORTUNITIES)}
            # Loop over the rows.
            for r in frame.itertuples(index=False)]
    # Run the upload on a worker thread with the first and last times.
    return await run_in_threadpool(_upload_inspections, rows, pairs, frame["TS"].min().to_pydatetime(), frame["TS"].max().to_pydatetime())


# Make the next class a simple frozen data holder.
@dataclass(frozen=True)
# Define the result of uploading records such as events or defects.
class RecordsUploadResult:
    # Store how many rows were loaded.
    rows_loaded: int
    # Store the names of the items loaded.
    items: list[str]
    # Store the first time.
    first_ts: datetime
    # Store the last time.
    last_ts: datetime
    # Store the query id.
    query_id: str


# Define a helper that builds the work of an event upload.
def _events_work(rows: list[dict[str, Any]]):
    # Collect the machines in the rows.
    machines = sorted({r["m"] for r in rows})

    # Define the work to run inside a transaction.
    def work(cur):
        # Loop over the rows grouped by machine and event type.
        for (m, t), group in _grouped(rows, ("m", "t")):
            # Find the earliest and latest start in the group.
            lo, hi = min(g["s"] for g in group), max(g["s"] for g in group)
            # Read the start times already stored in that range.
            cur.execute("SELECT STARTED_AT FROM FACT_EVENT WHERE MACHINE_ID = %(m)s AND EVENT_TYPE = %(t)s AND STARTED_AT >= %(lo)s AND STARTED_AT <= %(hi)s",
                        # Pass the values.
                        {"m": m, "t": t, "lo": lo, "hi": hi})
            # Collect the stored start times.
            have = {pd.Timestamp(x[0]) for x in cur.fetchall()}
            # Find the rows that clash with stored ones.
            clash = sorted(str(g["s"]) for g in group if pd.Timestamp(g["s"]) in have)
            # Check whether any clash.
            if clash:                                  # event records are never replaced or deleted from here
                # If so, stop, because event records are never replaced.
                raise PreconditionFailed("DATA_EXISTS", f"Event records already exist for {m} / {t} at {clash[:3]}. Nothing was saved: records are never replaced here.")
        # Start with no query id.
        qid = None
        # Loop over the rows in chunks.
        for i in range(0, len(rows), _UPLOAD_CHUNK):
            # Insert a chunk of events.
            cur.executemany("INSERT INTO FACT_EVENT (MACHINE_ID, EVENT_TYPE, STARTED_AT, ENDED_AT, NOTE) VALUES (%(m)s, %(t)s, %(s)s, %(e)s, %(n)s)", rows[i:i + _UPLOAD_CHUNK])
            # Remember the query id.
            qid = cur.sfqid
        # Loop over the machines.
        for m in machines:                             # the database numbers EVENT_ID itself and does not enforce that it is unique
            # Count duplicate event ids for the machine.
            cur.execute("SELECT COUNT(*) - COUNT(DISTINCT EVENT_ID) FROM FACT_EVENT WHERE MACHINE_ID = %(m)s", {"m": m})
            # Check whether there are any.
            if cur.fetchone()[0] > 0:
                # If so, stop and undo, because the database gave two events the same id.
                raise PreconditionFailed("EVENT_ID_IN_USE", f"The database gave two events of {m} the same ID. Nothing was saved. Ask your database administrator to correct the event numbering.")
        # Remember the query id.
        qid = cur.sfqid
        # Return the result with the counts and times.
        return RecordsUploadResult(len(rows), [f"{m} / {t}" for (m, t), _ in _grouped(rows, ("m", "t"))], min(r["s"] for r in rows), max(r["s"] for r in rows), qid), qid

    # Return the work.
    return work


# Define a function that uploads events in one transaction.
def _upload_events(rows) -> RecordsUploadResult:
    # Run the work in a transaction and return the result.
    return _run_transaction(_events_work(rows))[0]


# Define a helper that groups rows by some keys.
def _grouped(rows: list[dict[str, Any]], keys: tuple[str, ...]):
    # Start an empty dictionary.
    out: dict[tuple, list] = {}
    # Loop over the rows.
    for r in rows:
        # Add the row to the list for its key.
        out.setdefault(tuple(r[k] for k in keys), []).append(r)
    # Return the groups.
    return list(out.items())


# Define an async function that uploads events from a table.
async def upload_events(frame: pd.DataFrame) -> RecordsUploadResult:
    # Describe the function.
    """Insert parsed event records (MACHINE_ID, EVENT_TYPE, STARTED_AT, ENDED_AT, NOTE) into FACT_EVENT in ONE transaction. A record with the same machine,
    event type and start time that exists already refuses the whole file (409 DATA_EXISTS): nothing is replaced."""
    # Build one dictionary per row.
    rows = [{"m": r.MACHINE_ID, "t": r.EVENT_TYPE, "s": r.STARTED_AT.to_pydatetime(), "e": None if pd.isna(r.ENDED_AT) else r.ENDED_AT.to_pydatetime(), "n": r.NOTE}
            # Loop over the rows.
            for r in frame.itertuples(index=False)]
    # Run the upload on a worker thread.
    return await run_in_threadpool(_upload_events, rows)


# Define a helper that builds the work of a defect count upload.
def _defects_work(rows: list[dict[str, Any]]):
    # Collect the distinct machine and tag pairs.
    pairs = sorted({(r["m"], r["t"]) for r in rows})

    # Define the work to run inside a transaction.
    def work(cur):
        # Start an empty dictionary of parameter ids.
        param = {}
        # Loop over each pair.
        for m, t in pairs:
            # Read the parameter id.
            cur.execute("SELECT PARAM_ID FROM DIM_PARAMETER WHERE MACHINE_ID = %(m)s AND TAG = %(t)s ORDER BY PARAM_ID LIMIT 1", {"m": m, "t": t})
            # Take the row.
            found = cur.fetchone()
            # Check whether there is no parameter.
            if not found:
                # If so, stop, because inspection counts must be uploaded first.
                raise PreconditionFailed("INSPECTIONS_REQUIRED", f"{m} / {t} has no inspection counts yet. Upload the inspection counts first, then the defect classes. Nothing was saved.")
            # Remember the parameter id.
            param[(m, t)] = int(found[0])
        # Loop over the rows grouped by machine, tag and defect class.
        for (m, t, c), group in _grouped(rows, ("m", "t", "c")):
            # Read the parameter and the weight of the class.
            p, w = param[(m, t)], group[0]["w"]
            # Read the stored defect class.
            cur.execute("SELECT DEFECT_CLASS_ID, WEIGHT FROM DIM_DEFECT_CLASS WHERE PARAM_ID = %(p)s AND NAME = %(c)s", {"p": p, "c": c})
            # Take the row.
            have = cur.fetchone()
            # Check whether the class does not exist yet.
            if have is None:
                # If so, insert it with its weight.
                cur.execute("INSERT INTO DIM_DEFECT_CLASS (PARAM_ID, NAME, WEIGHT) VALUES (%(p)s, %(c)s, %(w)s)", {"p": p, "c": c, "w": w})
            # Otherwise, check whether the stored weight differs.
            elif float(have[1]) != float(w):
                # If so, stop, because the weight cannot change.
                raise PreconditionFailed("DEFECT_WEIGHT_DIFFERS", f"The class {c} of {m} / {t} is already saved with the weight {have[1]}, not {w}. Nothing was saved.")
        # Loop over the rows.
        for r in rows:
            # Read the parameter of the row.
            p = param[(r["m"], r["t"])]
            # Count the defect counts that already exist.
            cur.execute("SELECT COUNT(*) FROM INSPECTION_DEFECT_COUNT d JOIN V_INSPECTION i ON i.INSPECTION_ID = d.INSPECTION_ID "
                        # Join them to the inspections and the defect classes.
                        "JOIN DIM_DEFECT_CLASS c ON c.DEFECT_CLASS_ID = d.DEFECT_CLASS_ID WHERE i.PARAM_ID = %(p)s AND i.INSPECTED_AT = %(ts)s AND c.NAME = %(c)s",
                        # Pass the values.
                        {"p": p, "ts": r["ts"], "c": r["c"]})
            # Check whether any exist.
            if cur.fetchone()[0]:
                # If so, stop, because counts are never replaced.
                raise PreconditionFailed("DATA_EXISTS", f"Defect counts already exist for {r['m']} / {r['t']} at {r['ts']} ({r['c']}). Nothing was saved: records are never replaced here.")
        # Start with no query id.
        qid = None
        # Loop over the rows.
        for r in rows:
            # Insert the defect count for the matching inspection and class.
            cur.execute("INSERT INTO INSPECTION_DEFECT_COUNT (INSPECTION_ID, DEFECT_CLASS_ID, DEFECT_COUNT) SELECT i.INSPECTION_ID, c.DEFECT_CLASS_ID, %(n)s "
                        # Join the inspections and the defect classes of the parameter.
                        "FROM V_INSPECTION i JOIN DIM_DEFECT_CLASS c ON c.PARAM_ID = i.PARAM_ID AND c.NAME = %(c)s WHERE i.PARAM_ID = %(p)s AND i.INSPECTED_AT = %(ts)s",
                        # Pass the values.
                        {"n": r["n"], "c": r["c"], "p": param[(r["m"], r["t"])], "ts": r["ts"]})
            # Check whether exactly one inspection did not match.
            if cur.rowcount != 1:
                # If so, stop, because exactly one inspection is needed.
                raise PreconditionFailed("INSPECTION_NOT_FOUND", f"There is no inspection of {r['m']} / {r['t']} at {r['ts']} (exactly one is needed). Nothing was saved.")
            # Remember the query id.
            qid = cur.sfqid
        # Loop over the parameters.
        for p in param.values():
            # Count duplicate defect class ids.
            cur.execute("SELECT COUNT(*) - COUNT(DISTINCT DEFECT_CLASS_ID) FROM DIM_DEFECT_CLASS WHERE PARAM_ID = %(p)s", {"p": p})
            # Check whether there are any.
            if cur.fetchone()[0] > 0:
                # If so, stop and undo, because the database gave two classes the same id.
                raise PreconditionFailed("DEFECT_CLASS_ID_IN_USE", "The database gave two defect classes the same ID. Nothing was saved. Ask your database administrator to correct the numbering.")
        # Remember the query id.
        qid = cur.sfqid
        # Return the result with the counts and times.
        return RecordsUploadResult(len(rows), [f"{m} / {t}: {c}" for (m, t, c), _ in _grouped(rows, ("m", "t", "c"))], min(r["ts"] for r in rows), max(r["ts"] for r in rows), qid), qid

    # Return the work.
    return work


# Define a function that uploads defect counts in one transaction.
def _upload_defects(rows) -> RecordsUploadResult:
    # Run the work in a transaction and return the result.
    return _run_transaction(_defects_work(rows))[0]


# Define an async function that uploads defect classes and counts from a table.
async def upload_defects(frame: pd.DataFrame) -> RecordsUploadResult:
    # Describe the function.
    """Save defect classes (new ones with their weight) and the per-class defect counts of inspections that exist already, in ONE transaction. Every count must
    find exactly one inspection (same machine, tag and time); counts that exist already refuse the file (409 DATA_EXISTS): nothing is replaced."""
    # Build one dictionary per row.
    rows = [{"m": r.MACHINE_ID, "t": r.TAG, "c": r.DEFECT_CLASS, "ts": r.TS.to_pydatetime(), "n": int(r.DEFECT_COUNT), "w": float(r.WEIGHT)} for r in frame.itertuples(index=False)]
    # Run the upload on a worker thread.
    return await run_in_threadpool(_upload_defects, rows)


# Define a function that uploads all three kinds of defect records in one transaction.
def _upload_defect_records(inspections, events, defects) -> RecordsUploadResult:
    # Describe the order and the all-or-nothing rule.
    """The defect file: inspections first (they register the parameter and the inspections the defect counts attach to), then events, then defect classes and
    counts, all in ONE transaction: any refusal saves nothing."""
    # Define the work to run inside a transaction.
    def work(cur):
        # Start empty totals and lists.
        items, total, qid, firsts, lasts = [], 0, None, [], []
        # Check whether inspections were given.
        if inspections is not None:
            # If so, run their work.
            res, qid = _inspections_work(*inspections)(cur)
            # Add their names to the items.
            items += [f"inspections of {p['machine_id']} / {p['tag']}" for p in res.parameters]
            # Add their row count to the total.
            total += res.rows_loaded
            # Remember their first and last times.
            firsts.append(res.first_ts); lasts.append(res.last_ts)
        # Loop over the events and the defect counts.
        for label, part in (("events", events), ("defect counts", defects)):
            # Check whether this part was given.
            if part is not None:
                # If so, run its work.
                res, qid = (_events_work if label == "events" else _defects_work)(part)(cur)
                # Add its names to the items.
                items += [f"{label}: {i}" for i in res.items]
                # Add its row count to the total.
                total += res.rows_loaded
                # Remember its first and last times.
                firsts.append(res.first_ts); lasts.append(res.last_ts)
        # Return the combined result.
        return RecordsUploadResult(total, items, min(firsts), max(lasts), qid), qid

    # Run the work in a transaction and return the result.
    return _run_transaction(work)[0]


# Define an async function that uploads the three kinds of defect records.
async def upload_defect_records(inspections: pd.DataFrame | None, events: pd.DataFrame | None, defects: pd.DataFrame | None) -> RecordsUploadResult:
    # Describe the function.
    """Save the three kinds of defect records of one file in ONE transaction (see _upload_defect_records). Each part may be missing."""
    # Define a small function that turns a value into a whole number or none.
    cell = lambda v: None if pd.isna(v) else int(v)                # noqa: E731
    # Start with no parts.
    insp = ev = df = None
    # Check whether inspections were given.
    if inspections is not None:
        # If so, collect the distinct machine and tag pairs.
        pairs = list(inspections[["MACHINE_ID", "TAG"]].drop_duplicates().itertuples(index=False, name=None))
        # Build one dictionary per row.
        rows = [{"m": r.MACHINE_ID, "t": r.TAG, "ts": r.TS.to_pydatetime(), "n": cell(r.SAMPLE_SIZE), "d": cell(r.DEFECTIVES), "f": cell(r.DEFECTS), "o": cell(r.OPPORTUNITIES)}
                # Loop over the rows.
                for r in inspections.itertuples(index=False)]
        # Collect the rows, the pairs and the first and last times.
        insp = (rows, pairs, inspections["TS"].min().to_pydatetime(), inspections["TS"].max().to_pydatetime())
    # Check whether events were given.
    if events is not None:
        # If so, build one dictionary per row.
        ev = [{"m": r.MACHINE_ID, "t": r.EVENT_TYPE, "s": r.STARTED_AT.to_pydatetime(), "e": None if pd.isna(r.ENDED_AT) else r.ENDED_AT.to_pydatetime(), "n": r.NOTE}
              # Loop over the rows.
              for r in events.itertuples(index=False)]
    # Check whether defect counts were given.
    if defects is not None:
        # If so, build one dictionary per row.
        df = [{"m": r.MACHINE_ID, "t": r.TAG, "c": r.DEFECT_CLASS, "ts": r.TS.to_pydatetime(), "n": int(r.DEFECT_COUNT), "w": float(r.WEIGHT)} for r in defects.itertuples(index=False)]
    # Run the upload on a worker thread.
    return await run_in_threadpool(_upload_defect_records, insp, ev, df)


# ---- accounts and logins (APP_USER, APP_SESSION) -------------------------------------------

# Define an async function that fetches an account by email.
async def fetch_account(email: str) -> DictResult:
    # Fetch one row from the user table.
    return await _fetch_row("SELECT EMAIL, FULL_NAME, PASSWORD_HASH FROM APP_USER WHERE EMAIL = %(e)s", {"e": email})


# Define an async function that creates an account.
async def create_account(email: str, name: str, password_hash: str, at: datetime) -> bool:
    # Describe the function and the uniqueness check.
    """Save a new account; False when the email has one already (nothing is changed). Snowflake does not enforce uniqueness, so the count is checked before and after."""
    # Define the work to run inside a transaction.
    def work(cur):
        # Count the accounts with this email.
        cur.execute("SELECT COUNT(*) FROM APP_USER WHERE EMAIL = %(e)s", {"e": email})
        # Check whether there is one already.
        if cur.fetchone()[0]:
            # If so, return false, since nothing changes.
            return False, cur.sfqid
        # Insert the new account.
        cur.execute("INSERT INTO APP_USER (EMAIL, FULL_NAME, PASSWORD_HASH, CREATED_AT) VALUES (%(e)s, %(n)s, %(h)s, %(at)s)",
                    # Pass the email, the name, the password hash and the time.
                    {"e": email, "n": name, "h": password_hash, "at": _utc_naive(at)})
        # Remember the query id.
        qid = cur.sfqid
        # Count the accounts with this email again.
        cur.execute("SELECT COUNT(*) FROM APP_USER WHERE EMAIL = %(e)s", {"e": email})
        # Check whether there is not exactly one.
        if cur.fetchone()[0] != 1:
            # If so, stop and undo, because two accounts were made at once.
            raise PreconditionFailed("ACCOUNT_NOT_UNIQUE", "Two accounts were made for this email at the same moment. Nothing was saved: try again.")
        # Return true.
        return True, qid
    # Run the work in a transaction on a worker thread.
    return await run_in_threadpool(lambda: _run_transaction(work)[0])


# Define an async function that creates a login session.
async def create_session(token_hash: str, email: str, at: datetime, expires: datetime) -> None:
    # Define the work to run inside a transaction.
    def work(cur):
        # Insert the session into the session table.
        cur.execute("INSERT INTO APP_SESSION (TOKEN_HASH, EMAIL, CREATED_AT, EXPIRES_AT) VALUES (%(h)s, %(e)s, %(at)s, %(ex)s)",
                    # Pass the token hash, the email and the two times.
                    {"h": token_hash, "e": email, "at": _utc_naive(at), "ex": _utc_naive(expires)})
        # Return no result with the query id.
        return None, cur.sfqid
    # Run the work in a transaction on a worker thread.
    await run_in_threadpool(lambda: _run_transaction(work))


# Define an async function that fetches the account of a session.
async def fetch_session(token_hash: str, now: datetime) -> DictResult:
    # Describe the function.
    """The account of a login that has not run out, or no row."""
    # Fetch one row by joining the session and user tables.
    return await _fetch_row("SELECT s.EMAIL, u.FULL_NAME FROM APP_SESSION s JOIN APP_USER u ON u.EMAIL = s.EMAIL WHERE s.TOKEN_HASH = %(h)s AND s.EXPIRES_AT > %(now)s",
                            # Pass the token hash and the current time.
                            {"h": token_hash, "now": _utc_naive(now)})


# Define an async function that deletes a session, which logs the user out.
async def delete_session(token_hash: str) -> None:
    # Describe the function.
    """Log out: remove this login (only this one)."""
    # Define the work to run inside a transaction.
    def work(cur):
        # Delete the session with this token hash.
        cur.execute("DELETE FROM APP_SESSION WHERE TOKEN_HASH = %(h)s", {"h": token_hash})
        # Return no result with the query id.
        return None, cur.sfqid
    # Run the work in a transaction on a worker thread.
    await run_in_threadpool(lambda: _run_transaction(work))


# ---- exclusions (CTRL_EXCLUSION) -----------------------------------------------------------

# Define an async function that fetches the exclusion reasons in a window.
async def select_exclusion_reasons(
    # Take the parameter, the times, the machine and the product.
    param_id: Any, t_from: Any, t_to: Any, machine_id: Any, product_id: Any
# Say that the function returns a table result.
) -> FrameResult:
    # Describe the columns.
    """MEASUREMENT_ID and REASON of every CTRL_EXCLUSION row whose point lies in the window."""
    # Build the filter for the measurement view.
    where, params = _window_filter("m.", machine_id, product_id, t_from, t_to, param_id)
    # Run a query.
    return await fetch_frame(
        # Select the measurement id and the reason from the exclusion table.
        "SELECT e.MEASUREMENT_ID, e.REASON FROM CTRL_EXCLUSION e "
        # Join it to the measurement view and apply the filter.
        f"JOIN V_MEASUREMENT m ON m.MEASUREMENT_ID = e.MEASUREMENT_ID WHERE {where}",
        # Pass the filter values.
        params,
    )


# Define an async function that fetches one measurement.
async def fetch_measurement(measurement_id: int) -> DictResult:
    # Fetch one row.
    return await _fetch_row(
        # Select the measurement columns from the view.
        "SELECT MEASUREMENT_ID, PARAM_ID, MACHINE_ID, PRODUCT_ID, MEASURED_AT, VALUE, QUALITY FROM V_MEASUREMENT "
        # Filter on the measurement id and take one row.
        "WHERE MEASUREMENT_ID = %(id)s ORDER BY MEASURED_AT LIMIT 1",
        # Pass the measurement id.
        {"id": measurement_id},
    )


# Define a function that stores an exclusion.
def _set_exclusion(p: dict[str, Any]) -> ExecResult:
    # Define the work to run inside a transaction.
    def work(cur):
        # Delete any old exclusion of the measurement.
        cur.execute("DELETE FROM CTRL_EXCLUSION WHERE MEASUREMENT_ID = %(id)s", p)
        # Insert the new exclusion.
        cur.execute(
            # Name the table and the columns to fill.
            "INSERT INTO CTRL_EXCLUSION (MEASUREMENT_ID, REASON, EXCLUDED_BY, EXCLUDED_AT) "
            # Fill the values.
            "VALUES (%(id)s, %(reason)s, %(by)s, %(at)s)", p)
        # Return the result.
        return ExecResult(1, cur.sfqid), cur.sfqid

    # Run the work in a transaction and return the result.
    return _run_transaction(work)[0]


# Define an async function that excludes a measurement.
async def set_exclusion(measurement_id: int, reason: str, excluded_by: str, excluded_at: datetime) -> ExecResult:
    # Describe the function.
    """Record the point as excluded with its documented cause (replaces an existing row), in one transaction."""
    # Run it on a worker thread with the values.
    return await run_in_threadpool(_set_exclusion, {"id": measurement_id, "reason": reason, "by": excluded_by,
                                                    # Add the time.
                                                    "at": _utc_naive(excluded_at)})


# Define a function that removes an exclusion.
def _clear_exclusion(p: dict[str, Any]) -> ExecResult:
    # Define the work to run inside a transaction.
    def work(cur):
        # Delete the exclusion of the measurement.
        cur.execute("DELETE FROM CTRL_EXCLUSION WHERE MEASUREMENT_ID = %(id)s", p)
        # Return how many rows were deleted.
        return ExecResult(cur.rowcount or 0, cur.sfqid), cur.sfqid

    # Run the work in a transaction and return the result.
    return _run_transaction(work)[0]


# Define an async function that removes an exclusion.
async def clear_exclusion(measurement_id: int) -> ExecResult:
    # Run it on a worker thread.
    return await run_in_threadpool(_clear_exclusion, {"id": measurement_id})


# ---- chart design parameters (CTRL_CHART_CONFIG.LAMBDA / EWMA_L) ----------------------------

# Define a function that changes the lambda and EWMA settings of a chart.
def _update_chart_config(chart_id: Any, lam: float | None, ewma_l: float | None) -> DictResult:
    # Define the work to run inside a transaction.
    def work(cur):
        # Run an UPDATE on the chart table.
        cur.execute(
            # Set lambda and the EWMA multiplier, keeping the old value where none is given.
            "UPDATE CTRL_CHART_CONFIG SET LAMBDA = COALESCE(%(lam)s, LAMBDA), EWMA_L = COALESCE(%(l)s, EWMA_L) "
            # Filter on the chart id and pass the values.
            "WHERE CHART_ID = %(id)s", {"id": chart_id, "lam": lam, "l": ewma_l})
        # Remember the query id.
        qid = cur.sfqid
        # Read the stored row back.
        cur.execute("SELECT CHART_ID, LAMBDA, EWMA_L FROM CTRL_CHART_CONFIG WHERE CHART_ID = %(id)s", {"id": chart_id})
        # Take the row.
        row = cur.fetchone()
        # Read the column names.
        cols = [d[0] for d in cur.description]
        # Return the row as a dictionary.
        return DictResult(None if row is None else dict(zip(cols, row)), qid), qid
    # Run the work in a transaction and return the result.
    return _run_transaction(work)[0]


# Define a function that replaces the rules of a chart.
def _replace_chart_rules(chart_id: Any, rule_set: str, rows: list[tuple]) -> DictResult:
    # Define the work to run inside a transaction.
    def work(cur):
        # Update the rule set of the chart.
        cur.execute("UPDATE CTRL_CHART_CONFIG SET RULE_SET = %(rs)s WHERE CHART_ID = %(id)s", {"rs": rule_set, "id": chart_id})
        # Remember the query id.
        qid = cur.sfqid
        # Delete the old rules of the chart.
        cur.execute("DELETE FROM CTRL_CHART_RULE WHERE CHART_ID = %(id)s", {"id": chart_id})
        # Loop over the new rules.
        for code, enabled, params in rows:
            # Insert each rule with its settings as JSON.
            cur.execute("INSERT INTO CTRL_CHART_RULE (CHART_ID, RULE_CODE, ENABLED, PARAMS) SELECT %(id)s, %(c)s, %(e)s, PARSE_JSON(%(p)s)",
                        # Pass the values.
                        {"id": chart_id, "c": code, "e": enabled, "p": params})
        # Return the chart id and the rule set.
        return DictResult({"CHART_ID": chart_id, "RULE_SET": rule_set}, qid), qid
    # Run the work in a transaction and return the result.
    return _run_transaction(work)[0]


# Define an async function that replaces the rules of a chart.
async def replace_chart_rules(chart_id: Any, rule_set: str, rows: list[tuple]) -> DictResult:
    # Describe the function.
    """Set the chart's RULE_SET and replace its CTRL_CHART_RULE rows (code, enabled, params JSON text or 'null') in one transaction."""
    # Run it on a worker thread.
    return await run_in_threadpool(_replace_chart_rules, chart_id, rule_set, rows)


# Define an async function that changes the lambda and EWMA settings.
async def update_chart_config(chart_id: Any, lam: float | None, ewma_l: float | None) -> DictResult:
    # Describe the function.
    """Set LAMBDA and / or EWMA_L of a chart (None leaves the column as it is); returns the stored row (row None if no chart)."""
    # Run it on a worker thread.
    return await run_in_threadpool(_update_chart_config, chart_id, lam, ewma_l)


# ---- SPC logic: charts of a parameter, signal life cycle, exclusions, reaction plan, limit revisions --------------------------------

# Name the columns read for a chart.
_CHART_COLS = ("CHART_ID, PARAM_ID, CHART_TYPE, SUBGROUP_MODE, SUBGROUP_SIZE, SUBGROUP_SECONDS, RULE_SET, BASELINE_FROM, BASELINE_TO, LAMBDA, EWMA_L, "
               # Finish the list of columns.
               "CUSUM_K, CUSUM_H, IS_ACTIVE, IS_CRITICAL, MACHINE_ID, PRODUCT_ID")


# Define an async function that fetches the catalog of charts.
async def fetch_chart_catalog() -> FrameResult:
    # Describe the result and that it only reads.
    """Read only: every chart with its parameter, whether it has a frozen limit row, and the first / last time and number of rows of each source a chart
    can be drawn from (readings and inspections of the parameter, events of the machine)."""
    # Run a query.
    return await fetch_frame(
        # Select the chart columns.
        "SELECT c.CHART_ID, c.PARAM_ID, c.CHART_TYPE, c.SUBGROUP_MODE, c.SUBGROUP_SIZE, c.RULE_SET, c.IS_ACTIVE, c.MACHINE_ID AS CHART_MACHINE_ID, "
        # Select the product, the parameter and the count of frozen limits.
        "c.PRODUCT_ID AS CHART_PRODUCT_ID, p.MACHINE_ID, p.TAG, p.UOM, f.N_FROZEN, "
        # Select the first and last times and counts of the readings and inspections.
        "m.FIRST_AT AS M_FIRST_AT, m.LAST_AT AS M_LAST_AT, m.N_ROWS AS M_ROWS, i.FIRST_AT AS I_FIRST_AT, i.LAST_AT AS I_LAST_AT, i.N_ROWS AS I_ROWS, "
        # Select the same for events.
        "e.FIRST_AT AS E_FIRST_AT, e.LAST_AT AS E_LAST_AT, e.N_ROWS AS E_ROWS "
        # Read from the charts, joined to the parameters.
        "FROM CTRL_CHART_CONFIG c LEFT JOIN DIM_PARAMETER p ON p.PARAM_ID = c.PARAM_ID "
        # Join the number of frozen limits of each chart.
        "LEFT JOIN (SELECT CHART_ID, COUNT(*) AS N_FROZEN FROM CTRL_LIMITS WHERE LOCKED_BY IS NOT NULL GROUP BY CHART_ID) f ON f.CHART_ID = c.CHART_ID "
        # Join the first and last time and count of the readings of each parameter.
        "LEFT JOIN (SELECT PARAM_ID, MIN(MEASURED_AT) AS FIRST_AT, MAX(MEASURED_AT) AS LAST_AT, COUNT(*) AS N_ROWS FROM V_MEASUREMENT GROUP BY PARAM_ID) m "
        # Match them by parameter.
        "ON m.PARAM_ID = c.PARAM_ID "
        # Join the same summary of the inspections.
        "LEFT JOIN (SELECT PARAM_ID, MIN(INSPECTED_AT) AS FIRST_AT, MAX(INSPECTED_AT) AS LAST_AT, COUNT(*) AS N_ROWS FROM V_INSPECTION GROUP BY PARAM_ID) i "
        # Match them by parameter.
        "ON i.PARAM_ID = c.PARAM_ID "
        # Join the same summary of the events of each machine.
        "LEFT JOIN (SELECT MACHINE_ID, MIN(STARTED_AT) AS FIRST_AT, MAX(STARTED_AT) AS LAST_AT, COUNT(*) AS N_ROWS FROM V_EVENT GROUP BY MACHINE_ID) e "
        # Match them by machine.
        "ON e.MACHINE_ID = p.MACHINE_ID "
        # Order the rows and pass no values.
        "ORDER BY p.MACHINE_ID, p.TAG, c.PARAM_ID, c.CHART_ID", {})


# Define an async function that fetches the charts of a parameter.
async def fetch_charts_of_param(param_id: Any) -> FrameResult:
    # Describe the function.
    """Every chart of a parameter (ORDER BY CHART_ID)."""
    # Run a query on the chart table, ordered by chart id.
    return await fetch_frame(f"SELECT {_CHART_COLS} FROM CTRL_CHART_CONFIG WHERE PARAM_ID = %(p)s ORDER BY CHART_ID", {"p": param_id})


# Define an async function that fetches the charts of a machine.
async def fetch_charts_of_machine(machine_id: Any) -> FrameResult:
    # Describe the function.
    """Charts of every parameter of a machine / line (a 'line' is a MACHINE_ID)."""
    # Run a query.
    return await fetch_frame(
        # Select the chart columns, joined to the parameters.
        f"SELECT c.CHART_ID, c.PARAM_ID, c.CHART_TYPE, c.RULE_SET FROM CTRL_CHART_CONFIG c JOIN DIM_PARAMETER p ON p.PARAM_ID = c.PARAM_ID "
        # Filter on the machine and order by chart id.
        "WHERE p.MACHINE_ID = %(m)s ORDER BY c.CHART_ID", {"m": machine_id})


# Define an async function that fetches one event.
async def fetch_event(event_id: Any) -> DictResult:
    # Fetch one row from the event view.
    return await _fetch_row("SELECT EVENT_ID, MACHINE_ID, EVENT_TYPE, STARTED_AT, ENDED_AT, NOTE FROM V_EVENT WHERE EVENT_ID = %(e)s", {"e": event_id})


# Name the columns read for a signal.
_SIGNAL_COLS = ("SIGNAL_ID, CHART_ID, POINT_ID, RULE_CODE, SIDE, SEVERITY, LIMIT_ID, DETECTED_AT, ACKNOWLEDGED_BY, ACKNOWLEDGED_AT, ACKNOWLEDGE_NOTE, STATUS, "
                # Finish the list of columns.
                "CAUSE_CODE, ACTION_TEXT, VERIFICATION, CLOSED_BY, CLOSED_AT")


# Define an async function that fetches a signal by its id.
async def fetch_signal_any(signal_id: Any) -> DictResult:
    # Describe the function.
    """A stored signal by id alone (its chart id is in the row)."""
    # Fetch one row from the signal table.
    return await _fetch_row(f"SELECT {_SIGNAL_COLS} FROM CTRL_SIGNAL WHERE SIGNAL_ID = %(s)s", {"s": signal_id})


# Define an async function that fetches the signals of some charts.
async def fetch_signals_of_charts(chart_ids: list, status: str | None = None) -> FrameResult:
    # Describe the function and its status filter.
    """Stored signals of the given charts (optionally one life-cycle status; 'open' also matches a NULL status), newest first."""
    # Check whether there are no charts.
    if not chart_ids:
        # If so, return an empty table.
        return FrameResult(pd.DataFrame(columns=_SIGNAL_COLS.split(", ")), "q-none")
    # Turn the chart ids into a comma-separated list.
    ids = ",".join(str(int(c)) for c in chart_ids)
    # Build the query.
    sql = f"SELECT {_SIGNAL_COLS} FROM CTRL_SIGNAL WHERE CHART_ID IN ({ids})"
    # Start with no values.
    params: dict[str, Any] = {}
    # Check whether only open signals were asked for.
    if status == "open":
        # If so, also match signals with no status.
        sql += " AND (STATUS IS NULL OR STATUS = 'open')"
    # Otherwise, check whether another status was given.
    elif status:
        # If so, filter on it.
        sql += " AND STATUS = %(st)s"
        # Add its value.
        params["st"] = status
    # Order the signals newest first and run the query.
    return await fetch_frame(sql + " ORDER BY DETECTED_AT DESC, SIGNAL_ID", params)


# Define a function that updates a signal.
def _update_signal(signal_id: Any, fields: dict[str, Any], require_status: tuple | None) -> DictResult:
    # Define the work to run inside a transaction.
    def work(cur):
        # Build the SET part from the fields.
        sets = ", ".join(f"{k} = %({k})s" for k in fields)
        # Start with no extra condition.
        cond = ""
        # Check whether the status must be one of some values.
        if require_status is not None:
            # If so, build the list of statuses.
            marks = ", ".join(f"'{s}'" for s in require_status if s is not None)
            # Add the condition, including signals with no status when allowed.
            cond = f" AND (STATUS IN ({marks})" + (" OR STATUS IS NULL" if None in require_status else "") + ")"
        # Run the UPDATE with the values.
        cur.execute(f"UPDATE CTRL_SIGNAL SET {sets} WHERE SIGNAL_ID = %(sid)s{cond}", {**fields, "sid": signal_id})
        # Return how many rows were updated.
        return DictResult({"updated": cur.rowcount or 0}, cur.sfqid), cur.sfqid
    # Run the work in a transaction and return the result.
    return _run_transaction(work)[0]


# Define an async function that updates a signal.
async def update_signal(signal_id: Any, fields: dict[str, Any], require_status: tuple | None = None) -> DictResult:
    # Describe the function.
    """UPDATE the given CTRL_SIGNAL columns of one signal, only when its STATUS is one of require_status (None in the tuple = NULL = open)."""
    # Run it on a worker thread.
    return await run_in_threadpool(_update_signal, signal_id, fields, require_status)


# Define a function that closes the signals of an excluded point.
def _withdraw_signals_of_point(chart_ids: list, point_id: Any, closed_by: str, at: datetime, reason: str) -> DictResult:
    # Define the work to run inside a transaction.
    def work(cur):
        # Check whether there are no charts.
        if not chart_ids:
            # If so, return that nothing was withdrawn.
            return DictResult({"withdrawn": 0}, ""), ""
        # Turn the chart ids into a comma-separated list.
        ids = ",".join(str(int(c)) for c in chart_ids)
        # Run an UPDATE on the signal table.
        cur.execute(
            # Set the status to closed, with the cause "excluded point", the reason and who closed it.
            f"UPDATE CTRL_SIGNAL SET STATUS = 'closed', CAUSE_CODE = 'EXCLUDED_POINT', ACTION_TEXT = %(r)s, CLOSED_BY = %(by)s, CLOSED_AT = %(at)s "
            # Only for the point and charts, and only signals that are not closed yet.
            f"WHERE POINT_ID = %(p)s AND CHART_ID IN ({ids}) AND (STATUS IS NULL OR STATUS NOT IN ('closed', 'closed_no_cause'))",
            # Pass the values.
            {"r": reason, "by": closed_by, "at": _utc_naive(at), "p": point_id})
        # Return how many signals were closed.
        return DictResult({"withdrawn": cur.rowcount or 0}, cur.sfqid), cur.sfqid
    # Run the work in a transaction and return the result.
    return _run_transaction(work)[0]


# Define an async function that closes the signals of an excluded point.
async def withdraw_signals_of_point(chart_ids: list, point_id: Any, closed_by: str, at: datetime, reason: str) -> DictResult:
    # Describe the function.
    """An exclusion withdraws the signals of its point: they are closed (not deleted) with cause EXCLUDED_POINT and the exclusion reason."""
    # Run it on a worker thread.
    return await run_in_threadpool(_withdraw_signals_of_point, chart_ids, point_id, closed_by, at, reason)


# Define a function that stores an exclusion with a code and an event.
def _set_exclusion_v2(p: dict[str, Any]) -> ExecResult:
    # Define the work to run inside a transaction.
    def work(cur):
        # Delete any old exclusion of the measurement.
        cur.execute("DELETE FROM CTRL_EXCLUSION WHERE MEASUREMENT_ID = %(id)s", p)
        # Insert the new exclusion with its code and event.
        cur.execute("INSERT INTO CTRL_EXCLUSION (MEASUREMENT_ID, REASON, EXCLUDED_BY, EXCLUDED_AT, CODE, EVENT_ID) "
                    # Fill the values.
                    "VALUES (%(id)s, %(reason)s, %(by)s, %(at)s, %(code)s, %(event_id)s)", p)
        # Return the result.
        return ExecResult(1, cur.sfqid), cur.sfqid
    # Run the work in a transaction and return the result.
    return _run_transaction(work)[0]


# Define an async function that excludes a measurement with a code and an event.
async def set_exclusion_with_code(measurement_id: int, reason: str, excluded_by: str, excluded_at: datetime, code: str | None, event_id: int | None) -> ExecResult:
    # Describe the function.
    """As set_exclusion, also recording the reason code and the linked FACT_EVENT."""
    # Run it on a worker thread.
    return await run_in_threadpool(_set_exclusion_v2, {"id": measurement_id, "reason": reason, "by": excluded_by, "at": _utc_naive(excluded_at), "code": code, "event_id": event_id})


# Define an async function that fetches the exclusions of a parameter.
async def fetch_exclusions_of_param(param_id: Any) -> FrameResult:
    # Run a query.
    return await fetch_frame(
        # Select the exclusion columns and the time and value of the measurement.
        "SELECT e.MEASUREMENT_ID, m.MEASURED_AT, m.VALUE, e.REASON, e.CODE, e.EVENT_ID, e.EXCLUDED_BY, e.EXCLUDED_AT FROM CTRL_EXCLUSION e "
        # Join to the measurements, filter on the parameter and order by time.
        "JOIN V_MEASUREMENT m ON m.MEASUREMENT_ID = e.MEASUREMENT_ID WHERE m.PARAM_ID = %(p)s ORDER BY m.MEASURED_AT, e.MEASUREMENT_ID", {"p": param_id})


# Define an async function that fetches the reaction plan of a chart.
async def fetch_reaction_plan(chart_id: Any) -> FrameResult:
    # Run a query on the plan table, ordered by severity and step.
    return await fetch_frame("SELECT SEVERITY, STEP_NO, STEP_TEXT FROM CTRL_REACTION_PLAN WHERE CHART_ID = %(c)s ORDER BY SEVERITY, STEP_NO", {"c": chart_id})


# Define a function that replaces the reaction plan of a chart.
def _replace_reaction_plan(chart_id: Any, steps: list[tuple]) -> DictResult:
    # Define the work to run inside a transaction.
    def work(cur):
        # Delete the old plan of the chart.
        cur.execute("DELETE FROM CTRL_REACTION_PLAN WHERE CHART_ID = %(c)s", {"c": chart_id})
        # Loop over the new steps.
        for sev, no, text in steps:
            # Insert each step.
            cur.execute("INSERT INTO CTRL_REACTION_PLAN (CHART_ID, SEVERITY, STEP_NO, STEP_TEXT) VALUES (%(c)s, %(s)s, %(n)s, %(t)s)", {"c": chart_id, "s": sev, "n": no, "t": text})
        # Return how many steps were stored.
        return DictResult({"steps": len(steps)}, cur.sfqid), cur.sfqid
    # Run the work in a transaction and return the result.
    return _run_transaction(work)[0]


# Define an async function that replaces the reaction plan.
async def replace_reaction_plan(chart_id: Any, steps: list[tuple]) -> DictResult:
    # Describe the function.
    """Replace the chart's reaction plan (severity, step_no, text) in one transaction."""
    # Run it on a worker thread.
    return await run_in_threadpool(_replace_reaction_plan, chart_id, steps)


# Define a function that switches a chart on or off.
def _set_chart_active(chart_id: Any, active: bool) -> DictResult:
    # Define the work to run inside a transaction.
    def work(cur):
        # Update the active flag of the chart.
        cur.execute("UPDATE CTRL_CHART_CONFIG SET IS_ACTIVE = %(a)s WHERE CHART_ID = %(c)s", {"a": active, "c": chart_id})
        # Return the new flag.
        return DictResult({"active": active}, cur.sfqid), cur.sfqid
    # Run the work in a transaction and return the result.
    return _run_transaction(work)[0]


# Define an async function that switches a chart on or off.
async def set_chart_active(chart_id: Any, active: bool) -> DictResult:
    # Run it on a worker thread.
    return await run_in_threadpool(_set_chart_active, chart_id, active)


# Define an async function that fetches the measurement system studies of a parameter.
async def fetch_msa_studies_of_param(param_id: Any) -> FrameResult:
    # Run a query on the study table for the parameter.
    return await fetch_frame("SELECT STUDY_ID, PARAM_ID, STUDY_TYPE, STUDY_DATE, N_PARTS, N_OPERATORS, N_TRIALS FROM MSA_STUDY WHERE PARAM_ID = %(p)s "
                             # Order by date, newest first.
                             "ORDER BY STUDY_DATE DESC NULLS LAST, STUDY_ID DESC", {"p": param_id})


# Define a function that closes a limit row.
def _close_limit(limit_id: Any, valid_to: datetime) -> DictResult:
    # Define the work to run inside a transaction.
    def work(cur):
        # Set the end of validity, but only on a limit that is still open.
        cur.execute("UPDATE CTRL_LIMITS SET VALID_TO = %(t)s WHERE LIMIT_ID = %(i)s AND VALID_TO IS NULL", {"t": _utc_naive(valid_to), "i": limit_id})
        # Return how many rows were changed.
        return DictResult({"updated": cur.rowcount or 0}, cur.sfqid), cur.sfqid
    # Run the work in a transaction and return the result.
    return _run_transaction(work)[0]


# Define an async function that closes a limit row.
async def close_limit(limit_id: Any, valid_to: datetime) -> DictResult:
    # Describe the function.
    """Supersede a frozen row: set its VALID_TO (rows are never edited or deleted otherwise)."""
    # Run it on a worker thread.
    return await run_in_threadpool(_close_limit, limit_id, valid_to)


# Define a function that stores a limit revision request.
def _insert_revision(p: dict[str, Any]) -> DictResult:
    # Define the work to run inside a transaction.
    def work(cur):
        # Insert the request into the revision table.
        cur.execute("INSERT INTO CTRL_LIMIT_REVISION (CHART_ID, REQUESTED_BY, REQUESTED_AT, STATUS, CHANGE_EVENT_ID, JUSTIFICATION, BASELINE_FROM, BASELINE_TO) "
                    # Fill the values.
                    "VALUES (%(chart_id)s, %(by)s, %(at)s, %(status)s, %(event_id)s, %(just)s, %(bf)s, %(bt)s)", p)
        # Remember the query id.
        qid = cur.sfqid
        # Read the new revision id back.
        cur.execute("SELECT MAX(REVISION_ID) FROM CTRL_LIMIT_REVISION WHERE CHART_ID = %(chart_id)s AND EQUAL_NULL(REQUESTED_BY, %(by)s)", p)
        # Return the revision id.
        return DictResult({"revision_id": int(cur.fetchone()[0])}, qid), qid
    # Run the work in a transaction and return the result.
    return _run_transaction(work)[0]


# Define an async function that stores a limit revision request.
async def insert_revision(*, chart_id: int, requested_by: str, requested_at: datetime, status: str, change_event_id: int | None, justification: str,
                          # Take the baseline times and say that it returns a result.
                          baseline_from: datetime, baseline_to: datetime) -> DictResult:
    # Run the insert on a worker thread.
    return await run_in_threadpool(_insert_revision, {"chart_id": chart_id, "by": requested_by, "at": _utc_naive(requested_at), "status": status, "event_id": change_event_id,
                                                      # Add the justification and the baseline times.
                                                      "just": justification, "bf": _utc_naive(baseline_from), "bt": _utc_naive(baseline_to)})


# Define an async function that fetches one revision.
async def fetch_revision(revision_id: Any) -> DictResult:
    # Fetch one row from the revision table.
    return await _fetch_row("SELECT REVISION_ID, CHART_ID, REQUESTED_BY, REQUESTED_AT, STATUS, CHANGE_EVENT_ID, JUSTIFICATION, BASELINE_FROM, BASELINE_TO, APPROVED_BY, "
                            # Filter on the revision id.
                            "APPROVED_AT, LIMIT_ID FROM CTRL_LIMIT_REVISION WHERE REVISION_ID = %(r)s", {"r": revision_id})


# Define a function that updates a revision.
def _update_revision(revision_id: Any, fields: dict[str, Any]) -> DictResult:
    # Define the work to run inside a transaction.
    def work(cur):
        # Run an UPDATE on the revision table with the given fields.
        cur.execute(f"UPDATE CTRL_LIMIT_REVISION SET {', '.join(f'{k} = %({k})s' for k in fields)} WHERE REVISION_ID = %(rid)s", {**fields, "rid": revision_id})
        # Return how many rows were updated.
        return DictResult({"updated": cur.rowcount or 0}, cur.sfqid), cur.sfqid
    # Run the work in a transaction and return the result.
    return _run_transaction(work)[0]


# Define an async function that updates a revision.
async def update_revision(revision_id: Any, fields: dict[str, Any]) -> DictResult:
    # Run it on a worker thread.
    return await run_in_threadpool(_update_revision, revision_id, fields)


# Define an async function that fetches the latest corrections in a window.
async def select_corrections(param_id: Any, t_from: Any, t_to: Any, machine_id: Any, product_id: Any) -> FrameResult:
    # Describe the function.
    """MEASUREMENT_ID and NEW_VALUE of the latest correction of every corrected reading in the window (the original stays in V_MEASUREMENT and in the audit table)."""
    # Build the filter for the measurement view.
    where, params = _window_filter("m.", machine_id, product_id, t_from, t_to, param_id)
    # Run a query.
    return await fetch_frame(
        # Select the measurement id and the new value from the correction table.
        "SELECT c.MEASUREMENT_ID, c.NEW_VALUE FROM CTRL_MEASUREMENT_CORRECTION c "
        # Join it to the measurement view and apply the filter.
        f"JOIN V_MEASUREMENT m ON m.MEASUREMENT_ID = c.MEASUREMENT_ID WHERE {where} "
        # Keep only the latest correction of each measurement and pass the values.
        "QUALIFY ROW_NUMBER() OVER (PARTITION BY c.MEASUREMENT_ID ORDER BY c.CORRECTION_ID DESC) = 1", params)


# Define an async function that stores a data entry correction.
async def insert_correction(measurement_id: int, original_value: float, new_value: float, reason: str, corrected_by: str, corrected_at: datetime) -> DictResult:
    # Describe the function.
    """A data-entry correction: a new row; the original value is kept on the row and the reading itself is never edited."""
    # Define the work to run inside a transaction.
    def work(cur):
        # Insert a correction row.
        cur.execute("INSERT INTO CTRL_MEASUREMENT_CORRECTION (MEASUREMENT_ID, ORIGINAL_VALUE, NEW_VALUE, REASON, CORRECTED_BY, CORRECTED_AT) "
                    # Fill the values.
                    "VALUES (%(id)s, %(o)s, %(n)s, %(r)s, %(by)s, %(at)s)",
                    # Pass the values.
                    {"id": measurement_id, "o": original_value, "n": new_value, "r": reason, "by": corrected_by, "at": _utc_naive(corrected_at)})
        # Return that one row was inserted.
        return DictResult({"inserted": 1}, cur.sfqid), cur.sfqid
    # Run the work in a transaction on a worker thread.
    return await run_in_threadpool(lambda: _run_transaction(work)[0])


# Define an async function that stores one event.
async def insert_event(machine_id: str, event_type: str, started_at: datetime, ended_at: datetime | None, note: str) -> DictResult:
    # Describe the function.
    """Record one FACT_EVENT row (a reset, changeover, tool change ...); bound parameters only. Returns {'EVENT_ID': n}."""
    # Define the work to run inside a transaction.
    def work(cur):
        # Insert the event.
        cur.execute("INSERT INTO FACT_EVENT (MACHINE_ID, EVENT_TYPE, STARTED_AT, ENDED_AT, NOTE) VALUES (%(m)s, %(t)s, %(s)s, %(e)s, %(n)s)",
                    # Pass the values.
                    {"m": machine_id, "t": event_type, "s": _utc_naive(started_at), "e": None if ended_at is None else _utc_naive(ended_at), "n": note})
        # Remember the query id.
        qid = cur.sfqid
        # Read the new event id back.
        cur.execute("SELECT MAX(EVENT_ID) FROM FACT_EVENT WHERE MACHINE_ID = %(m)s AND EVENT_TYPE = %(t)s AND STARTED_AT = %(s)s",
                    # Pass the values.
                    {"m": machine_id, "t": event_type, "s": _utc_naive(started_at)})
        # Return the event id.
        return DictResult({"EVENT_ID": int(cur.fetchone()[0])}, qid), qid
    # Run the work in a transaction on a worker thread.
    return await run_in_threadpool(lambda: _run_transaction(work)[0])


# Define an async function that stores the pre-control decisions.
async def insert_precontrol_decisions(param_id: int, rows: list[dict], logged_by: str, logged_at: datetime) -> DictResult:
    # Describe the function.
    """The pre-control decision log: one row per decision (bound parameters only). Never CTRL_SIGNAL."""
    # Define the work to run inside a transaction.
    def work(cur):
        # Loop over the decisions.
        for r in rows:
            # Insert one decision row.
            cur.execute("INSERT INTO CTRL_PRECONTROL_DECISION (PARAM_ID, MEASUREMENT_ID, DECIDED_FOR_AT, COLOUR, DECISION, LOGGED_BY, LOGGED_AT) "
                        # Fill the values.
                        "VALUES (%(p)s, %(m)s, %(t)s, %(c)s, %(d)s, %(by)s, %(at)s)",
                        # Pass the values.
                        {"p": param_id, "m": r["measurement_id"], "t": _utc_naive(r["t"]), "c": r["colour"], "d": r["decision"], "by": logged_by, "at": _utc_naive(logged_at)})
        # Return how many rows were inserted.
        return DictResult({"inserted": len(rows)}, cur.sfqid if rows else None), cur.sfqid if rows else None
    # Run the work in a transaction on a worker thread.
    return await run_in_threadpool(lambda: _run_transaction(work)[0])


# Define an async function that stores a control lot.
async def insert_control_lot(param_id: int, row: dict, created_by: str, created_at: datetime) -> DictResult:
    # Describe the function.
    """One row of CTRL_CONTROL_LOT (assigned values of a control lot). Append only: a correction is a new row, never an update."""
    # Define the work to run inside a transaction.
    def work(cur):
        # Insert one control lot row.
        cur.execute("INSERT INTO CTRL_CONTROL_LOT (LOT_ID, PARAM_ID, LEVEL_ID, ASSIGNED_MEAN, ASSIGNED_SD, VALID_FROM, VALID_TO, SOURCE, REASON, CREATED_BY, CREATED_AT) "
                    # Fill the values.
                    "VALUES (%(l)s, %(p)s, %(lv)s, %(m)s, %(sd)s, %(vf)s, %(vt)s, %(src)s, %(r)s, %(by)s, %(at)s)",
                    # Pass the lot, the parameter and the assigned values.
                    {"l": row["lot_id"], "p": param_id, "lv": row["level_id"], "m": row["assigned_mean"], "sd": row["assigned_sd"], "vf": _utc_naive(row.get("valid_from")),
                     # Pass the validity times, the source, the reason, and who and when.
                     "vt": _utc_naive(row.get("valid_to")), "src": row.get("source"), "r": row["reason"], "by": created_by, "at": _utc_naive(created_at)})
        # Return that one row was inserted.
        return DictResult({"inserted": 1}, cur.sfqid), cur.sfqid
    # Run the work in a transaction on a worker thread.
    return await run_in_threadpool(lambda: _run_transaction(work)[0])


# Define an async function that fetches the control lots of a parameter.
async def fetch_control_lots(param_id: Any) -> FrameResult:
    # Describe the function.
    """Assigned values of the control lots of a parameter, newest row first (the newest row of a lot / level is the current one)."""
    # Run a query that selects the lot columns.
    return await fetch_frame("SELECT LOT_ID, PARAM_ID, LEVEL_ID, ASSIGNED_MEAN, ASSIGNED_SD, VALID_FROM, VALID_TO, SOURCE, REASON, CREATED_BY, CREATED_AT FROM CTRL_CONTROL_LOT "
                             # Filter on the parameter and order newest first.
                             "WHERE PARAM_ID = %(p)s ORDER BY CREATED_AT DESC", {"p": param_id})


# Define an async function that stores a notice on a chart.
async def insert_notice(chart_id: Any, limit_id: Any, kind: str, details: dict[str, Any], created_by: str, created_at: datetime) -> DictResult:
    # Describe the function.
    """A notice on a chart (e.g. BASELINE_CHANGED): stored, never changes the frozen limits."""
    # Define the work to run inside a transaction.
    def work(cur):
        # Insert the notice with its details as JSON.
        cur.execute("INSERT INTO CTRL_CHART_NOTICE (CHART_ID, LIMIT_ID, KIND, DETAILS, CREATED_AT, CREATED_BY) SELECT %(c)s, %(l)s, %(k)s, PARSE_JSON(%(d)s), %(at)s, %(by)s",
                    # Pass the values.
                    {"c": chart_id, "l": limit_id, "k": kind, "d": json.dumps(details, default=str), "at": _utc_naive(created_at), "by": created_by})
        # Return that one row was inserted.
        return DictResult({"inserted": 1}, cur.sfqid), cur.sfqid
    # Run the work in a transaction on a worker thread.
    return await run_in_threadpool(lambda: _run_transaction(work)[0])


# Define an async function that fetches the notices of a chart.
async def fetch_notices(chart_id: Any) -> FrameResult:
    # Run a query on the notice table.
    return await fetch_frame("SELECT NOTICE_ID, CHART_ID, LIMIT_ID, KIND, DETAILS, CREATED_AT, CREATED_BY FROM CTRL_CHART_NOTICE WHERE CHART_ID = %(c)s ORDER BY NOTICE_ID", {"c": chart_id})


# Define an async function that saves the defect classes of a parameter.
async def replace_defect_classes(param_id: int, classes: list[tuple[str, float]]) -> DictResult:
    # Describe the function.
    """Upsert the defect classes of a parameter by NAME in one transaction (a class is never deleted: inspections reference it). Returns {'rows': [(id, name, weight)]}."""
    # Define the work to run inside a transaction.
    def work(cur):
        # Loop over each class.
        for name, weight in classes:
            # Try to update the weight of the class.
            cur.execute("UPDATE DIM_DEFECT_CLASS SET WEIGHT = %(w)s WHERE PARAM_ID = %(p)s AND NAME = %(n)s", {"w": weight, "p": param_id, "n": name})
            # Check whether no row was updated.
            if (cur.rowcount or 0) == 0:
                # If so, insert the class.
                cur.execute("INSERT INTO DIM_DEFECT_CLASS (PARAM_ID, NAME, WEIGHT) VALUES (%(p)s, %(n)s, %(w)s)", {"p": param_id, "n": name, "w": weight})
        # Read all the classes of the parameter.
        cur.execute("SELECT DEFECT_CLASS_ID, NAME, WEIGHT FROM DIM_DEFECT_CLASS WHERE PARAM_ID = %(p)s ORDER BY DEFECT_CLASS_ID", {"p": param_id})
        # Turn the rows into a list.
        rows = [(int(r[0]), str(r[1]), float(r[2])) for r in cur.fetchall()]
        # Return the list.
        return DictResult({"rows": rows}, cur.sfqid), cur.sfqid
    # Run the work in a transaction on a worker thread.
    return await run_in_threadpool(lambda: _run_transaction(work)[0])


# Define an async function that fetches audit rows by action.
async def fetch_audit_by_action(action: str) -> FrameResult:
    # Run a query on the audit table.
    return await fetch_frame("SELECT EVENT_AT, ACTOR, ACTOR_ROLE, ACTION, ENTITY_TYPE, ENTITY_ID, DETAILS FROM AUDIT_LOG WHERE ACTION = %(a)s ORDER BY EVENT_AT DESC", {"a": action})


# Define an async function that stores a measurement system study.
async def insert_msa_study(param_id: int, study_type: str, study_date, n_parts: int, n_operators: int, n_trials: int, readings: list[tuple]) -> DictResult:
    # Describe the function.
    """MSA_STUDY plus its FACT_MSA_READING rows in one transaction (bound parameters only). Returns {'STUDY_ID': n}."""
    # Define the work to run inside a transaction.
    def work(cur):
        # Insert the study header.
        cur.execute("INSERT INTO MSA_STUDY (PARAM_ID, STUDY_TYPE, STUDY_DATE, N_PARTS, N_OPERATORS, N_TRIALS) VALUES (%(p)s, %(t)s, %(d)s, %(np)s, %(no)s, %(nt)s)",
                    # Pass the values.
                    {"p": param_id, "t": study_type, "d": study_date, "np": n_parts, "no": n_operators, "nt": n_trials})
        # Remember the query id.
        qid = cur.sfqid
        # Read the new study id back.
        cur.execute("SELECT MAX(STUDY_ID) FROM MSA_STUDY WHERE PARAM_ID = %(p)s AND STUDY_TYPE = %(t)s", {"p": param_id, "t": study_type})
        # Take it as a whole number.
        sid = int(cur.fetchone()[0])
        # Loop over the readings.
        for (part, op, trial, value, rating, ref) in readings:
            # Insert one reading.
            cur.execute("INSERT INTO FACT_MSA_READING (STUDY_ID, PART_NO, OPERATOR_ID, TRIAL_NO, VALUE, RATING, REFERENCE_VALUE) "
                        # Fill the values.
                        "VALUES (%(s)s, %(pt)s, %(o)s, %(tr)s, %(v)s, %(r)s, %(ref)s)",
                        # Pass the values.
                        {"s": sid, "pt": part, "o": op, "tr": trial, "v": value, "r": rating, "ref": ref})
        # Return the study id.
        return DictResult({"STUDY_ID": sid}, qid), qid
    # Run the work in a transaction on a worker thread.
    return await run_in_threadpool(lambda: _run_transaction(work)[0])


# Define a helper that builds the query for a machine's readings.
def _machine_readings(machine_id: Any, t_from, t_to, good_codes) -> tuple[str, dict[str, Any]]:
    # Describe the query.
    """SQL and parameters of a machine's readings that have a value and a good quality code, from t_from to t_to (both included)."""
    # Name a placeholder for each good quality code.
    codes = {f"q{i}": c for i, c in enumerate(good_codes)}
    # Join the placeholders into a list.
    in_codes = ", ".join(f"%({k})s" for k in codes)
    # Start the query text, joining the parameters to the measurements.
    sql = ("SELECT p.PARAM_ID, COALESCE(m.PRODUCT_ID, '') AS PRODUCT_KEY, m.VALUE FROM DIM_PARAMETER p JOIN V_MEASUREMENT m ON m.PARAM_ID = p.PARAM_ID "
           # Filter on the machine, a value, the quality codes and the time range.
           f"WHERE p.MACHINE_ID = %(m)s AND m.VALUE IS NOT NULL AND m.QUALITY IN ({in_codes}) AND m.MEASURED_AT >= %(a)s AND m.MEASURED_AT <= %(b)s")
    # Return the query and its values.
    return sql, {"m": machine_id, "a": _utc_naive(t_from), "b": _utc_naive(t_to), **codes}


# Define an async function that fetches the parameters of a machine with their last reading.
async def fetch_parameters_and_last_reading(machine_id: Any) -> FrameResult:
    # Describe the function.
    """Read only: every parameter of a machine with the time of its latest reading (NULL without readings)."""
    # Run a query.
    return await fetch_frame(
        # Select each parameter and the time of its latest reading.
        "SELECT p.PARAM_ID, p.TAG, MAX(m.MEASURED_AT) AS LAST_AT FROM DIM_PARAMETER p LEFT JOIN V_MEASUREMENT m ON m.PARAM_ID = p.PARAM_ID "
        # Filter on the machine and group by parameter.
        "WHERE p.MACHINE_ID = %(m)s GROUP BY p.PARAM_ID, p.TAG", {"m": machine_id})


# Define an async function that fetches basic statistics of a machine's readings.
async def fetch_base_statistics_of_machine(machine_id: Any, t_from, t_to, good_codes) -> FrameResult:
    # Describe the numbers.
    """Read only: per parameter and product, the count, mean, smallest, largest and sum of squared deviations of the readings of the period."""
    # Build the readings query.
    sql, params = _machine_readings(machine_id, t_from, t_to, good_codes)
    # Run a query.
    return await fetch_frame(
        # Work out the count, mean, smallest and largest value for each parameter and product.
        f"WITH r AS ({sql}), a AS (SELECT PARAM_ID, PRODUCT_KEY, COUNT(*) AS N, AVG(VALUE) AS MEAN, MIN(VALUE) AS LO, MAX(VALUE) AS HI FROM r GROUP BY PARAM_ID, PRODUCT_KEY) "
        # Work out the sum of squared distances from the mean.
        "SELECT a.PARAM_ID, a.PRODUCT_KEY, a.N, a.MEAN, a.LO, a.HI, SUM((r.VALUE - a.MEAN) * (r.VALUE - a.MEAN)) AS SS FROM r "
        # Join the two parts and pass the values.
        "JOIN a ON a.PARAM_ID = r.PARAM_ID AND a.PRODUCT_KEY = r.PRODUCT_KEY GROUP BY a.PARAM_ID, a.PRODUCT_KEY, a.N, a.MEAN, a.LO, a.HI", params)


# Define an async function that fetches the readings of a machine.
async def fetch_readings_of_machine(machine_id: Any, t_from, t_to, good_codes) -> FrameResult:
    # Describe the columns.
    """Read only: the readings of a machine in the period (PARAM_ID, PRODUCT_KEY, VALUE)."""
    # Build the readings query.
    sql, params = _machine_readings(machine_id, t_from, t_to, good_codes)
    # Run it and return the result.
    return await fetch_frame(sql, params)
