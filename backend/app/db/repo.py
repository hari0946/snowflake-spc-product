"""The ONLY module that imports snowflake.connector.

- Inside SPCS (token file present): OAuth with the session token, re-read for every NEW connection.
- Local development: password or key-pair from environment variables.
- Blocking calls run via run_in_threadpool over a small connection pool.
- Parameters use the connector's default %(name)s style; results via fetch_pandas_all().
- SQL here is SELECT / INSERT / UPDATE / DELETE only (filter and sort; no statistics).
"""
import asyncio
import contextvars
import json
import os
import queue
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Callable, Iterator, Sequence

import pandas as pd
import snowflake.connector
from cryptography.hazmat.primitives import serialization
from fastapi.concurrency import run_in_threadpool

from app.config import get_settings
from app.errors import PreconditionFailed

TOKEN_PATH = "/snowflake/session/token"


class DataExists(PreconditionFailed):
    """409: some (MACHINE_ID, TAG) already has uploaded rows and replace was not requested."""

    def __init__(self, pairs: list[tuple[str, str]]) -> None:
        super().__init__("DATA_EXISTS", f"Uploaded readings already exist for {pairs}; send replace=true to reload them")



@dataclass(frozen=True)
class FrameResult:
    frame: pd.DataFrame
    query_id: str


@dataclass(frozen=True)
class ExecResult:
    rowcount: int
    query_id: str


@dataclass(frozen=True)
class DictResult:
    row: dict[str, Any] | None  # None when the object does not exist (the route decides 404)
    query_id: str


@dataclass(frozen=True)
class MsaStudyResult:
    study: dict[str, Any] | None
    readings: pd.DataFrame
    query_id: str  # last query run (readings query; study query if the study does not exist)


@dataclass(frozen=True)
class InsertLimitsResult:
    limit_id: int | None
    query_id: str


@dataclass(frozen=True)
class SignalsWriteResult:
    inserted: int
    deleted: int
    skipped_existing: int
    query_id: str  # last data statement of the transaction


def in_spcs() -> bool:
    return os.path.exists(TOKEN_PATH)


def _warehouse() -> str:
    """Warehouse from APP_CONFIG.warehouse. Locally, when APP_CONFIG is absent or has no 'warehouse',
    SNOWFLAKE_WAREHOUSE is used instead. Inside SPCS APP_CONFIG.warehouse is required."""
    cfg = json.loads(os.environ["APP_CONFIG"]) if "APP_CONFIG" in os.environ else {}
    if cfg.get("warehouse"):
        return cfg["warehouse"]
    if in_spcs():
        raise KeyError("APP_CONFIG.warehouse")
    wh = get_settings().snowflake_warehouse
    if not wh:
        raise KeyError("APP_CONFIG.warehouse or SNOWFLAKE_WAREHOUSE")
    return wh


def _private_key_der(path: str, passphrase: str | None) -> bytes:
    with open(path, "rb") as f:
        key = serialization.load_pem_private_key(
            f.read(), password=passphrase.encode() if passphrase else None
        )
    return key.private_bytes(
        encoding=serialization.Encoding.DER,
        format=serialization.PrivateFormat.PKCS8,
        encryption_algorithm=serialization.NoEncryption(),
    )


def get_connection(with_database: bool = True) -> snowflake.connector.SnowflakeConnection:
    """Open a NEW connection. Reads the SPCS token file on every call (it is refreshed)."""
    if in_spcs():
        with open(TOKEN_PATH) as f:
            token = f.read()
        kwargs: dict[str, Any] = dict(
            host=os.environ["SNOWFLAKE_HOST"],
            account=os.environ["SNOWFLAKE_ACCOUNT"],
            authenticator="oauth",
            token=token,
            warehouse=_warehouse(),
        )
        if with_database:
            kwargs["database"] = os.environ["SNOWFLAKE_DATABASE"]
            kwargs["schema"] = os.environ["SNOWFLAKE_SCHEMA"]
        return snowflake.connector.connect(**kwargs)

    s = get_settings()
    kwargs = dict(account=s.snowflake_account, user=s.snowflake_user, warehouse=_warehouse())
    if s.snowflake_password:
        kwargs["password"] = s.snowflake_password
    elif s.snowflake_private_key_path:
        kwargs["private_key"] = _private_key_der(
            s.snowflake_private_key_path, s.snowflake_private_key_passphrase
        )
    else:
        raise RuntimeError("Set SNOWFLAKE_PASSWORD or SNOWFLAKE_PRIVATE_KEY_PATH for local runs")
    if s.snowflake_role:
        kwargs["role"] = s.snowflake_role
    if with_database:
        kwargs["database"] = s.spc_database
        kwargs["schema"] = s.spc_schema
    return snowflake.connector.connect(**kwargs)


class _Pool:
    """Small bounded pool. Connections older than max_age are replaced (fresh token read)."""

    def __init__(self, size: int, max_age: float) -> None:
        self._idle: queue.LifoQueue = queue.LifoQueue()
        self._slots = threading.BoundedSemaphore(size)
        self._max_age = max_age

    def _take(self):
        while True:
            try:
                conn, born = self._idle.get_nowait()
            except queue.Empty:
                return get_connection(), time.monotonic()
            if time.monotonic() - born > self._max_age:
                _close(conn)
                continue
            return conn, born

    @contextmanager
    def connection(self) -> Iterator[snowflake.connector.SnowflakeConnection]:
        self._slots.acquire()
        conn = born = None
        try:
            conn, born = self._take()
            yield conn
        except snowflake.connector.errors.ProgrammingError:
            raise  # bad SQL, connection is still healthy
        except BaseException:
            _close(conn)
            conn = None
            raise
        finally:
            if conn is not None:
                self._idle.put((conn, born))
            self._slots.release()

    def close(self) -> None:
        while True:
            try:
                conn, _ = self._idle.get_nowait()
            except queue.Empty:
                return
            _close(conn)


def _close(conn: Any) -> None:
    if conn is None:
        return
    try:
        conn.close()
    except Exception:
        pass


_pool: _Pool | None = None
_pool_lock = threading.Lock()


def _get_pool() -> _Pool:
    global _pool
    with _pool_lock:
        if _pool is None:
            s = get_settings() if not in_spcs() else None
            size = int(os.environ.get("DB_POOL_SIZE", s.db_pool_size if s else 4))
            age = float(os.environ.get("DB_CONN_MAX_AGE_SECONDS", s.db_conn_max_age_seconds if s else 900))
            _pool = _Pool(size, age)
        return _pool


def close_pool() -> None:
    global _pool
    with _pool_lock:
        if _pool is not None:
            _pool.close()
            _pool = None


def _fetch_frame(sql: str, params: dict[str, Any] | None) -> FrameResult:
    with _get_pool().connection() as conn:
        cur = conn.cursor()
        try:
            cur.execute(sql, params)
            frame = cur.fetch_pandas_all()
            return FrameResult(frame, cur.sfqid)
        finally:
            cur.close()


def _execute_many(sql: str, rows: Sequence[dict[str, Any]]) -> ExecResult:
    with _get_pool().connection() as conn:
        cur = conn.cursor()
        try:
            cur.executemany(sql, list(rows))
            return ExecResult(len(rows), cur.sfqid)
        finally:
            cur.close()


_shared_reads: contextvars.ContextVar[dict | None] = contextvars.ContextVar("shared_reads", default=None)


@contextmanager
def shared_reads() -> Iterator[None]:
    """While this is open (one combined request), identical reads are made once and shared, also between reads running at the same time. Everything is
    dropped when it closes: nothing is reused by a later request. Only reads pass through fetch_frame. Never open it around a write."""
    token = _shared_reads.set({})
    try:
        yield
    finally:
        _shared_reads.reset(token)


async def fetch_frame(sql: str, params: dict[str, Any] | None = None) -> FrameResult:
    shared = _shared_reads.get()
    if shared is None:
        return await run_in_threadpool(_fetch_frame, sql, params)
    key = (sql, repr(sorted((params or {}).items())))
    task = shared.get(key)
    if task is None:
        task = shared[key] = asyncio.ensure_future(run_in_threadpool(_fetch_frame, sql, params))
    try:
        result = await asyncio.shield(task)
    except Exception:
        if shared.get(key) is task:                  # a failed read is not reused
            del shared[key]
        raise
    return FrameResult(result.frame.copy(), result.query_id)        # every reader gets its own copy


async def execute_many(sql: str, rows: Sequence[dict[str, Any]]) -> ExecResult:
    return await run_in_threadpool(_execute_many, sql, rows)


# ---- readings -------------------------------------------------------------------------------

async def insert_readings(rows: Sequence[dict[str, Any]]) -> ExecResult:
    return await execute_many(
        "INSERT INTO READINGS (SENSOR_ID, MEASURED_AT, VALUE, SUBGROUP_ID) "
        "VALUES (%(sensor_id)s, %(measured_at)s, %(value)s, %(subgroup_id)s)",
        rows,
    )


async def select_readings(sensor_id: str, limit: int) -> FrameResult:
    return await fetch_frame(
        "SELECT READING_ID, SENSOR_ID, MEASURED_AT, VALUE, SUBGROUP_ID, INGESTED_AT "
        "FROM READINGS WHERE SENSOR_ID = %(sensor_id)s ORDER BY MEASURED_AT DESC LIMIT %(limit)s",
        {"sensor_id": sensor_id, "limit": limit},
    )


def _utc_naive(ts: Any) -> Any:
    """TIMESTAMP_NTZ columns hold UTC: aware datetimes are converted, naive ones are taken as UTC."""
    if isinstance(ts, datetime) and ts.tzinfo is not None:
        return ts.astimezone(timezone.utc).replace(tzinfo=None)
    return ts


def _row_dict(frame: pd.DataFrame) -> dict[str, Any] | None:
    if len(frame) == 0:
        return None
    return frame.iloc[[0]].astype(object).where(frame.iloc[[0]].notna(), None).iloc[0].to_dict()


async def _fetch_row(sql: str, params: dict[str, Any]) -> DictResult:
    res = await fetch_frame(sql, params)
    return DictResult(_row_dict(res.frame), res.query_id)


def _run_transaction(work: Callable[[Any], tuple[Any, str]]) -> Any:
    """BEGIN ... COMMIT on one pooled connection; ROLLBACK on any error.
    `work(cursor)` returns (result, last_data_statement_query_id)."""
    with _get_pool().connection() as conn:
        cur = conn.cursor()
        try:
            cur.execute("BEGIN")
            try:
                result = work(cur)
                cur.execute("COMMIT")
                return result
            except BaseException:
                try:
                    cur.execute("ROLLBACK")
                except Exception:
                    pass
                raise
        finally:
            cur.close()


# ---- reads ----------------------------------------------------------------------------------

_MEASUREMENT_COLS = (
    "MEASUREMENT_ID, PARAM_ID, MACHINE_ID, PRODUCT_ID, MEASURED_AT, SUBGROUP_ID, "
    "SEQ_IN_SUBGROUP, LOT_ID, VALUE, QUALITY"
)
_INSPECTION_COLS = (
    "INSPECTION_ID, PARAM_ID, INSPECTED_AT, SAMPLE_SIZE, DEFECTIVES, DEFECTS, OPPORTUNITIES, UNITS"
)


def _window_filter(alias: str, machine_id: Any, product_id: Any, t_from: Any, t_to: Any, param_id: Any):
    sql = (
        f"{alias}PARAM_ID = %(param_id)s AND {alias}MEASURED_AT >= %(t_from)s "
        f"AND {alias}MEASURED_AT < %(t_to)s"
    )
    params: dict[str, Any] = {"param_id": param_id, "t_from": _utc_naive(t_from), "t_to": _utc_naive(t_to)}
    if machine_id is not None:
        sql += f" AND {alias}MACHINE_ID = %(machine_id)s"
        params["machine_id"] = machine_id
    if product_id is not None:
        sql += f" AND {alias}PRODUCT_ID = %(product_id)s"
        params["product_id"] = product_id
    return sql, params


async def fetch_measurements(
    param_id: Any,
    from_ts: datetime,
    to_ts: datetime,
    machine_id: Any = None,
    product_id: Any = None,
    limit: int | None = None,
) -> FrameResult:
    """MEASURED_AT >= from_ts and < to_ts, ORDER BY MEASURED_AT, MEASUREMENT_ID.
    `limit` is optional; callers that enforce MAX_ROWS pass MAX_ROWS + 1."""
    where, params = _window_filter("", machine_id, product_id, from_ts, to_ts, param_id)
    sql = f"SELECT {_MEASUREMENT_COLS} FROM V_MEASUREMENT WHERE {where} ORDER BY MEASURED_AT, MEASUREMENT_ID"
    if limit is not None:
        sql += " LIMIT %(limit)s"
        params["limit"] = limit
    return await fetch_frame(sql, params)


# PREVIEW records: counts or machine stops a person types for ONE read. While that request runs they are what the read returns; no row is read or written.
_preview_inspections: contextvars.ContextVar = contextvars.ContextVar("preview_inspections", default=None)
_preview_events: contextvars.ContextVar = contextvars.ContextVar("preview_events", default=None)


@contextmanager
def preview_inspections(param_id: int, rows: list[dict]):
    """`rows`: sample_size, defectives, defects, opportunities, units (the last four may be None)."""
    frame = pd.DataFrame([{"INSPECTION_ID": i + 1, "PARAM_ID": param_id, "INSPECTED_AT": pd.Timestamp("1970-01-01") + pd.Timedelta(minutes=i), "SAMPLE_SIZE": r["sample_size"],
                           "DEFECTIVES": r.get("defectives"), "DEFECTS": r.get("defects"), "OPPORTUNITIES": r.get("opportunities"), "UNITS": r.get("units")} for i, r in enumerate(rows)])
    for c in ("SAMPLE_SIZE", "DEFECTIVES", "DEFECTS", "OPPORTUNITIES", "UNITS"):
        frame[c] = frame[c].astype("float64")
    token = _preview_inspections.set((param_id, frame))
    try:
        yield
    finally:
        _preview_inspections.reset(token)


@contextmanager
def preview_events(machine_id: str, events: list[tuple]):
    """`events`: (event_type, started_at, ended_at or None)."""
    frame = pd.DataFrame([(i + 1, machine_id, kind, start, end, None) for i, (kind, start, end) in enumerate(events)],
                         columns=["EVENT_ID", "MACHINE_ID", "EVENT_TYPE", "STARTED_AT", "ENDED_AT", "NOTE"])
    token = _preview_events.set((machine_id, frame))
    try:
        yield
    finally:
        _preview_events.reset(token)


async def fetch_inspections(
    param_id: Any, from_ts: datetime, to_ts: datetime, limit: int | None = None
) -> FrameResult:
    """INSPECTED_AT >= from_ts and < to_ts, ORDER BY INSPECTED_AT, INSPECTION_ID.
    V_INSPECTION has no machine or product column, so there is no such filter."""
    preview = _preview_inspections.get()
    if preview is not None and preview[0] == param_id:
        return FrameResult(preview[1].copy(), "preview")
    params: dict[str, Any] = {"param_id": param_id, "t_from": _utc_naive(from_ts), "t_to": _utc_naive(to_ts)}
    sql = (
        f"SELECT {_INSPECTION_COLS} FROM V_INSPECTION WHERE PARAM_ID = %(param_id)s "
        "AND INSPECTED_AT >= %(t_from)s AND INSPECTED_AT < %(t_to)s ORDER BY INSPECTED_AT, INSPECTION_ID"
    )
    if limit is not None:
        sql += " LIMIT %(limit)s"
        params["limit"] = limit
    return await fetch_frame(sql, params)


async def fetch_defect_classes(param_id: Any) -> FrameResult:
    """DIM_DEFECT_CLASS rows of a parameter: DEFECT_CLASS_ID, NAME, WEIGHT."""
    return await fetch_frame("SELECT DEFECT_CLASS_ID, NAME, WEIGHT FROM DIM_DEFECT_CLASS WHERE PARAM_ID = %(param_id)s ORDER BY DEFECT_CLASS_ID",
                             {"param_id": param_id})


async def fetch_defect_counts(param_id: Any, from_ts: datetime, to_ts: datetime) -> FrameResult:
    """Per-class defect counts (INSPECTION_ID, DEFECT_CLASS_ID, DEFECT_COUNT) of the inspections in [from_ts, to_ts)."""
    return await fetch_frame(
        "SELECT d.INSPECTION_ID, d.DEFECT_CLASS_ID, d.DEFECT_COUNT FROM INSPECTION_DEFECT_COUNT d "
        "JOIN V_INSPECTION i ON i.INSPECTION_ID = d.INSPECTION_ID WHERE i.PARAM_ID = %(param_id)s "
        "AND i.INSPECTED_AT >= %(t_from)s AND i.INSPECTED_AT < %(t_to)s ORDER BY d.INSPECTION_ID, d.DEFECT_CLASS_ID",
        {"param_id": param_id, "t_from": _utc_naive(from_ts), "t_to": _utc_naive(to_ts)})


async def select_exclusion_ids(
    param_id: Any, t_from: Any, t_to: Any, machine_id: Any, product_id: Any
) -> FrameResult:
    where, params = _window_filter("m.", machine_id, product_id, t_from, t_to, param_id)
    return await fetch_frame(
        "SELECT e.MEASUREMENT_ID FROM CTRL_EXCLUSION e "
        f"JOIN V_MEASUREMENT m ON m.MEASUREMENT_ID = e.MEASUREMENT_ID WHERE {where}",
        params,
    )


async def fetch_parameter_catalog() -> FrameResult:
    """Read only: every parameter with, per PRODUCT_ID in V_MEASUREMENT, the first and last reading time and the number of readings (all qualities). A parameter without
    readings gives one row with NULL product, times and count. It selects only columns every released schema has."""
    return await fetch_frame(
        "SELECT p.PARAM_ID, p.MACHINE_ID, p.TAG, p.UOM, m.PRODUCT_ID, m.FIRST_AT, m.LAST_AT, m.N_READINGS FROM DIM_PARAMETER p "
        "LEFT JOIN (SELECT PARAM_ID, PRODUCT_ID, MIN(MEASURED_AT) AS FIRST_AT, MAX(MEASURED_AT) AS LAST_AT, COUNT(*) AS N_READINGS FROM V_MEASUREMENT "
        "WHERE PARAM_ID IS NOT NULL GROUP BY PARAM_ID, PRODUCT_ID) m ON m.PARAM_ID = p.PARAM_ID "
        "ORDER BY p.MACHINE_ID, p.TAG, p.PARAM_ID, m.PRODUCT_ID", {})


# Specification limits a person TYPES for one read: they exist only while that request runs, for that one parameter, and are never written.
_typed_limits: contextvars.ContextVar = contextvars.ContextVar("typed_limits", default=None)


@contextmanager
def typed_limits(param_id: int, limits: dict):
    """`limits`: any of LSL, USL, TARGET, RESOLUTION. A value that is not given stays as stored. Nested uses add parameters."""
    given = {k: v for k, v in limits.items() if v is not None}
    outer = _typed_limits.get() or {}
    token = _typed_limits.set({**outer, param_id: given} if given else (outer or None))
    try:
        yield
    finally:
        _typed_limits.reset(token)


async def fetch_parameter(param_id: Any) -> DictResult:
    result = await _stored_parameter(param_id)
    typed = _typed_limits.get()
    if typed is not None and result.row is not None and param_id in typed:
        return DictResult({**result.row, **typed[param_id]}, result.query_id)
    return result


async def _stored_parameter(param_id: Any) -> DictResult:
    return await _fetch_row(
        "SELECT PARAM_ID, MACHINE_ID, TAG, UOM, LSL, USL, TARGET, RESOLUTION, IS_ONE_SIDED, IS_CONTROL_MATERIAL, EXPECTED_DRIFT, IS_CUSTOMER_CRITICAL "
        "FROM DIM_PARAMETER WHERE PARAM_ID = %(param_id)s",
        {"param_id": param_id},
    )


async def update_parameter_spec(param_id: int, lsl: float | None, usl: float | None, target: float | None) -> DictResult:
    """The specification of a parameter (DIM_PARAMETER): bound parameters, one parameter per call."""
    def work(cur):
        cur.execute("UPDATE DIM_PARAMETER SET LSL = %(lsl)s, USL = %(usl)s, TARGET = %(target)s WHERE PARAM_ID = %(param_id)s",
                    {"lsl": lsl, "usl": usl, "target": target, "param_id": param_id})
        # Snowflake does not enforce that PARAM_ID is unique. Anything but exactly one changed row is rolled back.
        if int(cur.rowcount or 0) != 1:
            raise PreconditionFailed("PARAM_ID_NOT_UNIQUE", f"The change would affect {int(cur.rowcount or 0)} parameter rows instead of one. Nothing was saved. Ask your database "
                                     "administrator to check the parameter numbering.", param_id=param_id, rows=int(cur.rowcount or 0))
        return DictResult({"updated": 1}, cur.sfqid), cur.sfqid
    return await run_in_threadpool(lambda: _run_transaction(work)[0])


async def update_parameter_flags(param_id: int, changes: dict) -> DictResult:
    """Set the boolean flags of a parameter (bound values; the column names come from a fixed allow-list)."""
    allowed = ("IS_CONTROL_MATERIAL", "EXPECTED_DRIFT", "IS_CUSTOMER_CRITICAL")
    cols = [c for c in changes if c in allowed]
    if not cols:
        raise ValueError("no known flag")

    def work(cur):
        sets = ", ".join(f"{c} = %({c.lower()})s" for c in cols)
        cur.execute(f"UPDATE DIM_PARAMETER SET {sets} WHERE PARAM_ID = %(param_id)s", {**{c.lower(): bool(changes[c]) for c in cols}, "param_id": param_id})
        return DictResult({"updated": int(cur.rowcount or 0)}, cur.sfqid), cur.sfqid
    return await run_in_threadpool(lambda: _run_transaction(work)[0])


# A PREVIEW chart exists only while one request runs: its settings come from that request and no row is read or written. Its id can never be a stored one.
PREVIEW_CHART_ID = -1
_preview_chart: contextvars.ContextVar = contextvars.ContextVar("preview_chart", default=None)


@contextmanager
def preview_chart(row: dict):
    token = _preview_chart.set({**row, "CHART_ID": PREVIEW_CHART_ID})
    try:
        yield
    finally:
        _preview_chart.reset(token)


_preview_limits: contextvars.ContextVar = contextvars.ContextVar("preview_limits", default=None)
_LIMIT_COLUMNS = ["LIMIT_ID", "CHART_ID", "CL", "UCL", "LCL", "SIGMA", "SIGMA_METHOD", "N_POINTS", "LIMIT_SOURCE", "VALID_FROM", "VALID_TO", "LOCKED_BY", "LOCKED_AT",
                  "CONSTANTS_VERSION", "SOURCE_QUERY_ID", "BASELINE_FROM", "BASELINE_TO"]


@contextmanager
def preview_limits():
    """While open, limits 'frozen' for the temporary preview chart are kept in memory (insert_limits appends here, fetch_limits reads from here): nothing is
    written to the database."""
    token = _preview_limits.set([])
    try:
        yield
    finally:
        _preview_limits.reset(token)


async def fetch_chart(chart_id: Any) -> DictResult:
    preview = _preview_chart.get()
    if preview is not None and chart_id == PREVIEW_CHART_ID:
        return DictResult(dict(preview), "preview")
    return await _fetch_row(
        "SELECT CHART_ID, PARAM_ID, CHART_TYPE, SUBGROUP_MODE, SUBGROUP_SIZE, SUBGROUP_SECONDS, RULE_SET, "
        "BASELINE_FROM, BASELINE_TO, LAMBDA, EWMA_L, CUSUM_K, CUSUM_H, IS_ACTIVE, IS_CRITICAL, MACHINE_ID, PRODUCT_ID "
        "FROM CTRL_CHART_CONFIG WHERE CHART_ID = %(chart_id)s",
        {"chart_id": chart_id},
    )


async def fetch_limits(chart_id: Any, from_ts: datetime, to_ts: datetime) -> FrameResult:
    """Limit rows whose [VALID_FROM, VALID_TO) overlaps [from_ts, to_ts); NULL VALID_TO is open-ended."""
    kept = _preview_limits.get()
    if kept is not None and chart_id == PREVIEW_CHART_ID:
        frame = pd.DataFrame(kept, columns=_LIMIT_COLUMNS)
        if len(frame):
            lo, hi = pd.Timestamp(_utc_naive(from_ts)), pd.Timestamp(_utc_naive(to_ts))
            frame = frame[(pd.to_datetime(frame["VALID_FROM"]) < hi) & (frame["VALID_TO"].isna() | (pd.to_datetime(frame["VALID_TO"]) > lo))].reset_index(drop=True)
        return FrameResult(frame, "preview")
    return await fetch_frame(
        "SELECT LIMIT_ID, CHART_ID, CL, UCL, LCL, SIGMA, SIGMA_METHOD, N_POINTS, LIMIT_SOURCE, VALID_FROM, "
        "VALID_TO, LOCKED_BY, LOCKED_AT, CONSTANTS_VERSION, SOURCE_QUERY_ID, BASELINE_FROM, BASELINE_TO FROM CTRL_LIMITS "
        "WHERE CHART_ID = %(chart_id)s AND VALID_FROM < %(t_to)s "
        "AND (VALID_TO IS NULL OR VALID_TO > %(t_from)s) ORDER BY VALID_FROM, LIMIT_ID",
        {"chart_id": chart_id, "t_from": _utc_naive(from_ts), "t_to": _utc_naive(to_ts)},
    )


async def fetch_events(machine_id: Any, from_ts: datetime, to_ts: datetime) -> FrameResult:
    """Events overlapping the window: STARTED_AT < to_ts and (ENDED_AT is NULL or ENDED_AT >= from_ts)."""
    preview = _preview_events.get()
    if preview is not None and preview[0] == machine_id:
        f = preview[1]
        inside = (pd.to_datetime(f["STARTED_AT"]) < pd.Timestamp(_utc_naive(to_ts))) & (f["ENDED_AT"].isna() | (pd.to_datetime(f["ENDED_AT"]) >= pd.Timestamp(_utc_naive(from_ts))))
        return FrameResult(f[inside].sort_values(["STARTED_AT", "EVENT_ID"]).reset_index(drop=True), "preview")
    return await fetch_frame(
        "SELECT EVENT_ID, MACHINE_ID, EVENT_TYPE, STARTED_AT, ENDED_AT, NOTE FROM V_EVENT "
        "WHERE MACHINE_ID = %(machine_id)s AND STARTED_AT < %(t_to)s "
        "AND (ENDED_AT IS NULL OR ENDED_AT >= %(t_from)s) ORDER BY STARTED_AT, EVENT_ID",
        {"machine_id": machine_id, "t_from": _utc_naive(from_ts), "t_to": _utc_naive(to_ts)},
    )


# A PREVIEW gauge study exists only while one request runs: its readings come from that request and no row is read or written. Its id can never be stored.
PREVIEW_STUDY_ID = -1
_preview_study: contextvars.ContextVar = contextvars.ContextVar("preview_study", default=None)


@contextmanager
def preview_study(header: dict, readings: list[tuple]):
    """`readings`: (part_no, operator_id, trial_no, value, rating, reference_value), as insert_msa_study takes them."""
    cols = ["STUDY_ID", "PART_NO", "OPERATOR_ID", "TRIAL_NO", "VALUE", "RATING", "REFERENCE_VALUE"]
    frame = pd.DataFrame([(PREVIEW_STUDY_ID, *r) for r in readings], columns=cols).sort_values(["PART_NO", "OPERATOR_ID", "TRIAL_NO"], kind="stable").reset_index(drop=True)
    for c in ("VALUE", "RATING", "REFERENCE_VALUE"):
        frame[c] = frame[c].astype("float64")
    token = _preview_study.set(({**header, "STUDY_ID": PREVIEW_STUDY_ID}, frame))
    try:
        yield
    finally:
        _preview_study.reset(token)


async def fetch_msa_study(study_id: Any) -> MsaStudyResult:
    """Study header plus its readings (ORDER BY PART_NO, OPERATOR_ID, TRIAL_NO)."""
    preview = _preview_study.get()
    if preview is not None and study_id == PREVIEW_STUDY_ID:
        return MsaStudyResult(dict(preview[0]), preview[1].copy(), "preview")
    study = await _fetch_row(
        "SELECT STUDY_ID, PARAM_ID, STUDY_TYPE, STUDY_DATE, N_PARTS, N_OPERATORS, N_TRIALS "
        "FROM MSA_STUDY WHERE STUDY_ID = %(study_id)s",
        {"study_id": study_id},
    )
    cols = ["STUDY_ID", "PART_NO", "OPERATOR_ID", "TRIAL_NO", "VALUE", "RATING", "REFERENCE_VALUE"]
    if study.row is None:
        return MsaStudyResult(None, pd.DataFrame(columns=cols), study.query_id)
    rd = await fetch_frame(
        f"SELECT {', '.join(cols)} FROM FACT_MSA_READING WHERE STUDY_ID = %(study_id)s "
        "ORDER BY PART_NO, OPERATOR_ID, TRIAL_NO",
        {"study_id": study_id},
    )
    return MsaStudyResult(study.row, rd.frame, rd.query_id)


# ---- writes (each in ONE transaction) -------------------------------------------------------

_LIMIT_COLS = (
    "CHART_ID, CL, UCL, LCL, SIGMA, SIGMA_METHOD, N_POINTS, LIMIT_SOURCE, VALID_FROM, VALID_TO, "
    "LOCKED_BY, LOCKED_AT, CONSTANTS_VERSION, SOURCE_QUERY_ID, BASELINE_FROM, BASELINE_TO"
)


def _insert_limits(p: dict[str, Any]) -> InsertLimitsResult:
    only_if_none_open = bool(p.pop("only_if_none_open", False))

    def work(cur):
        values = ("%(chart_id)s, %(cl)s, %(ucl)s, %(lcl)s, %(sigma)s, %(sigma_method)s, %(n_points)s, %(limit_source)s, %(valid_from)s, %(valid_to)s, "
                  "%(locked_by)s, %(locked_at)s, %(constants_version)s, %(source_query_id)s, %(baseline_from)s, %(baseline_to)s")
        if only_if_none_open:      # one statement: of two concurrent freezes only one finds no open frozen row, the other inserts nothing
            cur.execute(f"INSERT INTO CTRL_LIMITS ({_LIMIT_COLS}) SELECT {values} WHERE NOT EXISTS (SELECT 1 FROM CTRL_LIMITS WHERE CHART_ID = %(chart_id)s "
                        "AND VALID_TO IS NULL AND LOCKED_BY IS NOT NULL)", p)
            if (cur.rowcount or 0) == 0:
                return InsertLimitsResult(None, cur.sfqid), cur.sfqid
        else:
            cur.execute(f"INSERT INTO CTRL_LIMITS ({_LIMIT_COLS}) VALUES ({values})", p)
        qid = cur.sfqid
        # Read the new id back inside the same transaction (AUTOINCREMENT has no RETURNING).
        cur.execute(
            "SELECT LIMIT_ID FROM CTRL_LIMITS WHERE CHART_ID = %(chart_id)s "
            "AND EQUAL_NULL(SOURCE_QUERY_ID, %(source_query_id)s) AND EQUAL_NULL(LOCKED_AT, %(locked_at)s) "
            "AND EQUAL_NULL(LOCKED_BY, %(locked_by)s) AND EQUAL_NULL(VALID_FROM, %(valid_from)s) "
            "ORDER BY LIMIT_ID DESC LIMIT 1",
            p,
        )
        row = cur.fetchone()
        return InsertLimitsResult(int(row[0]), qid), qid

    return _run_transaction(work)[0]


async def insert_limits(
    *,
    chart_id: int,
    cl: float | None,
    ucl: float | None,
    lcl: float | None,
    sigma: float | None,
    sigma_method: str | None,
    n_points: int | None,
    limit_source: str | None,
    valid_from: datetime | None,
    valid_to: datetime | None,
    locked_by: str | None,
    locked_at: datetime | None,
    constants_version: str | None,
    source_query_id: str | None,
    baseline_from: datetime | None = None,
    baseline_to: datetime | None = None,
    only_if_none_open: bool = False,
) -> InsertLimitsResult:
    """Append of one CTRL_LIMITS row (older rows are not closed here). baseline_from / baseline_to: the window the limits were computed from, stored on
    the row so the limits can be traced to their data. only_if_none_open: insert only when the chart has no open frozen row (limit_id None when it had one:
    the loser of two concurrent freezes)."""
    kept = _preview_limits.get()
    if kept is not None and chart_id == PREVIEW_CHART_ID:           # a preview: kept in memory, never written
        kept.append({"LIMIT_ID": len(kept) + 1, "CHART_ID": chart_id, "CL": cl, "UCL": ucl, "LCL": lcl, "SIGMA": sigma, "SIGMA_METHOD": sigma_method, "N_POINTS": n_points,
                     "LIMIT_SOURCE": limit_source, "VALID_FROM": _utc_naive(valid_from), "VALID_TO": None if valid_to is None else _utc_naive(valid_to),
                     "LOCKED_BY": locked_by, "LOCKED_AT": _utc_naive(locked_at), "CONSTANTS_VERSION": constants_version, "SOURCE_QUERY_ID": source_query_id,
                     "BASELINE_FROM": _utc_naive(baseline_from), "BASELINE_TO": _utc_naive(baseline_to)})
        return InsertLimitsResult(len(kept), "preview")
    params = dict(
        chart_id=chart_id, cl=cl, ucl=ucl, lcl=lcl, sigma=sigma, sigma_method=sigma_method,
        n_points=n_points, limit_source=limit_source, valid_from=_utc_naive(valid_from),
        valid_to=_utc_naive(valid_to), locked_by=locked_by, locked_at=_utc_naive(locked_at),
        constants_version=constants_version, source_query_id=source_query_id,
        baseline_from=_utc_naive(baseline_from), baseline_to=_utc_naive(baseline_to), only_if_none_open=only_if_none_open,
    )
    return await run_in_threadpool(_insert_limits, params)


_SIGNAL_CHUNK = 100


def _norm(v: Any) -> Any:
    return None if v is None or (not isinstance(v, str) and pd.isna(v)) else v


def _signal_key(point_id: Any, rule_code: Any, side: Any) -> tuple:
    return (int(point_id), _norm(rule_code), _norm(side))


_KEPT_ON_REPLACE = ("ACKNOWLEDGED_BY", "ACKNOWLEDGED_AT", "ACKNOWLEDGE_NOTE", "STATUS", "CAUSE_CODE", "ACTION_TEXT", "VERIFICATION", "CLOSED_BY", "CLOSED_AT")


def signals_after_window_replace(stored: Sequence[dict[str, Any]], records: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """What a window replace by _insert_signals(window=...) WOULD leave in the window, worked out in memory; nothing is read or written.
    `stored` are the chart's stored signals whose point lies in the window, `records` the new evaluation. Same rule as the SQL: one row per new
    (POINT_ID, RULE_CODE, SIDE); the life-cycle fields survive when an old row of that key was acknowledged or had a STATUS; old keys that are not
    detected again are gone. SIGNAL_ID is the stored id of the key, or None for a signal that has never been stored.
    Keep this in step with _insert_signals (tests/test_stability_read_only.py compares the two)."""
    old_ids: dict[tuple, Any] = {}
    kept: dict[tuple, dict[str, Any]] = {}
    for r in stored:
        key = _signal_key(r["POINT_ID"], r["RULE_CODE"], r["SIDE"])
        old_ids.setdefault(key, r["SIGNAL_ID"])
        if _norm(r["ACKNOWLEDGED_BY"]) is not None or _norm(r["STATUS"]) is not None:
            kept[key] = {c: _norm(r[c]) for c in _KEPT_ON_REPLACE}
    out: dict[tuple, dict[str, Any]] = {}
    for r in records:
        key = _signal_key(r["point_id"], r["rule_code"], r["side"])
        if key not in out:
            out[key] = {"SIGNAL_ID": old_ids.get(key), "POINT_ID": key[0], "RULE_CODE": key[1], "SIDE": key[2],
                        **kept.get(key, dict.fromkeys(_KEPT_ON_REPLACE))}
    return list(out.values())


def _insert_signals(chart_id: Any, rows: list[dict[str, Any]], window: tuple[Any, Any, Any] | None) -> SignalsWriteResult:
    # de-duplicate the incoming rows on the key (first one wins)
    seen: dict[tuple, dict[str, Any]] = {}
    for r in rows:
        seen.setdefault(_signal_key(r["point_id"], r["rule_code"], r["side"]), r)
    incoming = list(seen.items())

    def work(cur):
        inc = list(incoming)
        qid = None
        deleted = 0
        existing: set[tuple] = set()
        if window is not None:
            param_id, t_from, t_to = window
            cur.execute(                                   # acknowledgements survive the re-evaluation of the window
                "SELECT POINT_ID, RULE_CODE, SIDE, ACKNOWLEDGED_BY, ACKNOWLEDGED_AT, ACKNOWLEDGE_NOTE, STATUS, CAUSE_CODE, ACTION_TEXT, VERIFICATION, CLOSED_BY, CLOSED_AT, DETECTED_AT "
                "FROM CTRL_SIGNAL WHERE CHART_ID = %(chart_id)s AND POINT_ID IN ("
                "SELECT MEASUREMENT_ID FROM V_MEASUREMENT WHERE PARAM_ID = %(param_id)s "
                "AND MEASURED_AT >= %(t_from)s AND MEASURED_AT < %(t_to)s)",
                {"chart_id": chart_id, "param_id": param_id, "t_from": _utc_naive(t_from), "t_to": _utc_naive(t_to)},
            )
            old = [tuple(r) for r in cur.fetchall()]
            first_seen = {_signal_key(r[0], r[1], r[2]): r[12] for r in old if len(r) > 12 and r[12] is not None}         # a re-evaluation keeps when a signal was first detected
            acks = [r[:12] for r in old if r[3] is not None or r[6] is not None]
            rows_by_key = dict(inc)
            for k, at in first_seen.items():
                if k in rows_by_key:
                    rows_by_key[k] = {**rows_by_key[k], "detected_at": at}
            inc = list(rows_by_key.items())
            cur.execute(
                "DELETE FROM CTRL_SIGNAL WHERE CHART_ID = %(chart_id)s AND POINT_ID IN ("
                "SELECT MEASUREMENT_ID FROM V_MEASUREMENT WHERE PARAM_ID = %(param_id)s "
                "AND MEASURED_AT >= %(t_from)s AND MEASURED_AT < %(t_to)s)",
                {"chart_id": chart_id, "param_id": param_id, "t_from": _utc_naive(t_from), "t_to": _utc_naive(t_to)},
            )
            deleted = cur.rowcount or 0
            qid = cur.sfqid
        elif inc:
            ids = [k[0] for k, _ in inc]
            cur.execute(
                "SELECT POINT_ID, RULE_CODE, SIDE FROM CTRL_SIGNAL WHERE CHART_ID = %(chart_id)s "
                "AND POINT_ID >= %(lo)s AND POINT_ID <= %(hi)s",
                {"chart_id": chart_id, "lo": min(ids), "hi": max(ids)},
            )
            frame = cur.fetch_pandas_all()
            qid = cur.sfqid
            existing = {_signal_key(a, b, c) for a, b, c in frame[["POINT_ID", "RULE_CODE", "SIDE"]].itertuples(index=False)}
        todo = [r for k, r in inc if k not in existing]
        for i in range(0, len(todo), _SIGNAL_CHUNK):
            chunk = todo[i : i + _SIGNAL_CHUNK]
            selects, params = [], {"chart_id": chart_id}
            for j, r in enumerate(chunk):
                selects.append(
                    f"SELECT %(chart_id)s, %(point_id{j})s, %(rule_code{j})s, %(side{j})s, %(severity{j})s, "
                    f"PARSE_JSON(%(pattern{j})s), %(limit_id{j})s, %(detected_at{j})s"
                )
                params.update({
                    f"point_id{j}": int(r["point_id"]), f"rule_code{j}": r["rule_code"], f"side{j}": r["side"],
                    f"severity{j}": r["severity"],
                    f"pattern{j}": json.dumps([int(x) for x in (r.get("pattern_point_ids") or [])]),
                    f"limit_id{j}": r["limit_id"], f"detected_at{j}": _utc_naive(r["detected_at"]),
                })
            cur.execute(
                "INSERT INTO CTRL_SIGNAL (CHART_ID, POINT_ID, RULE_CODE, SIDE, SEVERITY, PATTERN_POINT_IDS, "
                "LIMIT_ID, DETECTED_AT) " + " UNION ALL ".join(selects),
                params,
            )
            qid = cur.sfqid
        if window is not None:
            for pid, code, side, by, at, note, st, cause, act, ver, cby, cat in acks:
                cur.execute(
                    "UPDATE CTRL_SIGNAL SET ACKNOWLEDGED_BY = %(by)s, ACKNOWLEDGED_AT = %(at)s, ACKNOWLEDGE_NOTE = %(note)s, STATUS = %(st)s, CAUSE_CODE = %(cause)s, "
                    "ACTION_TEXT = %(act)s, VERIFICATION = %(ver)s, CLOSED_BY = %(cby)s, CLOSED_AT = %(cat)s "
                    "WHERE CHART_ID = %(chart_id)s AND POINT_ID = %(pid)s AND EQUAL_NULL(RULE_CODE, %(code)s) AND EQUAL_NULL(SIDE, %(side)s)",
                    {"chart_id": chart_id, "pid": int(pid), "code": code, "side": side, "by": by, "at": at, "note": note, "st": st, "cause": cause, "act": act, "ver": ver,
                     "cby": cby, "cat": cat})
        res = SignalsWriteResult(len(todo), deleted, len(inc) - len(todo), qid or "")
        return res, res.query_id

    return _run_transaction(work)[0]


async def insert_signals(
    chart_id: int,
    rows: Sequence[dict[str, Any]],
    window: tuple[Any, datetime, datetime] | None = None,
) -> SignalsWriteResult:
    """Rows are dicts with point_id, rule_code, side, severity, pattern_point_ids, limit_id, detected_at.
    Key = (CHART_ID, POINT_ID, RULE_CODE, SIDE).
    - window=None: read the chart's existing keys over the rows' POINT_ID range and insert only missing ones
      (POINT_ID is a hash, so the range is just a cheap superset filter).
    - window=(param_id, from_ts, to_ts): DELETE the chart's signals whose point lies in that parameter's
      time window [from_ts, to_ts), then INSERT all rows - same transaction. The caller guarantees that
      the rows belong to the window.
    """
    return await run_in_threadpool(_insert_signals, chart_id, list(rows), window)


async def fetch_signals(
    chart_id: Any, param_id: Any, from_ts: datetime, to_ts: datetime, rule_code: str | None = None
) -> FrameResult:
    """Stored signals whose point lies in [from_ts, to_ts); ORDER BY point time, point, rule, side."""
    params: dict[str, Any] = {"chart_id": chart_id, "param_id": param_id,
                              "t_from": _utc_naive(from_ts), "t_to": _utc_naive(to_ts)}
    sql = (
        "SELECT s.SIGNAL_ID, s.POINT_ID, m.MEASURED_AT, s.RULE_CODE, s.SIDE, s.SEVERITY, s.PATTERN_POINT_IDS, "
        "s.LIMIT_ID, s.DETECTED_AT, s.ACKNOWLEDGED_BY, s.ACKNOWLEDGED_AT, s.ACKNOWLEDGE_NOTE, s.STATUS, s.CAUSE_CODE, s.ACTION_TEXT, s.VERIFICATION, s.CLOSED_BY, s.CLOSED_AT FROM CTRL_SIGNAL s JOIN V_MEASUREMENT m ON m.MEASUREMENT_ID = s.POINT_ID "
        "WHERE s.CHART_ID = %(chart_id)s AND m.PARAM_ID = %(param_id)s "
        "AND m.MEASURED_AT >= %(t_from)s AND m.MEASURED_AT < %(t_to)s"
    )
    if rule_code is not None:
        sql += " AND s.RULE_CODE = %(rule_code)s"
        params["rule_code"] = rule_code
    sql += " ORDER BY m.MEASURED_AT, s.POINT_ID, s.RULE_CODE, s.SIDE"
    return await fetch_frame(sql, params)


async def fetch_signal(chart_id: Any, signal_id: Any) -> DictResult:
    """One stored signal of a chart (row None if it does not exist)."""
    return await _fetch_row(
        "SELECT SIGNAL_ID, CHART_ID, POINT_ID, RULE_CODE, SIDE, SEVERITY, ACKNOWLEDGED_BY, ACKNOWLEDGED_AT, ACKNOWLEDGE_NOTE "
        "FROM CTRL_SIGNAL WHERE CHART_ID = %(chart_id)s AND SIGNAL_ID = %(signal_id)s",
        {"chart_id": chart_id, "signal_id": signal_id})


def _acknowledge_signal(chart_id: Any, signal_id: Any, user: str, note: str | None, at: datetime) -> DictResult:
    def work(cur):
        cur.execute(
            "UPDATE CTRL_SIGNAL SET ACKNOWLEDGED_BY = %(u)s, ACKNOWLEDGED_AT = %(at)s, ACKNOWLEDGE_NOTE = %(n)s, STATUS = COALESCE(STATUS, 'acknowledged') "
            "WHERE CHART_ID = %(c)s AND SIGNAL_ID = %(s)s AND ACKNOWLEDGED_BY IS NULL",
            {"u": user, "at": _utc_naive(at), "n": note, "c": chart_id, "s": signal_id})
        qid = cur.sfqid
        return DictResult({"updated": cur.rowcount or 0}, qid), qid
    return _run_transaction(work)[0]


async def acknowledge_signal(chart_id: Any, signal_id: Any, user: str, note: str | None, at: datetime) -> DictResult:
    """Record who acknowledged a signal and when; only an unacknowledged signal is updated (row {'updated': 0|1})."""
    return await run_in_threadpool(_acknowledge_signal, chart_id, signal_id, user, note, at)


def _insert_audit(p: dict[str, Any]) -> DictResult:
    def work(cur):
        cur.execute(
            "INSERT INTO AUDIT_LOG (EVENT_AT, ACTOR, ACTOR_ROLE, ACTION, ENTITY_TYPE, ENTITY_ID, DETAILS, QUERY_ID) "
            "SELECT %(event_at)s, %(actor)s, %(role)s, %(action)s, %(entity_type)s, %(entity_id)s, PARSE_JSON(%(details)s), %(query_id)s", p)
        qid = cur.sfqid
        return DictResult({"audited": True}, qid), qid
    return _run_transaction(work)[0]


async def insert_audit(*, actor: str | None, role: str | None, action: str, entity_type: str, entity_id: Any,
                       details: dict[str, Any] | None = None, query_id: str | None = None) -> DictResult:
    """Append one AUDIT_LOG row (who, role, what, on which entity, with which facts, and the query id of the write it describes)."""
    params = dict(event_at=_utc_naive(datetime.now(timezone.utc)), actor=actor, role=role, action=action, entity_type=entity_type,
                  entity_id=None if entity_id is None else str(entity_id), details=json.dumps(details or {}, default=str), query_id=query_id)
    return await run_in_threadpool(_insert_audit, params)


async def fetch_chart_rules(chart_id: Any) -> FrameResult:
    """CTRL_CHART_RULE rows of a chart (used for rule_set 'CUSTOM')."""
    preview = _preview_chart.get()
    if preview is not None and chart_id == PREVIEW_CHART_ID:         # the temporary chart of a preview has only the rules the request gave it
        return FrameResult(pd.DataFrame(preview.get("RULES") or [], columns=["RULE_CODE", "ENABLED", "PARAMS"]), "preview")
    return await fetch_frame(
        "SELECT RULE_CODE, ENABLED, PARAMS FROM CTRL_CHART_RULE WHERE CHART_ID = %(chart_id)s ORDER BY RULE_CODE",
        {"chart_id": chart_id},
    )


@dataclass(frozen=True)
class InsertChartResult:
    chart_id: int
    query_id: str


def _insert_chart(p: dict[str, Any]) -> InsertChartResult:
    def work(cur):
        cur.execute(
            "INSERT INTO CTRL_CHART_CONFIG (PARAM_ID, CHART_TYPE, SUBGROUP_MODE, SUBGROUP_SIZE, SUBGROUP_SECONDS, "
            "RULE_SET, BASELINE_FROM, BASELINE_TO, LAMBDA, EWMA_L, CUSUM_K, CUSUM_H, MACHINE_ID, PRODUCT_ID) VALUES (%(param_id)s, "
            "%(chart_type)s, %(subgroup_mode)s, %(subgroup_size)s, %(subgroup_seconds)s, %(rule_set)s, "
            "%(baseline_from)s, %(baseline_to)s, %(lambda_)s, %(ewma_l)s, %(cusum_k)s, %(cusum_h)s, %(machine_id)s, %(product_id)s)",
            p,
        )
        qid = cur.sfqid
        cur.execute(
            "SELECT CHART_ID FROM CTRL_CHART_CONFIG WHERE PARAM_ID = %(param_id)s AND CHART_TYPE = %(chart_type)s "
            "AND RULE_SET = %(rule_set)s AND EQUAL_NULL(SUBGROUP_MODE, %(subgroup_mode)s) "
            "AND EQUAL_NULL(SUBGROUP_SIZE, %(subgroup_size)s) AND EQUAL_NULL(SUBGROUP_SECONDS, %(subgroup_seconds)s) "
            "AND EQUAL_NULL(BASELINE_FROM, %(baseline_from)s) AND EQUAL_NULL(BASELINE_TO, %(baseline_to)s) "
            "ORDER BY CHART_ID DESC LIMIT 1",
            p,
        )
        return InsertChartResult(int(cur.fetchone()[0]), qid), qid

    return _run_transaction(work)[0]


async def insert_chart(
    *, param_id: int, chart_type: str, subgroup_mode: str, subgroup_size: int | None,
    subgroup_seconds: int | None, rule_set: str, baseline_from: datetime | None,
    baseline_to: datetime | None, lambda_: float | None, ewma_l: float | None,
    cusum_k: float | None, cusum_h: float | None, machine_id: str | None = None, product_id: str | None = None,
) -> InsertChartResult:
    params = dict(
        param_id=param_id, chart_type=chart_type, subgroup_mode=subgroup_mode, subgroup_size=subgroup_size,
        subgroup_seconds=subgroup_seconds, rule_set=rule_set, baseline_from=_utc_naive(baseline_from),
        baseline_to=_utc_naive(baseline_to), lambda_=lambda_, ewma_l=ewma_l, cusum_k=cusum_k, cusum_h=cusum_h,
        machine_id=machine_id, product_id=product_id,
    )
    return await run_in_threadpool(_insert_chart, params)


# ---- CSV upload -----------------------------------------------------------------------------

@dataclass(frozen=True)
class UploadResult:
    rows_loaded: int
    parameters: list[dict[str, Any]]   # [{param_id, machine_id, tag}]
    first_ts: datetime
    last_ts: datetime
    query_id: str


_UPLOAD_CHUNK = 5000


def _upload_readings(rows: list[dict[str, Any]], pairs: list[tuple[str, str]], replace: bool,
                     first_ts: datetime, last_ts: datetime, limits: dict[tuple[str, str], tuple] | None = None, with_lot: bool = False) -> UploadResult:
    limits = limits or {}

    def work(cur):
        existing = []
        for m, t in pairs:
            cur.execute("SELECT COUNT(*) FROM UPLOADED_READINGS WHERE MACHINE_ID = %(m)s AND TAG = %(t)s",
                        {"m": m, "t": t})
            if cur.fetchone()[0]:
                existing.append((m, t))
        if existing and not replace:
            raise DataExists(existing)
        for m, t in existing:
            cur.execute("DELETE FROM UPLOADED_READINGS WHERE MACHINE_ID = %(m)s AND TAG = %(t)s", {"m": m, "t": t})
        added = set()
        for m, t in pairs:
            cur.execute("SELECT COUNT(*) FROM DIM_PARAMETER WHERE MACHINE_ID = %(m)s AND TAG = %(t)s",
                        {"m": m, "t": t})
            lsl, usl, target = limits.get((m, t), (None, None, None))
            if not cur.fetchone()[0]:
                if lsl is None and usl is None and target is None:
                    cur.execute("INSERT INTO DIM_PARAMETER (MACHINE_ID, TAG) VALUES (%(m)s, %(t)s)", {"m": m, "t": t})
                else:                                   # a new measurement is saved with the specification limits the file gives
                    cur.execute("INSERT INTO DIM_PARAMETER (MACHINE_ID, TAG, LSL, USL, TARGET) VALUES (%(m)s, %(t)s, %(lsl)s, %(usl)s, %(tg)s)",
                                {"m": m, "t": t, "lsl": lsl, "usl": usl, "tg": target})
                added.add((m, t))
            elif lsl is not None or usl is not None or target is not None:     # limits of a measurement that exists are changed only by Save limits
                cur.execute("SELECT LSL, USL, TARGET FROM DIM_PARAMETER WHERE MACHINE_ID = %(m)s AND TAG = %(t)s ORDER BY PARAM_ID LIMIT 1", {"m": m, "t": t})
                stored = cur.fetchone()
                same = lambda a, b: (a is None and b is None) or (a is not None and b is not None and float(a) == float(b))      # noqa: E731
                if not all(same(a, b) for a, b in zip((lsl, usl, target), stored)):
                    raise PreconditionFailed("LIMITS_DIFFER", f"{m} / {t} exists already with other specification limits ({stored[0]}, {stored[1]}, target {stored[2]}). "
                                             "Nothing was saved. Change limits only with Save limits on Statistics, or leave the limit columns empty.")
        qid = None
        for i in range(0, len(rows), _UPLOAD_CHUNK):
            if with_lot:
                cur.executemany("INSERT INTO UPLOADED_READINGS (MACHINE_ID, TAG, TS, VALUE, QUALITY, PRODUCT_ID, LOT_ID) "
                                "VALUES (%(m)s, %(t)s, %(ts)s, %(v)s, %(q)s, %(p)s, %(l)s)", rows[i:i + _UPLOAD_CHUNK])
            else:
                cur.executemany(
                    "INSERT INTO UPLOADED_READINGS (MACHINE_ID, TAG, TS, VALUE, QUALITY, PRODUCT_ID) "
                    "VALUES (%(m)s, %(t)s, %(ts)s, %(v)s, %(q)s, %(p)s)", rows[i:i + _UPLOAD_CHUNK])
            qid = cur.sfqid
        params = []
        for m, t in pairs:
            cur.execute("SELECT PARAM_ID FROM DIM_PARAMETER WHERE MACHINE_ID = %(m)s AND TAG = %(t)s "
                        "ORDER BY PARAM_ID LIMIT 1", {"m": m, "t": t})
            params.append({"param_id": int(cur.fetchone()[0]), "machine_id": m, "tag": t})
        # Snowflake numbers PARAM_ID itself and does not enforce that it is unique. A new parameter whose number is already in use would share that
        # parameter's readings, so the whole file is rolled back.
        for p in params:
            if (p["machine_id"], p["tag"]) in added:
                cur.execute("SELECT COUNT(*) FROM DIM_PARAMETER WHERE PARAM_ID = %(id)s", {"id": p["param_id"]})
                if cur.fetchone()[0] > 1:
                    raise PreconditionFailed("PARAM_ID_IN_USE", f"The database gave the new parameter {p['machine_id']} / {p['tag']} the ID {p['param_id']}, which is already "
                                             "in use. Nothing was saved. Ask your database administrator to correct the parameter numbering.", param_id=p["param_id"])
        qid = cur.sfqid
        return UploadResult(len(rows), params, first_ts, last_ts, qid), qid

    return _run_transaction(work)[0]


async def upload_readings(frame: pd.DataFrame, replace: bool = False) -> UploadResult:
    """Insert parsed CSV rows (columns MACHINE_ID, TAG, TS, VALUE, QUALITY) into UPLOADED_READINGS and register
    every new (MACHINE_ID, TAG) in DIM_PARAMETER, in ONE transaction. A (MACHINE_ID, TAG) that already has uploaded
    rows raises DataExists unless replace=True (its old uploaded rows are then deleted first)."""
    pairs = list(frame[["MACHINE_ID", "TAG"]].drop_duplicates().itertuples(index=False, name=None))
    products = frame["PRODUCT_ID"].tolist() if "PRODUCT_ID" in frame.columns else [None] * len(frame)
    with_lot = "LOT_ID" in frame.columns
    lots = frame["LOT_ID"].tolist() if with_lot else [None] * len(frame)
    clean = lambda v: None if v is None or (not isinstance(v, str) and pd.isna(v)) else str(v)       # noqa: E731
    rows = [{"m": r.MACHINE_ID, "t": r.TAG, "ts": r.TS.to_pydatetime(),
             "v": None if pd.isna(r.VALUE) else float(r.VALUE), "q": int(r.QUALITY), "p": clean(p), **({"l": clean(lot)} if with_lot else {})}
            for r, p, lot in zip(frame.itertuples(index=False), products, lots)]
    limits = {}
    if any(c in frame.columns for c in ("LSL", "USL", "TARGET")):
        for (m, t), group in frame.groupby(["MACHINE_ID", "TAG"], sort=False):
            pick = lambda c: None if c not in group.columns or group[c].dropna().empty else float(group[c].dropna().iloc[0])      # noqa: E731
            limits[(m, t)] = (pick("LSL"), pick("USL"), pick("TARGET"))
    return await run_in_threadpool(_upload_readings, rows, pairs, replace,
                                   frame["TS"].min().to_pydatetime(), frame["TS"].max().to_pydatetime(), limits, with_lot)


def _inspections_work(rows: list[dict[str, Any]], pairs: list[tuple[str, str]], first_ts: datetime, last_ts: datetime):
    def work(cur):
        existing = []
        for m, t in pairs:
            cur.execute("SELECT COUNT(*) FROM INSPECTIONS WHERE MACHINE_ID = %(m)s AND TAG = %(t)s", {"m": m, "t": t})
            if cur.fetchone()[0]:
                existing.append((m, t))
        if existing:                                   # inspection records are never replaced or deleted from here
            raise DataExists(existing)
        added = set()
        for m, t in pairs:
            cur.execute("SELECT COUNT(*) FROM DIM_PARAMETER WHERE MACHINE_ID = %(m)s AND TAG = %(t)s", {"m": m, "t": t})
            if not cur.fetchone()[0]:
                cur.execute("INSERT INTO DIM_PARAMETER (MACHINE_ID, TAG) VALUES (%(m)s, %(t)s)", {"m": m, "t": t})
                added.add((m, t))
        for i in range(0, len(rows), _UPLOAD_CHUNK):
            cur.executemany(
                "INSERT INTO INSPECTIONS (MACHINE_ID, TAG, TS, SAMPLE_SIZE, DEFECTIVES, DEFECTS, OPPORTUNITIES) "
                "VALUES (%(m)s, %(t)s, %(ts)s, %(n)s, %(d)s, %(f)s, %(o)s)", rows[i:i + _UPLOAD_CHUNK])
        params = []
        for m, t in pairs:
            cur.execute("SELECT PARAM_ID FROM DIM_PARAMETER WHERE MACHINE_ID = %(m)s AND TAG = %(t)s ORDER BY PARAM_ID LIMIT 1", {"m": m, "t": t})
            params.append({"param_id": int(cur.fetchone()[0]), "machine_id": m, "tag": t})
        for p in params:                               # the same guard as the readings upload: a new parameter must have a number of its own
            if (p["machine_id"], p["tag"]) in added:
                cur.execute("SELECT COUNT(*) FROM DIM_PARAMETER WHERE PARAM_ID = %(id)s", {"id": p["param_id"]})
                if cur.fetchone()[0] > 1:
                    raise PreconditionFailed("PARAM_ID_IN_USE", f"The database gave the new parameter {p['machine_id']} / {p['tag']} the ID {p['param_id']}, which is already "
                                             "in use. Nothing was saved. Ask your database administrator to correct the parameter numbering.", param_id=p["param_id"])
        qid = cur.sfqid
        return UploadResult(len(rows), params, first_ts, last_ts, qid), qid

    return work


def _upload_inspections(rows, pairs, first_ts, last_ts) -> UploadResult:
    return _run_transaction(_inspections_work(rows, pairs, first_ts, last_ts))[0]


async def upload_inspections(frame: pd.DataFrame) -> UploadResult:
    """Insert parsed inspection counts (MACHINE_ID, TAG, TS, SAMPLE_SIZE, DEFECTIVES, DEFECTS, OPPORTUNITIES) into INSPECTIONS and register every new
    (MACHINE_ID, TAG) in DIM_PARAMETER, in ONE transaction. A (MACHINE_ID, TAG) that already has inspection records raises DataExists: nothing is replaced."""
    pairs = list(frame[["MACHINE_ID", "TAG"]].drop_duplicates().itertuples(index=False, name=None))
    cell = lambda v: None if pd.isna(v) else int(v)                # noqa: E731
    rows = [{"m": r.MACHINE_ID, "t": r.TAG, "ts": r.TS.to_pydatetime(), "n": cell(r.SAMPLE_SIZE), "d": cell(r.DEFECTIVES), "f": cell(r.DEFECTS), "o": cell(r.OPPORTUNITIES)}
            for r in frame.itertuples(index=False)]
    return await run_in_threadpool(_upload_inspections, rows, pairs, frame["TS"].min().to_pydatetime(), frame["TS"].max().to_pydatetime())


@dataclass(frozen=True)
class RecordsUploadResult:
    rows_loaded: int
    items: list[str]
    first_ts: datetime
    last_ts: datetime
    query_id: str


def _events_work(rows: list[dict[str, Any]]):
    machines = sorted({r["m"] for r in rows})

    def work(cur):
        for (m, t), group in _grouped(rows, ("m", "t")):
            lo, hi = min(g["s"] for g in group), max(g["s"] for g in group)
            cur.execute("SELECT STARTED_AT FROM FACT_EVENT WHERE MACHINE_ID = %(m)s AND EVENT_TYPE = %(t)s AND STARTED_AT >= %(lo)s AND STARTED_AT <= %(hi)s",
                        {"m": m, "t": t, "lo": lo, "hi": hi})
            have = {pd.Timestamp(x[0]) for x in cur.fetchall()}
            clash = sorted(str(g["s"]) for g in group if pd.Timestamp(g["s"]) in have)
            if clash:                                  # event records are never replaced or deleted from here
                raise PreconditionFailed("DATA_EXISTS", f"Event records already exist for {m} / {t} at {clash[:3]}. Nothing was saved: records are never replaced here.")
        qid = None
        for i in range(0, len(rows), _UPLOAD_CHUNK):
            cur.executemany("INSERT INTO FACT_EVENT (MACHINE_ID, EVENT_TYPE, STARTED_AT, ENDED_AT, NOTE) VALUES (%(m)s, %(t)s, %(s)s, %(e)s, %(n)s)", rows[i:i + _UPLOAD_CHUNK])
            qid = cur.sfqid
        for m in machines:                             # the database numbers EVENT_ID itself and does not enforce that it is unique
            cur.execute("SELECT COUNT(*) - COUNT(DISTINCT EVENT_ID) FROM FACT_EVENT WHERE MACHINE_ID = %(m)s", {"m": m})
            if cur.fetchone()[0] > 0:
                raise PreconditionFailed("EVENT_ID_IN_USE", f"The database gave two events of {m} the same ID. Nothing was saved. Ask your database administrator to correct the event numbering.")
        qid = cur.sfqid
        return RecordsUploadResult(len(rows), [f"{m} / {t}" for (m, t), _ in _grouped(rows, ("m", "t"))], min(r["s"] for r in rows), max(r["s"] for r in rows), qid), qid

    return work


def _upload_events(rows) -> RecordsUploadResult:
    return _run_transaction(_events_work(rows))[0]


def _grouped(rows: list[dict[str, Any]], keys: tuple[str, ...]):
    out: dict[tuple, list] = {}
    for r in rows:
        out.setdefault(tuple(r[k] for k in keys), []).append(r)
    return list(out.items())


async def upload_events(frame: pd.DataFrame) -> RecordsUploadResult:
    """Insert parsed event records (MACHINE_ID, EVENT_TYPE, STARTED_AT, ENDED_AT, NOTE) into FACT_EVENT in ONE transaction. A record with the same machine,
    event type and start time that exists already refuses the whole file (409 DATA_EXISTS): nothing is replaced."""
    rows = [{"m": r.MACHINE_ID, "t": r.EVENT_TYPE, "s": r.STARTED_AT.to_pydatetime(), "e": None if pd.isna(r.ENDED_AT) else r.ENDED_AT.to_pydatetime(), "n": r.NOTE}
            for r in frame.itertuples(index=False)]
    return await run_in_threadpool(_upload_events, rows)


def _defects_work(rows: list[dict[str, Any]]):
    pairs = sorted({(r["m"], r["t"]) for r in rows})

    def work(cur):
        param = {}
        for m, t in pairs:
            cur.execute("SELECT PARAM_ID FROM DIM_PARAMETER WHERE MACHINE_ID = %(m)s AND TAG = %(t)s ORDER BY PARAM_ID LIMIT 1", {"m": m, "t": t})
            found = cur.fetchone()
            if not found:
                raise PreconditionFailed("INSPECTIONS_REQUIRED", f"{m} / {t} has no inspection counts yet. Upload the inspection counts first, then the defect classes. Nothing was saved.")
            param[(m, t)] = int(found[0])
        for (m, t, c), group in _grouped(rows, ("m", "t", "c")):
            p, w = param[(m, t)], group[0]["w"]
            cur.execute("SELECT DEFECT_CLASS_ID, WEIGHT FROM DIM_DEFECT_CLASS WHERE PARAM_ID = %(p)s AND NAME = %(c)s", {"p": p, "c": c})
            have = cur.fetchone()
            if have is None:
                cur.execute("INSERT INTO DIM_DEFECT_CLASS (PARAM_ID, NAME, WEIGHT) VALUES (%(p)s, %(c)s, %(w)s)", {"p": p, "c": c, "w": w})
            elif float(have[1]) != float(w):
                raise PreconditionFailed("DEFECT_WEIGHT_DIFFERS", f"The class {c} of {m} / {t} is already saved with the weight {have[1]}, not {w}. Nothing was saved.")
        for r in rows:
            p = param[(r["m"], r["t"])]
            cur.execute("SELECT COUNT(*) FROM INSPECTION_DEFECT_COUNT d JOIN V_INSPECTION i ON i.INSPECTION_ID = d.INSPECTION_ID "
                        "JOIN DIM_DEFECT_CLASS c ON c.DEFECT_CLASS_ID = d.DEFECT_CLASS_ID WHERE i.PARAM_ID = %(p)s AND i.INSPECTED_AT = %(ts)s AND c.NAME = %(c)s",
                        {"p": p, "ts": r["ts"], "c": r["c"]})
            if cur.fetchone()[0]:
                raise PreconditionFailed("DATA_EXISTS", f"Defect counts already exist for {r['m']} / {r['t']} at {r['ts']} ({r['c']}). Nothing was saved: records are never replaced here.")
        qid = None
        for r in rows:
            cur.execute("INSERT INTO INSPECTION_DEFECT_COUNT (INSPECTION_ID, DEFECT_CLASS_ID, DEFECT_COUNT) SELECT i.INSPECTION_ID, c.DEFECT_CLASS_ID, %(n)s "
                        "FROM V_INSPECTION i JOIN DIM_DEFECT_CLASS c ON c.PARAM_ID = i.PARAM_ID AND c.NAME = %(c)s WHERE i.PARAM_ID = %(p)s AND i.INSPECTED_AT = %(ts)s",
                        {"n": r["n"], "c": r["c"], "p": param[(r["m"], r["t"])], "ts": r["ts"]})
            if cur.rowcount != 1:
                raise PreconditionFailed("INSPECTION_NOT_FOUND", f"There is no inspection of {r['m']} / {r['t']} at {r['ts']} (exactly one is needed). Nothing was saved.")
            qid = cur.sfqid
        for p in param.values():
            cur.execute("SELECT COUNT(*) - COUNT(DISTINCT DEFECT_CLASS_ID) FROM DIM_DEFECT_CLASS WHERE PARAM_ID = %(p)s", {"p": p})
            if cur.fetchone()[0] > 0:
                raise PreconditionFailed("DEFECT_CLASS_ID_IN_USE", "The database gave two defect classes the same ID. Nothing was saved. Ask your database administrator to correct the numbering.")
        qid = cur.sfqid
        return RecordsUploadResult(len(rows), [f"{m} / {t}: {c}" for (m, t, c), _ in _grouped(rows, ("m", "t", "c"))], min(r["ts"] for r in rows), max(r["ts"] for r in rows), qid), qid

    return work


def _upload_defects(rows) -> RecordsUploadResult:
    return _run_transaction(_defects_work(rows))[0]


async def upload_defects(frame: pd.DataFrame) -> RecordsUploadResult:
    """Save defect classes (new ones with their weight) and the per-class defect counts of inspections that exist already, in ONE transaction. Every count must
    find exactly one inspection (same machine, tag and time); counts that exist already refuse the file (409 DATA_EXISTS): nothing is replaced."""
    rows = [{"m": r.MACHINE_ID, "t": r.TAG, "c": r.DEFECT_CLASS, "ts": r.TS.to_pydatetime(), "n": int(r.DEFECT_COUNT), "w": float(r.WEIGHT)} for r in frame.itertuples(index=False)]
    return await run_in_threadpool(_upload_defects, rows)


def _upload_defect_records(inspections, events, defects) -> RecordsUploadResult:
    """The defect file: inspections first (they register the parameter and the inspections the defect counts attach to), then events, then defect classes and
    counts, all in ONE transaction: any refusal saves nothing."""
    def work(cur):
        items, total, qid, firsts, lasts = [], 0, None, [], []
        if inspections is not None:
            res, qid = _inspections_work(*inspections)(cur)
            items += [f"inspections of {p['machine_id']} / {p['tag']}" for p in res.parameters]
            total += res.rows_loaded
            firsts.append(res.first_ts); lasts.append(res.last_ts)
        for label, part in (("events", events), ("defect counts", defects)):
            if part is not None:
                res, qid = (_events_work if label == "events" else _defects_work)(part)(cur)
                items += [f"{label}: {i}" for i in res.items]
                total += res.rows_loaded
                firsts.append(res.first_ts); lasts.append(res.last_ts)
        return RecordsUploadResult(total, items, min(firsts), max(lasts), qid), qid

    return _run_transaction(work)[0]


async def upload_defect_records(inspections: pd.DataFrame | None, events: pd.DataFrame | None, defects: pd.DataFrame | None) -> RecordsUploadResult:
    """Save the three kinds of defect records of one file in ONE transaction (see _upload_defect_records). Each part may be missing."""
    cell = lambda v: None if pd.isna(v) else int(v)                # noqa: E731
    insp = ev = df = None
    if inspections is not None:
        pairs = list(inspections[["MACHINE_ID", "TAG"]].drop_duplicates().itertuples(index=False, name=None))
        rows = [{"m": r.MACHINE_ID, "t": r.TAG, "ts": r.TS.to_pydatetime(), "n": cell(r.SAMPLE_SIZE), "d": cell(r.DEFECTIVES), "f": cell(r.DEFECTS), "o": cell(r.OPPORTUNITIES)}
                for r in inspections.itertuples(index=False)]
        insp = (rows, pairs, inspections["TS"].min().to_pydatetime(), inspections["TS"].max().to_pydatetime())
    if events is not None:
        ev = [{"m": r.MACHINE_ID, "t": r.EVENT_TYPE, "s": r.STARTED_AT.to_pydatetime(), "e": None if pd.isna(r.ENDED_AT) else r.ENDED_AT.to_pydatetime(), "n": r.NOTE}
              for r in events.itertuples(index=False)]
    if defects is not None:
        df = [{"m": r.MACHINE_ID, "t": r.TAG, "c": r.DEFECT_CLASS, "ts": r.TS.to_pydatetime(), "n": int(r.DEFECT_COUNT), "w": float(r.WEIGHT)} for r in defects.itertuples(index=False)]
    return await run_in_threadpool(_upload_defect_records, insp, ev, df)


# ---- accounts and logins (APP_USER, APP_SESSION) -------------------------------------------

async def fetch_account(email: str) -> DictResult:
    return await _fetch_row("SELECT EMAIL, FULL_NAME, PASSWORD_HASH FROM APP_USER WHERE EMAIL = %(e)s", {"e": email})


async def create_account(email: str, name: str, password_hash: str, at: datetime) -> bool:
    """Save a new account; False when the email has one already (nothing is changed). Snowflake does not enforce uniqueness, so the count is checked before and after."""
    def work(cur):
        cur.execute("SELECT COUNT(*) FROM APP_USER WHERE EMAIL = %(e)s", {"e": email})
        if cur.fetchone()[0]:
            return False, cur.sfqid
        cur.execute("INSERT INTO APP_USER (EMAIL, FULL_NAME, PASSWORD_HASH, CREATED_AT) VALUES (%(e)s, %(n)s, %(h)s, %(at)s)",
                    {"e": email, "n": name, "h": password_hash, "at": _utc_naive(at)})
        qid = cur.sfqid
        cur.execute("SELECT COUNT(*) FROM APP_USER WHERE EMAIL = %(e)s", {"e": email})
        if cur.fetchone()[0] != 1:
            raise PreconditionFailed("ACCOUNT_NOT_UNIQUE", "Two accounts were made for this email at the same moment. Nothing was saved: try again.")
        return True, qid
    return await run_in_threadpool(lambda: _run_transaction(work)[0])


async def create_session(token_hash: str, email: str, at: datetime, expires: datetime) -> None:
    def work(cur):
        cur.execute("INSERT INTO APP_SESSION (TOKEN_HASH, EMAIL, CREATED_AT, EXPIRES_AT) VALUES (%(h)s, %(e)s, %(at)s, %(ex)s)",
                    {"h": token_hash, "e": email, "at": _utc_naive(at), "ex": _utc_naive(expires)})
        return None, cur.sfqid
    await run_in_threadpool(lambda: _run_transaction(work))


async def fetch_session(token_hash: str, now: datetime) -> DictResult:
    """The account of a login that has not run out, or no row."""
    return await _fetch_row("SELECT s.EMAIL, u.FULL_NAME FROM APP_SESSION s JOIN APP_USER u ON u.EMAIL = s.EMAIL WHERE s.TOKEN_HASH = %(h)s AND s.EXPIRES_AT > %(now)s",
                            {"h": token_hash, "now": _utc_naive(now)})


async def delete_session(token_hash: str) -> None:
    """Log out: remove this login (only this one)."""
    def work(cur):
        cur.execute("DELETE FROM APP_SESSION WHERE TOKEN_HASH = %(h)s", {"h": token_hash})
        return None, cur.sfqid
    await run_in_threadpool(lambda: _run_transaction(work))


# ---- exclusions (CTRL_EXCLUSION) -----------------------------------------------------------

async def select_exclusion_reasons(
    param_id: Any, t_from: Any, t_to: Any, machine_id: Any, product_id: Any
) -> FrameResult:
    """MEASUREMENT_ID and REASON of every CTRL_EXCLUSION row whose point lies in the window."""
    where, params = _window_filter("m.", machine_id, product_id, t_from, t_to, param_id)
    return await fetch_frame(
        "SELECT e.MEASUREMENT_ID, e.REASON FROM CTRL_EXCLUSION e "
        f"JOIN V_MEASUREMENT m ON m.MEASUREMENT_ID = e.MEASUREMENT_ID WHERE {where}",
        params,
    )


async def fetch_measurement(measurement_id: int) -> DictResult:
    return await _fetch_row(
        "SELECT MEASUREMENT_ID, PARAM_ID, MACHINE_ID, PRODUCT_ID, MEASURED_AT, VALUE, QUALITY FROM V_MEASUREMENT "
        "WHERE MEASUREMENT_ID = %(id)s ORDER BY MEASURED_AT LIMIT 1",
        {"id": measurement_id},
    )


def _set_exclusion(p: dict[str, Any]) -> ExecResult:
    def work(cur):
        cur.execute("DELETE FROM CTRL_EXCLUSION WHERE MEASUREMENT_ID = %(id)s", p)
        cur.execute(
            "INSERT INTO CTRL_EXCLUSION (MEASUREMENT_ID, REASON, EXCLUDED_BY, EXCLUDED_AT) "
            "VALUES (%(id)s, %(reason)s, %(by)s, %(at)s)", p)
        return ExecResult(1, cur.sfqid), cur.sfqid

    return _run_transaction(work)[0]


async def set_exclusion(measurement_id: int, reason: str, excluded_by: str, excluded_at: datetime) -> ExecResult:
    """Record the point as excluded with its documented cause (replaces an existing row), in one transaction."""
    return await run_in_threadpool(_set_exclusion, {"id": measurement_id, "reason": reason, "by": excluded_by,
                                                    "at": _utc_naive(excluded_at)})


def _clear_exclusion(p: dict[str, Any]) -> ExecResult:
    def work(cur):
        cur.execute("DELETE FROM CTRL_EXCLUSION WHERE MEASUREMENT_ID = %(id)s", p)
        return ExecResult(cur.rowcount or 0, cur.sfqid), cur.sfqid

    return _run_transaction(work)[0]


async def clear_exclusion(measurement_id: int) -> ExecResult:
    return await run_in_threadpool(_clear_exclusion, {"id": measurement_id})


# ---- chart design parameters (CTRL_CHART_CONFIG.LAMBDA / EWMA_L) ----------------------------

def _update_chart_config(chart_id: Any, lam: float | None, ewma_l: float | None) -> DictResult:
    def work(cur):
        cur.execute(
            "UPDATE CTRL_CHART_CONFIG SET LAMBDA = COALESCE(%(lam)s, LAMBDA), EWMA_L = COALESCE(%(l)s, EWMA_L) "
            "WHERE CHART_ID = %(id)s", {"id": chart_id, "lam": lam, "l": ewma_l})
        qid = cur.sfqid
        cur.execute("SELECT CHART_ID, LAMBDA, EWMA_L FROM CTRL_CHART_CONFIG WHERE CHART_ID = %(id)s", {"id": chart_id})
        row = cur.fetchone()
        cols = [d[0] for d in cur.description]
        return DictResult(None if row is None else dict(zip(cols, row)), qid), qid
    return _run_transaction(work)[0]


def _replace_chart_rules(chart_id: Any, rule_set: str, rows: list[tuple]) -> DictResult:
    def work(cur):
        cur.execute("UPDATE CTRL_CHART_CONFIG SET RULE_SET = %(rs)s WHERE CHART_ID = %(id)s", {"rs": rule_set, "id": chart_id})
        qid = cur.sfqid
        cur.execute("DELETE FROM CTRL_CHART_RULE WHERE CHART_ID = %(id)s", {"id": chart_id})
        for code, enabled, params in rows:
            cur.execute("INSERT INTO CTRL_CHART_RULE (CHART_ID, RULE_CODE, ENABLED, PARAMS) SELECT %(id)s, %(c)s, %(e)s, PARSE_JSON(%(p)s)",
                        {"id": chart_id, "c": code, "e": enabled, "p": params})
        return DictResult({"CHART_ID": chart_id, "RULE_SET": rule_set}, qid), qid
    return _run_transaction(work)[0]


async def replace_chart_rules(chart_id: Any, rule_set: str, rows: list[tuple]) -> DictResult:
    """Set the chart's RULE_SET and replace its CTRL_CHART_RULE rows (code, enabled, params JSON text or 'null') in one transaction."""
    return await run_in_threadpool(_replace_chart_rules, chart_id, rule_set, rows)


async def update_chart_config(chart_id: Any, lam: float | None, ewma_l: float | None) -> DictResult:
    """Set LAMBDA and / or EWMA_L of a chart (None leaves the column as it is); returns the stored row (row None if no chart)."""
    return await run_in_threadpool(_update_chart_config, chart_id, lam, ewma_l)


# ---- SPC logic: charts of a parameter, signal life cycle, exclusions, reaction plan, limit revisions --------------------------------

_CHART_COLS = ("CHART_ID, PARAM_ID, CHART_TYPE, SUBGROUP_MODE, SUBGROUP_SIZE, SUBGROUP_SECONDS, RULE_SET, BASELINE_FROM, BASELINE_TO, LAMBDA, EWMA_L, "
               "CUSUM_K, CUSUM_H, IS_ACTIVE, IS_CRITICAL, MACHINE_ID, PRODUCT_ID")


async def fetch_chart_catalog() -> FrameResult:
    """Read only: every chart with its parameter, whether it has a frozen limit row, and the first / last time and number of rows of each source a chart
    can be drawn from (readings and inspections of the parameter, events of the machine)."""
    return await fetch_frame(
        "SELECT c.CHART_ID, c.PARAM_ID, c.CHART_TYPE, c.SUBGROUP_MODE, c.SUBGROUP_SIZE, c.RULE_SET, c.IS_ACTIVE, c.MACHINE_ID AS CHART_MACHINE_ID, "
        "c.PRODUCT_ID AS CHART_PRODUCT_ID, p.MACHINE_ID, p.TAG, p.UOM, f.N_FROZEN, "
        "m.FIRST_AT AS M_FIRST_AT, m.LAST_AT AS M_LAST_AT, m.N_ROWS AS M_ROWS, i.FIRST_AT AS I_FIRST_AT, i.LAST_AT AS I_LAST_AT, i.N_ROWS AS I_ROWS, "
        "e.FIRST_AT AS E_FIRST_AT, e.LAST_AT AS E_LAST_AT, e.N_ROWS AS E_ROWS "
        "FROM CTRL_CHART_CONFIG c LEFT JOIN DIM_PARAMETER p ON p.PARAM_ID = c.PARAM_ID "
        "LEFT JOIN (SELECT CHART_ID, COUNT(*) AS N_FROZEN FROM CTRL_LIMITS WHERE LOCKED_BY IS NOT NULL GROUP BY CHART_ID) f ON f.CHART_ID = c.CHART_ID "
        "LEFT JOIN (SELECT PARAM_ID, MIN(MEASURED_AT) AS FIRST_AT, MAX(MEASURED_AT) AS LAST_AT, COUNT(*) AS N_ROWS FROM V_MEASUREMENT GROUP BY PARAM_ID) m "
        "ON m.PARAM_ID = c.PARAM_ID "
        "LEFT JOIN (SELECT PARAM_ID, MIN(INSPECTED_AT) AS FIRST_AT, MAX(INSPECTED_AT) AS LAST_AT, COUNT(*) AS N_ROWS FROM V_INSPECTION GROUP BY PARAM_ID) i "
        "ON i.PARAM_ID = c.PARAM_ID "
        "LEFT JOIN (SELECT MACHINE_ID, MIN(STARTED_AT) AS FIRST_AT, MAX(STARTED_AT) AS LAST_AT, COUNT(*) AS N_ROWS FROM V_EVENT GROUP BY MACHINE_ID) e "
        "ON e.MACHINE_ID = p.MACHINE_ID "
        "ORDER BY p.MACHINE_ID, p.TAG, c.PARAM_ID, c.CHART_ID", {})


async def fetch_charts_of_param(param_id: Any) -> FrameResult:
    """Every chart of a parameter (ORDER BY CHART_ID)."""
    return await fetch_frame(f"SELECT {_CHART_COLS} FROM CTRL_CHART_CONFIG WHERE PARAM_ID = %(p)s ORDER BY CHART_ID", {"p": param_id})


async def fetch_charts_of_machine(machine_id: Any) -> FrameResult:
    """Charts of every parameter of a machine / line (a 'line' is a MACHINE_ID)."""
    return await fetch_frame(
        f"SELECT c.CHART_ID, c.PARAM_ID, c.CHART_TYPE, c.RULE_SET FROM CTRL_CHART_CONFIG c JOIN DIM_PARAMETER p ON p.PARAM_ID = c.PARAM_ID "
        "WHERE p.MACHINE_ID = %(m)s ORDER BY c.CHART_ID", {"m": machine_id})


async def fetch_event(event_id: Any) -> DictResult:
    return await _fetch_row("SELECT EVENT_ID, MACHINE_ID, EVENT_TYPE, STARTED_AT, ENDED_AT, NOTE FROM V_EVENT WHERE EVENT_ID = %(e)s", {"e": event_id})


_SIGNAL_COLS = ("SIGNAL_ID, CHART_ID, POINT_ID, RULE_CODE, SIDE, SEVERITY, LIMIT_ID, DETECTED_AT, ACKNOWLEDGED_BY, ACKNOWLEDGED_AT, ACKNOWLEDGE_NOTE, STATUS, "
                "CAUSE_CODE, ACTION_TEXT, VERIFICATION, CLOSED_BY, CLOSED_AT")


async def fetch_signal_any(signal_id: Any) -> DictResult:
    """A stored signal by id alone (its chart id is in the row)."""
    return await _fetch_row(f"SELECT {_SIGNAL_COLS} FROM CTRL_SIGNAL WHERE SIGNAL_ID = %(s)s", {"s": signal_id})


async def fetch_signals_of_charts(chart_ids: list, status: str | None = None) -> FrameResult:
    """Stored signals of the given charts (optionally one life-cycle status; 'open' also matches a NULL status), newest first."""
    if not chart_ids:
        return FrameResult(pd.DataFrame(columns=_SIGNAL_COLS.split(", ")), "q-none")
    ids = ",".join(str(int(c)) for c in chart_ids)
    sql = f"SELECT {_SIGNAL_COLS} FROM CTRL_SIGNAL WHERE CHART_ID IN ({ids})"
    params: dict[str, Any] = {}
    if status == "open":
        sql += " AND (STATUS IS NULL OR STATUS = 'open')"
    elif status:
        sql += " AND STATUS = %(st)s"
        params["st"] = status
    return await fetch_frame(sql + " ORDER BY DETECTED_AT DESC, SIGNAL_ID", params)


def _update_signal(signal_id: Any, fields: dict[str, Any], require_status: tuple | None) -> DictResult:
    def work(cur):
        sets = ", ".join(f"{k} = %({k})s" for k in fields)
        cond = ""
        if require_status is not None:
            marks = ", ".join(f"'{s}'" for s in require_status if s is not None)
            cond = f" AND (STATUS IN ({marks})" + (" OR STATUS IS NULL" if None in require_status else "") + ")"
        cur.execute(f"UPDATE CTRL_SIGNAL SET {sets} WHERE SIGNAL_ID = %(sid)s{cond}", {**fields, "sid": signal_id})
        return DictResult({"updated": cur.rowcount or 0}, cur.sfqid), cur.sfqid
    return _run_transaction(work)[0]


async def update_signal(signal_id: Any, fields: dict[str, Any], require_status: tuple | None = None) -> DictResult:
    """UPDATE the given CTRL_SIGNAL columns of one signal, only when its STATUS is one of require_status (None in the tuple = NULL = open)."""
    return await run_in_threadpool(_update_signal, signal_id, fields, require_status)


def _withdraw_signals_of_point(chart_ids: list, point_id: Any, closed_by: str, at: datetime, reason: str) -> DictResult:
    def work(cur):
        if not chart_ids:
            return DictResult({"withdrawn": 0}, ""), ""
        ids = ",".join(str(int(c)) for c in chart_ids)
        cur.execute(
            f"UPDATE CTRL_SIGNAL SET STATUS = 'closed', CAUSE_CODE = 'EXCLUDED_POINT', ACTION_TEXT = %(r)s, CLOSED_BY = %(by)s, CLOSED_AT = %(at)s "
            f"WHERE POINT_ID = %(p)s AND CHART_ID IN ({ids}) AND (STATUS IS NULL OR STATUS NOT IN ('closed', 'closed_no_cause'))",
            {"r": reason, "by": closed_by, "at": _utc_naive(at), "p": point_id})
        return DictResult({"withdrawn": cur.rowcount or 0}, cur.sfqid), cur.sfqid
    return _run_transaction(work)[0]


async def withdraw_signals_of_point(chart_ids: list, point_id: Any, closed_by: str, at: datetime, reason: str) -> DictResult:
    """An exclusion withdraws the signals of its point: they are closed (not deleted) with cause EXCLUDED_POINT and the exclusion reason."""
    return await run_in_threadpool(_withdraw_signals_of_point, chart_ids, point_id, closed_by, at, reason)


def _set_exclusion_v2(p: dict[str, Any]) -> ExecResult:
    def work(cur):
        cur.execute("DELETE FROM CTRL_EXCLUSION WHERE MEASUREMENT_ID = %(id)s", p)
        cur.execute("INSERT INTO CTRL_EXCLUSION (MEASUREMENT_ID, REASON, EXCLUDED_BY, EXCLUDED_AT, CODE, EVENT_ID) "
                    "VALUES (%(id)s, %(reason)s, %(by)s, %(at)s, %(code)s, %(event_id)s)", p)
        return ExecResult(1, cur.sfqid), cur.sfqid
    return _run_transaction(work)[0]


async def set_exclusion_with_code(measurement_id: int, reason: str, excluded_by: str, excluded_at: datetime, code: str | None, event_id: int | None) -> ExecResult:
    """As set_exclusion, also recording the reason code and the linked FACT_EVENT."""
    return await run_in_threadpool(_set_exclusion_v2, {"id": measurement_id, "reason": reason, "by": excluded_by, "at": _utc_naive(excluded_at), "code": code, "event_id": event_id})


async def fetch_exclusions_of_param(param_id: Any) -> FrameResult:
    return await fetch_frame(
        "SELECT e.MEASUREMENT_ID, m.MEASURED_AT, m.VALUE, e.REASON, e.CODE, e.EVENT_ID, e.EXCLUDED_BY, e.EXCLUDED_AT FROM CTRL_EXCLUSION e "
        "JOIN V_MEASUREMENT m ON m.MEASUREMENT_ID = e.MEASUREMENT_ID WHERE m.PARAM_ID = %(p)s ORDER BY m.MEASURED_AT, e.MEASUREMENT_ID", {"p": param_id})


async def fetch_reaction_plan(chart_id: Any) -> FrameResult:
    return await fetch_frame("SELECT SEVERITY, STEP_NO, STEP_TEXT FROM CTRL_REACTION_PLAN WHERE CHART_ID = %(c)s ORDER BY SEVERITY, STEP_NO", {"c": chart_id})


def _replace_reaction_plan(chart_id: Any, steps: list[tuple]) -> DictResult:
    def work(cur):
        cur.execute("DELETE FROM CTRL_REACTION_PLAN WHERE CHART_ID = %(c)s", {"c": chart_id})
        for sev, no, text in steps:
            cur.execute("INSERT INTO CTRL_REACTION_PLAN (CHART_ID, SEVERITY, STEP_NO, STEP_TEXT) VALUES (%(c)s, %(s)s, %(n)s, %(t)s)", {"c": chart_id, "s": sev, "n": no, "t": text})
        return DictResult({"steps": len(steps)}, cur.sfqid), cur.sfqid
    return _run_transaction(work)[0]


async def replace_reaction_plan(chart_id: Any, steps: list[tuple]) -> DictResult:
    """Replace the chart's reaction plan (severity, step_no, text) in one transaction."""
    return await run_in_threadpool(_replace_reaction_plan, chart_id, steps)


def _set_chart_active(chart_id: Any, active: bool) -> DictResult:
    def work(cur):
        cur.execute("UPDATE CTRL_CHART_CONFIG SET IS_ACTIVE = %(a)s WHERE CHART_ID = %(c)s", {"a": active, "c": chart_id})
        return DictResult({"active": active}, cur.sfqid), cur.sfqid
    return _run_transaction(work)[0]


async def set_chart_active(chart_id: Any, active: bool) -> DictResult:
    return await run_in_threadpool(_set_chart_active, chart_id, active)


async def fetch_msa_studies_of_param(param_id: Any) -> FrameResult:
    return await fetch_frame("SELECT STUDY_ID, PARAM_ID, STUDY_TYPE, STUDY_DATE, N_PARTS, N_OPERATORS, N_TRIALS FROM MSA_STUDY WHERE PARAM_ID = %(p)s "
                             "ORDER BY STUDY_DATE DESC NULLS LAST, STUDY_ID DESC", {"p": param_id})


def _close_limit(limit_id: Any, valid_to: datetime) -> DictResult:
    def work(cur):
        cur.execute("UPDATE CTRL_LIMITS SET VALID_TO = %(t)s WHERE LIMIT_ID = %(i)s AND VALID_TO IS NULL", {"t": _utc_naive(valid_to), "i": limit_id})
        return DictResult({"updated": cur.rowcount or 0}, cur.sfqid), cur.sfqid
    return _run_transaction(work)[0]


async def close_limit(limit_id: Any, valid_to: datetime) -> DictResult:
    """Supersede a frozen row: set its VALID_TO (rows are never edited or deleted otherwise)."""
    return await run_in_threadpool(_close_limit, limit_id, valid_to)


def _insert_revision(p: dict[str, Any]) -> DictResult:
    def work(cur):
        cur.execute("INSERT INTO CTRL_LIMIT_REVISION (CHART_ID, REQUESTED_BY, REQUESTED_AT, STATUS, CHANGE_EVENT_ID, JUSTIFICATION, BASELINE_FROM, BASELINE_TO) "
                    "VALUES (%(chart_id)s, %(by)s, %(at)s, %(status)s, %(event_id)s, %(just)s, %(bf)s, %(bt)s)", p)
        qid = cur.sfqid
        cur.execute("SELECT MAX(REVISION_ID) FROM CTRL_LIMIT_REVISION WHERE CHART_ID = %(chart_id)s AND EQUAL_NULL(REQUESTED_BY, %(by)s)", p)
        return DictResult({"revision_id": int(cur.fetchone()[0])}, qid), qid
    return _run_transaction(work)[0]


async def insert_revision(*, chart_id: int, requested_by: str, requested_at: datetime, status: str, change_event_id: int | None, justification: str,
                          baseline_from: datetime, baseline_to: datetime) -> DictResult:
    return await run_in_threadpool(_insert_revision, {"chart_id": chart_id, "by": requested_by, "at": _utc_naive(requested_at), "status": status, "event_id": change_event_id,
                                                      "just": justification, "bf": _utc_naive(baseline_from), "bt": _utc_naive(baseline_to)})


async def fetch_revision(revision_id: Any) -> DictResult:
    return await _fetch_row("SELECT REVISION_ID, CHART_ID, REQUESTED_BY, REQUESTED_AT, STATUS, CHANGE_EVENT_ID, JUSTIFICATION, BASELINE_FROM, BASELINE_TO, APPROVED_BY, "
                            "APPROVED_AT, LIMIT_ID FROM CTRL_LIMIT_REVISION WHERE REVISION_ID = %(r)s", {"r": revision_id})


def _update_revision(revision_id: Any, fields: dict[str, Any]) -> DictResult:
    def work(cur):
        cur.execute(f"UPDATE CTRL_LIMIT_REVISION SET {', '.join(f'{k} = %({k})s' for k in fields)} WHERE REVISION_ID = %(rid)s", {**fields, "rid": revision_id})
        return DictResult({"updated": cur.rowcount or 0}, cur.sfqid), cur.sfqid
    return _run_transaction(work)[0]


async def update_revision(revision_id: Any, fields: dict[str, Any]) -> DictResult:
    return await run_in_threadpool(_update_revision, revision_id, fields)


async def select_corrections(param_id: Any, t_from: Any, t_to: Any, machine_id: Any, product_id: Any) -> FrameResult:
    """MEASUREMENT_ID and NEW_VALUE of the latest correction of every corrected reading in the window (the original stays in V_MEASUREMENT and in the audit table)."""
    where, params = _window_filter("m.", machine_id, product_id, t_from, t_to, param_id)
    return await fetch_frame(
        "SELECT c.MEASUREMENT_ID, c.NEW_VALUE FROM CTRL_MEASUREMENT_CORRECTION c "
        f"JOIN V_MEASUREMENT m ON m.MEASUREMENT_ID = c.MEASUREMENT_ID WHERE {where} "
        "QUALIFY ROW_NUMBER() OVER (PARTITION BY c.MEASUREMENT_ID ORDER BY c.CORRECTION_ID DESC) = 1", params)


async def insert_correction(measurement_id: int, original_value: float, new_value: float, reason: str, corrected_by: str, corrected_at: datetime) -> DictResult:
    """A data-entry correction: a new row; the original value is kept on the row and the reading itself is never edited."""
    def work(cur):
        cur.execute("INSERT INTO CTRL_MEASUREMENT_CORRECTION (MEASUREMENT_ID, ORIGINAL_VALUE, NEW_VALUE, REASON, CORRECTED_BY, CORRECTED_AT) "
                    "VALUES (%(id)s, %(o)s, %(n)s, %(r)s, %(by)s, %(at)s)",
                    {"id": measurement_id, "o": original_value, "n": new_value, "r": reason, "by": corrected_by, "at": _utc_naive(corrected_at)})
        return DictResult({"inserted": 1}, cur.sfqid), cur.sfqid
    return await run_in_threadpool(lambda: _run_transaction(work)[0])


async def insert_event(machine_id: str, event_type: str, started_at: datetime, ended_at: datetime | None, note: str) -> DictResult:
    """Record one FACT_EVENT row (a reset, changeover, tool change ...); bound parameters only. Returns {'EVENT_ID': n}."""
    def work(cur):
        cur.execute("INSERT INTO FACT_EVENT (MACHINE_ID, EVENT_TYPE, STARTED_AT, ENDED_AT, NOTE) VALUES (%(m)s, %(t)s, %(s)s, %(e)s, %(n)s)",
                    {"m": machine_id, "t": event_type, "s": _utc_naive(started_at), "e": None if ended_at is None else _utc_naive(ended_at), "n": note})
        qid = cur.sfqid
        cur.execute("SELECT MAX(EVENT_ID) FROM FACT_EVENT WHERE MACHINE_ID = %(m)s AND EVENT_TYPE = %(t)s AND STARTED_AT = %(s)s",
                    {"m": machine_id, "t": event_type, "s": _utc_naive(started_at)})
        return DictResult({"EVENT_ID": int(cur.fetchone()[0])}, qid), qid
    return await run_in_threadpool(lambda: _run_transaction(work)[0])


async def insert_precontrol_decisions(param_id: int, rows: list[dict], logged_by: str, logged_at: datetime) -> DictResult:
    """The pre-control decision log: one row per decision (bound parameters only). Never CTRL_SIGNAL."""
    def work(cur):
        for r in rows:
            cur.execute("INSERT INTO CTRL_PRECONTROL_DECISION (PARAM_ID, MEASUREMENT_ID, DECIDED_FOR_AT, COLOUR, DECISION, LOGGED_BY, LOGGED_AT) "
                        "VALUES (%(p)s, %(m)s, %(t)s, %(c)s, %(d)s, %(by)s, %(at)s)",
                        {"p": param_id, "m": r["measurement_id"], "t": _utc_naive(r["t"]), "c": r["colour"], "d": r["decision"], "by": logged_by, "at": _utc_naive(logged_at)})
        return DictResult({"inserted": len(rows)}, cur.sfqid if rows else None), cur.sfqid if rows else None
    return await run_in_threadpool(lambda: _run_transaction(work)[0])


async def insert_control_lot(param_id: int, row: dict, created_by: str, created_at: datetime) -> DictResult:
    """One row of CTRL_CONTROL_LOT (assigned values of a control lot). Append only: a correction is a new row, never an update."""
    def work(cur):
        cur.execute("INSERT INTO CTRL_CONTROL_LOT (LOT_ID, PARAM_ID, LEVEL_ID, ASSIGNED_MEAN, ASSIGNED_SD, VALID_FROM, VALID_TO, SOURCE, REASON, CREATED_BY, CREATED_AT) "
                    "VALUES (%(l)s, %(p)s, %(lv)s, %(m)s, %(sd)s, %(vf)s, %(vt)s, %(src)s, %(r)s, %(by)s, %(at)s)",
                    {"l": row["lot_id"], "p": param_id, "lv": row["level_id"], "m": row["assigned_mean"], "sd": row["assigned_sd"], "vf": _utc_naive(row.get("valid_from")),
                     "vt": _utc_naive(row.get("valid_to")), "src": row.get("source"), "r": row["reason"], "by": created_by, "at": _utc_naive(created_at)})
        return DictResult({"inserted": 1}, cur.sfqid), cur.sfqid
    return await run_in_threadpool(lambda: _run_transaction(work)[0])


async def fetch_control_lots(param_id: Any) -> FrameResult:
    """Assigned values of the control lots of a parameter, newest row first (the newest row of a lot / level is the current one)."""
    return await fetch_frame("SELECT LOT_ID, PARAM_ID, LEVEL_ID, ASSIGNED_MEAN, ASSIGNED_SD, VALID_FROM, VALID_TO, SOURCE, REASON, CREATED_BY, CREATED_AT FROM CTRL_CONTROL_LOT "
                             "WHERE PARAM_ID = %(p)s ORDER BY CREATED_AT DESC", {"p": param_id})


async def insert_notice(chart_id: Any, limit_id: Any, kind: str, details: dict[str, Any], created_by: str, created_at: datetime) -> DictResult:
    """A notice on a chart (e.g. BASELINE_CHANGED): stored, never changes the frozen limits."""
    def work(cur):
        cur.execute("INSERT INTO CTRL_CHART_NOTICE (CHART_ID, LIMIT_ID, KIND, DETAILS, CREATED_AT, CREATED_BY) SELECT %(c)s, %(l)s, %(k)s, PARSE_JSON(%(d)s), %(at)s, %(by)s",
                    {"c": chart_id, "l": limit_id, "k": kind, "d": json.dumps(details, default=str), "at": _utc_naive(created_at), "by": created_by})
        return DictResult({"inserted": 1}, cur.sfqid), cur.sfqid
    return await run_in_threadpool(lambda: _run_transaction(work)[0])


async def fetch_notices(chart_id: Any) -> FrameResult:
    return await fetch_frame("SELECT NOTICE_ID, CHART_ID, LIMIT_ID, KIND, DETAILS, CREATED_AT, CREATED_BY FROM CTRL_CHART_NOTICE WHERE CHART_ID = %(c)s ORDER BY NOTICE_ID", {"c": chart_id})


async def replace_defect_classes(param_id: int, classes: list[tuple[str, float]]) -> DictResult:
    """Upsert the defect classes of a parameter by NAME in one transaction (a class is never deleted: inspections reference it). Returns {'rows': [(id, name, weight)]}."""
    def work(cur):
        for name, weight in classes:
            cur.execute("UPDATE DIM_DEFECT_CLASS SET WEIGHT = %(w)s WHERE PARAM_ID = %(p)s AND NAME = %(n)s", {"w": weight, "p": param_id, "n": name})
            if (cur.rowcount or 0) == 0:
                cur.execute("INSERT INTO DIM_DEFECT_CLASS (PARAM_ID, NAME, WEIGHT) VALUES (%(p)s, %(n)s, %(w)s)", {"p": param_id, "n": name, "w": weight})
        cur.execute("SELECT DEFECT_CLASS_ID, NAME, WEIGHT FROM DIM_DEFECT_CLASS WHERE PARAM_ID = %(p)s ORDER BY DEFECT_CLASS_ID", {"p": param_id})
        rows = [(int(r[0]), str(r[1]), float(r[2])) for r in cur.fetchall()]
        return DictResult({"rows": rows}, cur.sfqid), cur.sfqid
    return await run_in_threadpool(lambda: _run_transaction(work)[0])


async def fetch_audit_by_action(action: str) -> FrameResult:
    return await fetch_frame("SELECT EVENT_AT, ACTOR, ACTOR_ROLE, ACTION, ENTITY_TYPE, ENTITY_ID, DETAILS FROM AUDIT_LOG WHERE ACTION = %(a)s ORDER BY EVENT_AT DESC", {"a": action})


async def insert_msa_study(param_id: int, study_type: str, study_date, n_parts: int, n_operators: int, n_trials: int, readings: list[tuple]) -> DictResult:
    """MSA_STUDY plus its FACT_MSA_READING rows in one transaction (bound parameters only). Returns {'STUDY_ID': n}."""
    def work(cur):
        cur.execute("INSERT INTO MSA_STUDY (PARAM_ID, STUDY_TYPE, STUDY_DATE, N_PARTS, N_OPERATORS, N_TRIALS) VALUES (%(p)s, %(t)s, %(d)s, %(np)s, %(no)s, %(nt)s)",
                    {"p": param_id, "t": study_type, "d": study_date, "np": n_parts, "no": n_operators, "nt": n_trials})
        qid = cur.sfqid
        cur.execute("SELECT MAX(STUDY_ID) FROM MSA_STUDY WHERE PARAM_ID = %(p)s AND STUDY_TYPE = %(t)s", {"p": param_id, "t": study_type})
        sid = int(cur.fetchone()[0])
        for (part, op, trial, value, rating, ref) in readings:
            cur.execute("INSERT INTO FACT_MSA_READING (STUDY_ID, PART_NO, OPERATOR_ID, TRIAL_NO, VALUE, RATING, REFERENCE_VALUE) "
                        "VALUES (%(s)s, %(pt)s, %(o)s, %(tr)s, %(v)s, %(r)s, %(ref)s)",
                        {"s": sid, "pt": part, "o": op, "tr": trial, "v": value, "r": rating, "ref": ref})
        return DictResult({"STUDY_ID": sid}, qid), qid
    return await run_in_threadpool(lambda: _run_transaction(work)[0])


def _machine_readings(machine_id: Any, t_from, t_to, good_codes) -> tuple[str, dict[str, Any]]:
    """SQL and parameters of a machine's readings that have a value and a good quality code, from t_from to t_to (both included)."""
    codes = {f"q{i}": c for i, c in enumerate(good_codes)}
    in_codes = ", ".join(f"%({k})s" for k in codes)
    sql = ("SELECT p.PARAM_ID, COALESCE(m.PRODUCT_ID, '') AS PRODUCT_KEY, m.VALUE FROM DIM_PARAMETER p JOIN V_MEASUREMENT m ON m.PARAM_ID = p.PARAM_ID "
           f"WHERE p.MACHINE_ID = %(m)s AND m.VALUE IS NOT NULL AND m.QUALITY IN ({in_codes}) AND m.MEASURED_AT >= %(a)s AND m.MEASURED_AT <= %(b)s")
    return sql, {"m": machine_id, "a": _utc_naive(t_from), "b": _utc_naive(t_to), **codes}


async def fetch_parameters_and_last_reading(machine_id: Any) -> FrameResult:
    """Read only: every parameter of a machine with the time of its latest reading (NULL without readings)."""
    return await fetch_frame(
        "SELECT p.PARAM_ID, p.TAG, MAX(m.MEASURED_AT) AS LAST_AT FROM DIM_PARAMETER p LEFT JOIN V_MEASUREMENT m ON m.PARAM_ID = p.PARAM_ID "
        "WHERE p.MACHINE_ID = %(m)s GROUP BY p.PARAM_ID, p.TAG", {"m": machine_id})


async def fetch_base_statistics_of_machine(machine_id: Any, t_from, t_to, good_codes) -> FrameResult:
    """Read only: per parameter and product, the count, mean, smallest, largest and sum of squared deviations of the readings of the period."""
    sql, params = _machine_readings(machine_id, t_from, t_to, good_codes)
    return await fetch_frame(
        f"WITH r AS ({sql}), a AS (SELECT PARAM_ID, PRODUCT_KEY, COUNT(*) AS N, AVG(VALUE) AS MEAN, MIN(VALUE) AS LO, MAX(VALUE) AS HI FROM r GROUP BY PARAM_ID, PRODUCT_KEY) "
        "SELECT a.PARAM_ID, a.PRODUCT_KEY, a.N, a.MEAN, a.LO, a.HI, SUM((r.VALUE - a.MEAN) * (r.VALUE - a.MEAN)) AS SS FROM r "
        "JOIN a ON a.PARAM_ID = r.PARAM_ID AND a.PRODUCT_KEY = r.PRODUCT_KEY GROUP BY a.PARAM_ID, a.PRODUCT_KEY, a.N, a.MEAN, a.LO, a.HI", params)


async def fetch_readings_of_machine(machine_id: Any, t_from, t_to, good_codes) -> FrameResult:
    """Read only: the readings of a machine in the period (PARAM_ID, PRODUCT_KEY, VALUE)."""
    sql, params = _machine_readings(machine_id, t_from, t_to, good_codes)
    return await fetch_frame(sql, params)
