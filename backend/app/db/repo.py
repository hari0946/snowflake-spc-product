"""The ONLY module that imports snowflake.connector.

- Inside SPCS (token file present): OAuth with the session token, re-read for every NEW connection.
- Local development: password or key-pair from environment variables.
- Blocking calls run via run_in_threadpool over a small connection pool.
- Parameters use the connector's default %(name)s style; results via fetch_pandas_all().
- SQL here is SELECT / INSERT / UPDATE / DELETE only (filter and sort; no statistics).
"""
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
    limit_id: int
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


async def fetch_frame(sql: str, params: dict[str, Any] | None = None) -> FrameResult:
    return await run_in_threadpool(_fetch_frame, sql, params)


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
    "SEQ_IN_SUBGROUP, VALUE, QUALITY"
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


async def fetch_inspections(
    param_id: Any, from_ts: datetime, to_ts: datetime, limit: int | None = None
) -> FrameResult:
    """INSPECTED_AT >= from_ts and < to_ts, ORDER BY INSPECTED_AT, INSPECTION_ID.
    V_INSPECTION has no machine or product column, so there is no such filter."""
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


async def fetch_parameter(param_id: Any) -> DictResult:
    return await _fetch_row(
        "SELECT PARAM_ID, MACHINE_ID, TAG, UOM, LSL, USL, TARGET, RESOLUTION, IS_ONE_SIDED "
        "FROM DIM_PARAMETER WHERE PARAM_ID = %(param_id)s",
        {"param_id": param_id},
    )


async def fetch_chart(chart_id: Any) -> DictResult:
    return await _fetch_row(
        "SELECT CHART_ID, PARAM_ID, CHART_TYPE, SUBGROUP_MODE, SUBGROUP_SIZE, SUBGROUP_SECONDS, RULE_SET, "
        "BASELINE_FROM, BASELINE_TO, LAMBDA, EWMA_L, CUSUM_K, CUSUM_H, IS_ACTIVE, IS_CRITICAL, MACHINE_ID, PRODUCT_ID "
        "FROM CTRL_CHART_CONFIG WHERE CHART_ID = %(chart_id)s",
        {"chart_id": chart_id},
    )


async def fetch_limits(chart_id: Any, from_ts: datetime, to_ts: datetime) -> FrameResult:
    """Limit rows whose [VALID_FROM, VALID_TO) overlaps [from_ts, to_ts); NULL VALID_TO is open-ended."""
    return await fetch_frame(
        "SELECT LIMIT_ID, CHART_ID, CL, UCL, LCL, SIGMA, SIGMA_METHOD, N_POINTS, LIMIT_SOURCE, VALID_FROM, "
        "VALID_TO, LOCKED_BY, LOCKED_AT, CONSTANTS_VERSION, SOURCE_QUERY_ID, BASELINE_FROM, BASELINE_TO FROM CTRL_LIMITS "
        "WHERE CHART_ID = %(chart_id)s AND VALID_FROM < %(t_to)s "
        "AND (VALID_TO IS NULL OR VALID_TO > %(t_from)s) ORDER BY VALID_FROM, LIMIT_ID",
        {"chart_id": chart_id, "t_from": _utc_naive(from_ts), "t_to": _utc_naive(to_ts)},
    )


async def fetch_events(machine_id: Any, from_ts: datetime, to_ts: datetime) -> FrameResult:
    """Events overlapping the window: STARTED_AT < to_ts and (ENDED_AT is NULL or ENDED_AT >= from_ts)."""
    return await fetch_frame(
        "SELECT EVENT_ID, MACHINE_ID, EVENT_TYPE, STARTED_AT, ENDED_AT, NOTE FROM FACT_EVENT "
        "WHERE MACHINE_ID = %(machine_id)s AND STARTED_AT < %(t_to)s "
        "AND (ENDED_AT IS NULL OR ENDED_AT >= %(t_from)s) ORDER BY STARTED_AT, EVENT_ID",
        {"machine_id": machine_id, "t_from": _utc_naive(from_ts), "t_to": _utc_naive(to_ts)},
    )


async def fetch_msa_study(study_id: Any) -> MsaStudyResult:
    """Study header plus its readings (ORDER BY PART_NO, OPERATOR_ID, TRIAL_NO)."""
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
    def work(cur):
        cur.execute(
            f"INSERT INTO CTRL_LIMITS ({_LIMIT_COLS}) VALUES (%(chart_id)s, %(cl)s, %(ucl)s, %(lcl)s, "
            "%(sigma)s, %(sigma_method)s, %(n_points)s, %(limit_source)s, %(valid_from)s, %(valid_to)s, "
            "%(locked_by)s, %(locked_at)s, %(constants_version)s, %(source_query_id)s, %(baseline_from)s, %(baseline_to)s)",
            p,
        )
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
) -> InsertLimitsResult:
    """Plain append of one CTRL_LIMITS row (no closing of older rows, no 'already frozen' check). baseline_from / baseline_to: the window the limits were
    computed from, stored on the row so the limits can be traced to their data."""
    params = dict(
        chart_id=chart_id, cl=cl, ucl=ucl, lcl=lcl, sigma=sigma, sigma_method=sigma_method,
        n_points=n_points, limit_source=limit_source, valid_from=_utc_naive(valid_from),
        valid_to=_utc_naive(valid_to), locked_by=locked_by, locked_at=_utc_naive(locked_at),
        constants_version=constants_version, source_query_id=source_query_id,
        baseline_from=_utc_naive(baseline_from), baseline_to=_utc_naive(baseline_to),
    )
    return await run_in_threadpool(_insert_limits, params)


_SIGNAL_CHUNK = 100


def _norm(v: Any) -> Any:
    return None if v is None or (not isinstance(v, str) and pd.isna(v)) else v


def _signal_key(point_id: Any, rule_code: Any, side: Any) -> tuple:
    return (int(point_id), _norm(rule_code), _norm(side))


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
                     first_ts: datetime, last_ts: datetime) -> UploadResult:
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
        for m, t in pairs:
            cur.execute("SELECT COUNT(*) FROM DIM_PARAMETER WHERE MACHINE_ID = %(m)s AND TAG = %(t)s",
                        {"m": m, "t": t})
            if not cur.fetchone()[0]:
                cur.execute("INSERT INTO DIM_PARAMETER (MACHINE_ID, TAG) VALUES (%(m)s, %(t)s)", {"m": m, "t": t})
        qid = None
        for i in range(0, len(rows), _UPLOAD_CHUNK):
            cur.executemany(
                "INSERT INTO UPLOADED_READINGS (MACHINE_ID, TAG, TS, VALUE, QUALITY, PRODUCT_ID) "
                "VALUES (%(m)s, %(t)s, %(ts)s, %(v)s, %(q)s, %(p)s)", rows[i:i + _UPLOAD_CHUNK])
            qid = cur.sfqid
        params = []
        for m, t in pairs:
            cur.execute("SELECT PARAM_ID FROM DIM_PARAMETER WHERE MACHINE_ID = %(m)s AND TAG = %(t)s "
                        "ORDER BY PARAM_ID LIMIT 1", {"m": m, "t": t})
            params.append({"param_id": int(cur.fetchone()[0]), "machine_id": m, "tag": t})
        qid = cur.sfqid
        return UploadResult(len(rows), params, first_ts, last_ts, qid), qid

    return _run_transaction(work)[0]


async def upload_readings(frame: pd.DataFrame, replace: bool = False) -> UploadResult:
    """Insert parsed CSV rows (columns MACHINE_ID, TAG, TS, VALUE, QUALITY) into UPLOADED_READINGS and register
    every new (MACHINE_ID, TAG) in DIM_PARAMETER, in ONE transaction. A (MACHINE_ID, TAG) that already has uploaded
    rows raises DataExists unless replace=True (its old uploaded rows are then deleted first)."""
    pairs = list(frame[["MACHINE_ID", "TAG"]].drop_duplicates().itertuples(index=False, name=None))
    products = frame["PRODUCT_ID"].tolist() if "PRODUCT_ID" in frame.columns else [None] * len(frame)
    rows = [{"m": r.MACHINE_ID, "t": r.TAG, "ts": r.TS.to_pydatetime(),
             "v": None if pd.isna(r.VALUE) else float(r.VALUE), "q": int(r.QUALITY),
             "p": None if p is None or (not isinstance(p, str) and pd.isna(p)) else str(p)}
            for r, p in zip(frame.itertuples(index=False), products)]
    return await run_in_threadpool(_upload_readings, rows, pairs, replace,
                                   frame["TS"].min().to_pydatetime(), frame["TS"].max().to_pydatetime())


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


async def fetch_charts_of_param(param_id: Any) -> FrameResult:
    """Every chart of a parameter (ORDER BY CHART_ID)."""
    return await fetch_frame(f"SELECT {_CHART_COLS} FROM CTRL_CHART_CONFIG WHERE PARAM_ID = %(p)s ORDER BY CHART_ID", {"p": param_id})


async def fetch_charts_of_machine(machine_id: Any) -> FrameResult:
    """Charts of every parameter of a machine / line (a 'line' is a MACHINE_ID)."""
    return await fetch_frame(
        f"SELECT c.CHART_ID, c.PARAM_ID, c.CHART_TYPE, c.RULE_SET FROM CTRL_CHART_CONFIG c JOIN DIM_PARAMETER p ON p.PARAM_ID = c.PARAM_ID "
        "WHERE p.MACHINE_ID = %(m)s ORDER BY c.CHART_ID", {"m": machine_id})


async def fetch_event(event_id: Any) -> DictResult:
    return await _fetch_row("SELECT EVENT_ID, MACHINE_ID, EVENT_TYPE, STARTED_AT, ENDED_AT, NOTE FROM FACT_EVENT WHERE EVENT_ID = %(e)s", {"e": event_id})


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


async def insert_notice(chart_id: Any, limit_id: Any, kind: str, details: dict[str, Any], created_by: str, created_at: datetime) -> DictResult:
    """A notice on a chart (e.g. BASELINE_CHANGED): stored, never changes the frozen limits."""
    def work(cur):
        cur.execute("INSERT INTO CTRL_CHART_NOTICE (CHART_ID, LIMIT_ID, KIND, DETAILS, CREATED_AT, CREATED_BY) SELECT %(c)s, %(l)s, %(k)s, PARSE_JSON(%(d)s), %(at)s, %(by)s",
                    {"c": chart_id, "l": limit_id, "k": kind, "d": json.dumps(details, default=str), "at": _utc_naive(created_at), "by": created_by})
        return DictResult({"inserted": 1}, cur.sfqid), cur.sfqid
    return await run_in_threadpool(lambda: _run_transaction(work)[0])


async def fetch_notices(chart_id: Any) -> FrameResult:
    return await fetch_frame("SELECT NOTICE_ID, CHART_ID, LIMIT_ID, KIND, DETAILS, CREATED_AT, CREATED_BY FROM CTRL_CHART_NOTICE WHERE CHART_ID = %(c)s ORDER BY NOTICE_ID", {"c": chart_id})


async def fetch_audit_by_action(action: str) -> FrameResult:
    return await fetch_frame("SELECT EVENT_AT, ACTOR, ACTOR_ROLE, ACTION, ENTITY_TYPE, ENTITY_ID, DETAILS FROM AUDIT_LOG WHERE ACTION = %(a)s ORDER BY EVENT_AT DESC", {"a": action})
