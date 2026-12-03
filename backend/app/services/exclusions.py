from datetime import datetime, timezone

import pandas as pd

from app import appconfig
from app.db import repo
from app.errors import InvalidInput, MeasurementNotFound, ReasonRequired
from app.services.charts import Outcome
from app.spc import logic

_WIDE_FROM, _WIDE_TO = datetime(1900, 1, 1), datetime(9999, 12, 31)


async def _baseline_counts(param_id, measured_at, extra_id: int | None):
    """(readings in the baseline window that holds this reading, how many of them are excluded now) for the worst chart of the parameter, or (0, 0)."""
    worst = (0, 0)
    charts = await repo.fetch_charts_of_param(param_id)
    for ch in charts.frame.astype(object).where(charts.frame.notna(), None).to_dict("records"):
        bf, bt = ch.get("BASELINE_FROM"), ch.get("BASELINE_TO")
        if bf is None or bt is None or not (pd.Timestamp(bf) <= pd.Timestamp(measured_at) <= pd.Timestamp(bt)):
            continue
        rows = await repo.fetch_measurements(param_id, pd.Timestamp(bf).to_pydatetime(), pd.Timestamp(bt).to_pydatetime(), None, None, 10 ** 9)
        ids = set(rows.frame["MEASUREMENT_ID"].astype("int64").tolist()) if len(rows.frame) else set()
        ex = await repo.select_exclusion_ids(param_id, pd.Timestamp(bf).to_pydatetime(), pd.Timestamp(bt).to_pydatetime(), None, None)
        ex_ids = set(ex.frame["MEASUREMENT_ID"].astype("int64").tolist()) if len(ex.frame) else set()
        if extra_id is not None:
            ex_ids.add(int(extra_id))
        if len(ids) > worst[0] or (len(ids) == worst[0] and len(ex_ids & ids) > worst[1]):
            worst = (len(ids), len(ex_ids & ids))
    return worst


MAX_REASON_LENGTH = 500            # characters; the stored text is never longer
MAX_CODE_LENGTH = 50


def _check_reason_text(reason: str | None, code: str | None) -> None:
    """A reason (and code) may not hold control characters (NUL, newline, escape, ...) and may not exceed the column length.
    Other text, SQL-looking text included, is legal: it is stored through bound parameters and never interpreted."""
    for name, text, limit in (("reason", reason, MAX_REASON_LENGTH), ("code", code, MAX_CODE_LENGTH)):
        if text is None:
            continue
        if any(ord(ch) < 32 or ord(ch) == 127 for ch in text):
            raise InvalidInput(f"the {name} may not contain control characters")
        if len(text) > limit:
            raise InvalidInput(f"the {name} may not be longer than {limit} characters (got {len(text)})")


async def set_measurement_exclusion(measurement_id: int, is_excluded: bool, reason: str | None, user: str, code: str | None = None, event_id: int | None = None) -> Outcome:
    """Exclude or re-include one reading: an audited action with a reason code and text (never deletes the row). Exclusion withdraws the signals of the point
    (closed with the exclusion reason) and may not push the baseline above 10 % excluded (409 EXCLUSION_LIMIT_EXCEEDED)."""
    m = (await repo.fetch_measurement(measurement_id)).row
    if m is None:
        raise MeasurementNotFound(measurement_id)
    _check_reason_text(reason, code)
    if code is not None and code.strip() and code.strip().upper() not in appconfig.get_exclusion_codes():
        class ReasonCodeNotAllowed(InvalidInput):
            code = "REASON_CODE_NOT_ALLOWED"
        raise ReasonCodeNotAllowed(f"reason code {code.strip()[:30]!r} is not in the allow-list {appconfig.get_exclusion_codes()}")
    code = None if code is None else code.strip().upper()
    guards = appconfig.get_flag("EXCLUSION_GUARDS", True)
    try:
        if guards:
            n_base, n_ex = await _baseline_counts(m["PARAM_ID"], m["MEASURED_AT"], measurement_id if is_excluded else None)
            if not is_excluded:
                n_ex = max(0, n_ex - 1) if n_ex else 0
            logic.treat_outliers_carefully(is_excluded, code, reason, n_base, n_ex, appconfig.get_number("EXCLUSION_MAX_SHARE", 0.10))
        elif not (reason and len(reason.strip()) >= 10) or (is_excluded and not (code and code.strip())):
            raise ValueError("REASON_REQUIRED")
    except ValueError:
        raise ReasonRequired("A reason code and a reason of at least 10 characters are required") from None
    if event_id is not None and (await repo.fetch_event(event_id)).row is None:
        raise InvalidInput(f"event_id {event_id} is not a FACT_EVENT")
    reason = reason.strip()
    withdrawn = 0
    if is_excluded:
        at = datetime.now(timezone.utc)
        res = await repo.set_exclusion_with_code(measurement_id, reason, user, at, code.strip(), event_id)
        charts = await repo.fetch_charts_of_param(m["PARAM_ID"])
        w = await repo.withdraw_signals_of_point([int(c) for c in charts.frame["CHART_ID"]], str(measurement_id), user, at, reason)
        withdrawn = int((w.row or {}).get("withdrawn", 0))
        data = {"measurement_id": measurement_id, "is_excluded": True, "reason": reason, "code": code.strip(), "event_id": event_id, "excluded_by": user, "excluded_at": at,
                "signals_withdrawn": withdrawn}
    else:
        res = await repo.clear_exclusion(measurement_id)
        data = {"measurement_id": measurement_id, "is_excluded": False, "reason": reason, "code": code, "event_id": event_id, "excluded_by": None, "excluded_at": None,
                "signals_withdrawn": 0}
    from app.services import logic as lsvc
    data["baseline_notices"] = await lsvc.note_baseline_change(m["PARAM_ID"], m["MEASURED_AT"], measurement_id, user, is_excluded)
    return Outcome(data, res.query_id)


async def list_exclusions(param_id: int) -> Outcome:
    if (await repo.fetch_parameter(param_id)).row is None:
        from app.errors import ParameterNotFound
        raise ParameterNotFound(param_id)
    res = await repo.fetch_exclusions_of_param(param_id)
    f = res.frame.astype(object).where(res.frame.notna(), None)
    rows = [{"measurement_id": str(int(r["MEASUREMENT_ID"])), "measured_at": pd.Timestamp(r["MEASURED_AT"]).to_pydatetime(), "value": float(r["VALUE"]), "reason": r["REASON"],
             "code": r["CODE"], "event_id": None if r["EVENT_ID"] is None else int(r["EVENT_ID"]), "excluded_by": r["EXCLUDED_BY"],
             "excluded_at": None if r["EXCLUDED_AT"] is None else pd.Timestamp(r["EXCLUDED_AT"]).to_pydatetime()} for r in f.to_dict("records")]
    return Outcome(rows, res.query_id)


async def bulk_exclude(ids: list[int], code: str, reason: str, event_id: int, user: str) -> Outcome:
    """Exclude many readings under one linked FACT_EVENT. All readings and the event are checked before the first write (all or nothing on the checks)."""
    if len(set(ids)) != len(ids):
        raise InvalidInput("measurement_ids must be distinct")
    ev = (await repo.fetch_event(event_id)).row
    if ev is None:
        raise InvalidInput(f"a bulk exclusion needs a linked FACT_EVENT: event_id {event_id} was not found")
    for mid in ids:
        if (await repo.fetch_measurement(mid)).row is None:
            raise MeasurementNotFound(mid)
    _check_reason_text(reason, code)
    withdrawn, done = 0, []
    for mid in ids:
        out = await set_measurement_exclusion(mid, True, reason, user, code, event_id)
        withdrawn += int(out.data.get("signals_withdrawn", 0))
        done.append(mid)
    return Outcome({"n_excluded": len(done), "event_id": event_id, "code": code.strip().upper(), "measurement_ids": done, "signals_withdrawn": withdrawn}, "q-bulk-exclusion")
