"""Is a machine healthy? READ ONLY: nothing is stored (it never calls the chart signals action, which saves).

The rule, as confirmed by the product owner:
  unhealthy    a completed check finds an UNACKNOWLEDGED warning among a chart's latest 25 points (this wins over everything else);
  healthy      the machine has charts, and EVERY chart has fixed limits in force, a recent reading, a check that succeeds and no unacknowledged warning;
  not_checked  anything else.
"Healthy" speaks about these chart checks only: not Cpk, not OEE, not the equipment itself. The age limit was left to the developer ("you decide").
Every saved chart of the machine is required.

app.services.logic.chart_status is NOT used: it reports 'in_control' when its evaluation fails, and line_status does so when any one chart is in control."""
from datetime import datetime, timedelta, timezone

import pandas as pd

from app import appconfig, executor
from app.db import repo
from app.errors import AppError
from app.services import charts as ch
from app.services import logic as lsvc
from app.services.measurements import load_measurements
from app.spc.series import spread_gate

WINDOW_POINTS = 25
RUN_IN_POINTS = 25                     # evaluated before the judged points, so that a run rule ending on one of them sees where its run began
MAX_READING_AGE_HOURS = 24
_CLOCK_SLACK = timedelta(minutes=5)

HEALTHY, UNHEALTHY, NOT_CHECKED = "healthy", "unhealthy", "not_checked"


def _now() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


def machine_verdict(states: list[str]) -> str:
    if UNHEALTHY in states:
        return UNHEALTHY
    return HEALTHY if states and all(s == HEALTHY for s in states) else NOT_CHECKED


async def _spread_is_out(chart: dict, ctype, t_from: datetime, t_to: datetime) -> bool:
    """While the range / S chart is out, ch.evaluate_signals returns NO signals: an empty answer then says nothing about the chart."""
    pts = ctype.plot_points((await load_measurements(chart, t_from, t_to)).frame)
    if not len(pts.values):
        return False
    limits = await ch._frozen_limits(chart, ctype, await repo.fetch_limits(int(chart["CHART_ID"]), t_from, t_to))
    spread = pts.r if ctype.spread_gate == "range" else pts.s
    return not (await executor.run_light(spread_gate, pts.times, spread, pts.n, limits, appconfig.get_limit_comparison(), ctype.spread_gate))[0]


async def _judge(chart_id: int, now: datetime) -> tuple[str, str, int, datetime | None]:
    """(health, reason, unacknowledged warnings among the judged points, time of the latest point)."""
    chart = (await ch._chart_or_404(chart_id)).row
    ctype = ch._chart_type(chart["CHART_TYPE"])
    frozen = [r for r in await lsvc._frozen_rows(chart_id)
              if lsvc._naive(r["VALID_FROM"]) <= now and (ch.none_if_na(r["VALID_TO"]) is None or lsvc._naive(r["VALID_TO"]) > now)]
    if not frozen:
        return NOT_CHECKED, "The chart has no fixed limits in force.", 0, None
    ids, _, last = await lsvc._window_point_ids(chart, ctype, WINDOW_POINTS + RUN_IN_POINTS)
    if ids is None:
        return NOT_CHECKED, "This kind of chart cannot be checked without saving.", 0, None
    if not ids:
        return NOT_CHECKED, "The chart has no readings.", 0, None
    points = ctype.plot_points((await load_measurements(chart, lsvc._WIDE_FROM, lsvc._WIDE_TO)).frame)
    first = lsvc._naive(points.times.iloc[-len(ids)] if hasattr(points.times, "iloc") else points.times[-len(ids)])
    latest = lsvc._naive(last)
    judged = set(ids[-WINDOW_POINTS:])
    t_to = latest + timedelta(seconds=1)

    _, records, _ = await ch.evaluate_signals(chart_id, first, t_to, None)
    if ctype.spread_gate and await _spread_is_out(chart, ctype, first, t_to):
        return NOT_CHECKED, "The range or standard deviation chart is out of control, so warnings on this chart cannot be judged.", 0, latest

    # what is stored keeps its acknowledgement; what was never stored is unacknowledged
    stored = lsvc._records((await repo.fetch_signals_of_charts([chart_id])).frame)
    in_window = {int(i) for i in (await repo.fetch_signals(chart_id, chart["PARAM_ID"], first, t_to)).frame["SIGNAL_ID"]}
    current = repo.signals_after_window_replace([r for r in stored if int(r["SIGNAL_ID"]) in in_window], records)
    found = [r for r in current if str(int(r["POINT_ID"])) in judged and lsvc.signal_status(r) == "open"]
    if found:
        points = len({int(r["POINT_ID"]) for r in found})                    # one point can break several rules: count the points, and say how many warnings
        return (UNHEALTHY, f"{points} of the latest {WINDOW_POINTS} points {'has' if points == 1 else 'have'} an unacknowledged warning ({len(found)} warning{'' if len(found) == 1 else 's'} in all).",
                len(found), latest)
    if latest > now + _CLOCK_SLACK:
        return NOT_CHECKED, "The latest reading is dated in the future: check the time zone of the readings.", 0, latest
    if now - latest > timedelta(hours=MAX_READING_AGE_HOURS):
        return NOT_CHECKED, f"The latest reading is older than {MAX_READING_AGE_HOURS} hours.", 0, latest
    older = [r for r in stored if int(r["SIGNAL_ID"]) not in in_window and lsvc.signal_status(r) == "open"]
    older += [r for r in current if str(int(r["POINT_ID"])) not in judged and r["SIGNAL_ID"] is not None and lsvc.signal_status(r) == "open"]
    if older:
        return NOT_CHECKED, "An older saved warning has not been acknowledged.", 0, latest
    return HEALTHY, f"No unacknowledged warning in the latest {len(judged)} points.", 0, latest


FIGURE_READINGS = 100          # developer-chosen starting value: Cpk and the OEE estimate use the latest 100 readings of each saved chart


async def _figures(chart_row: dict) -> dict:
    """Cpk of the chart's parameter (needs LSL and USL on the parameter) and an OEE ESTIMATE from its readings. Both are None when they cannot be worked out."""
    from app.services import capability as capsvc
    from app.spc import supporting as sp
    out = {"cpk": None, "cpk_note": None, "oee": None}
    cid = int(chart_row["CHART_ID"])
    chart = (await ch._chart_or_404(cid)).row
    raw = (await repo.fetch_measurements(chart["PARAM_ID"], lsvc._WIDE_FROM, lsvc._WIDE_TO, ch.none_if_na(chart.get("MACHINE_ID")), ch.none_if_na(chart.get("PRODUCT_ID")))).frame
    raw = raw.tail(FIGURE_READINGS)
    if len(raw) < 2:
        out["cpk_note"] = "Fewer than 2 readings."
        return out
    t_from, t_to = lsvc._naive(raw["MEASURED_AT"].iloc[0]), lsvc._naive(raw["MEASURED_AT"].iloc[-1]) + timedelta(seconds=1)
    frozen = await lsvc._frozen_rows(cid)                          # Cpk is worked out only from readings after the fixed limits begin (the capability rule)
    cap_from = max(t_from, min(lsvc._naive(r["VALID_FROM"]) for r in frozen)) if frozen else t_from
    spec = (await repo.fetch_parameter(chart["PARAM_ID"])).row or {}
    lsl, usl = capsvc._num(spec.get("LSL")), capsvc._num(spec.get("USL"))
    if lsl is None or usl is None:
        out["cpk_note"] = "The measurement has no lower and upper specification limit."
    else:
        try:
            res = await capsvc.capability(int(chart["PARAM_ID"]), cap_from, t_to, ch.none_if_na(chart.get("MACHINE_ID")), ch.none_if_na(chart.get("PRODUCT_ID")),
                                          None, None, 0.95, "two_sided", "overall", "none", False)
            cpk = res.data.get("cpk")
            out["cpk"] = None if cpk is None else float(cpk)
            out["cpk_note"] = None if cpk is not None else "Cpk could not be worked out."
        except AppError as e:
            out["cpk_note"] = f"Cpk not shown: {e.detail}"
    # OEE ESTIMATE from the readings (developer choice, not production counts): planned time = first to last reading plus one interval; run time = readings x
    # the usual interval (gaps longer than that are stops); ideal cycle = the usual interval; good = a good-quality reading that is inside the specification.
    times = pd.to_datetime(raw["MEASURED_AT"])
    gaps = times.diff().dropna().dt.total_seconds() / 60
    gaps = gaps[gaps > 0]
    if len(gaps):
        usual = float(gaps.median())
        planned = float((times.iloc[-1] - times.iloc[0]).total_seconds() / 60) + usual
        total = len(raw)
        good_q = raw["QUALITY"].isin(appconfig.get_app_config().good_quality_codes)
        inside = pd.Series(True, index=raw.index)
        if lsl is not None:
            inside &= raw["VALUE"] >= lsl
        if usl is not None:
            inside &= raw["VALUE"] <= usl
        good = int((good_q & inside).sum())
        run = min(planned, total * usual)
        try:
            tot = sp.oee([{"planned_min": planned, "run_min": run, "total_count": total, "good_count": good, "ideal_cycle_min": usual}])["totals"]
            out["oee"] = float(tot["oee"])
        except Exception:
            out["oee"] = None
    return out


async def health_check(line_id: str) -> tuple[dict, str]:
    """A line is a MACHINE_ID."""
    res = await repo.fetch_charts_of_machine(line_id)
    now = _now()
    charts = []
    for row in lsvc._records(res.frame):
        cid = int(row["CHART_ID"])
        try:
            health, reason, n, latest = await _judge(cid, now)
        except AppError as e:
            health, reason, n, latest = NOT_CHECKED, f"The check did not succeed: {e.detail}", 0, None
        try:
            figs = await _figures(row)
        except AppError as e:
            figs = {"cpk": None, "cpk_note": f"Cpk not shown: {e.detail}", "oee": None}
        charts.append({**figs, "chart_id": cid, "param_id": int(row["PARAM_ID"]), "chart_type": str(row["CHART_TYPE"]), "health": health, "reason": reason,
                       "open_warnings": n, "last_reading_at": latest})
    cpks = [c["cpk"] for c in charts if c.get("cpk") is not None]
    oees = [c["oee"] for c in charts if c.get("oee") is not None]
    return ({"cpk": min(cpks) if cpks else None, "oee": min(oees) if oees else None, "line_id": line_id, "health": machine_verdict([c["health"] for c in charts]), "charts": charts, "window_points": WINDOW_POINTS,
             "max_reading_age_hours": MAX_READING_AGE_HOURS, "checked_at": now}, res.query_id)
