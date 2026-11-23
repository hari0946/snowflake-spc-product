"""In-memory stand-in for app.db.repo used by route tests (no database)."""
import json

import pandas as pd

from app.db import repo


def measurements_frame(values, start="2026-01-01 00:00:00", step_minutes=1, first_id=1000):
    t0 = pd.Timestamp(start)
    df = pd.DataFrame({
        "MEASUREMENT_ID": [first_id + i for i in range(len(values))],
        "PARAM_ID": 1, "MACHINE_ID": "M1", "PRODUCT_ID": None,
        "MEASURED_AT": [t0 + pd.Timedelta(minutes=step_minutes * i) for i in range(len(values))],
        "SUBGROUP_ID": None, "SEQ_IN_SUBGROUP": None,
        "VALUE": [float(v) for v in values], "QUALITY": 192,
    })
    df["MEASURED_AT"] = pd.to_datetime(df["MEASURED_AT"])  # keeps datetime64 dtype even when empty
    return df


LIMIT_COLS = ["LIMIT_ID", "CHART_ID", "CL", "UCL", "LCL", "SIGMA", "SIGMA_METHOD", "N_POINTS", "LIMIT_SOURCE",
              "VALID_FROM", "VALID_TO", "LOCKED_BY", "LOCKED_AT", "CONSTANTS_VERSION", "SOURCE_QUERY_ID", "BASELINE_FROM", "BASELINE_TO"]


class FakeRepo:
    def __init__(self, monkeypatch, values=(), chart=None, limits=None, parameter=True):
        self.values = list(values)
        self.chart = chart
        self.limits = limits or []        # list of dict rows (CTRL_LIMITS columns)
        self.parameter = parameter
        self.inserted_limits = []
        self.inserted_charts = []
        self.rules = []
        self.excluded_ids = []       # MEASUREMENT_IDs returned by select_exclusion_ids
        self.parameter_overrides = {}  # e.g. {"TARGET": 13.0, "UOM": None}
        self.last_measurement_args = None
        self.inspections = None      # DataFrame for V_INSPECTION, optional
        self.audit_log = []          # kwargs of every insert_audit call
        self.acks = {}               # signal_id -> (user, at, note)
        self.msa_study = None        # dict header, or None
        self.msa_readings = []       # (PART_NO, OPERATOR_ID, TRIAL_NO, VALUE, RATING, REFERENCE_VALUE)
        self.defect_classes = []     # (DEFECT_CLASS_ID, NAME, WEIGHT)
        self.defect_counts = []      # (INSPECTION_ID, DEFECT_CLASS_ID, DEFECT_COUNT)
        self.events = []             # FACT_EVENT rows as dicts (EVENT_TYPE, STARTED_AT, ENDED_AT, ...)
        self.exclusion_reasons = {}  # MEASUREMENT_ID -> REASON (None = a row without a reason)
        self.exclusion_calls = []    # ('set'|'clear', measurement_id, ...)
        self.uploads = []            # (frame, replace) passed to upload_readings
        self.upload_error = None
        self.stored_signals = []     # rows as insert_signals receives them
        self.signal_calls = []
        monkeypatch.setenv("APP_CONFIG", json.dumps({"GOOD_QUALITY_CODES": [192]}))
        for name in ("fetch_parameter", "fetch_chart", "fetch_measurements", "select_exclusion_ids",
                     "fetch_limits", "insert_limits", "insert_chart", "fetch_chart_rules", "insert_signals",
                     "fetch_signals", "fetch_inspections", "upload_readings", "fetch_events",
                     "select_exclusion_reasons", "fetch_measurement", "set_exclusion", "clear_exclusion",
                     "update_chart_config", "fetch_defect_classes", "fetch_defect_counts", "fetch_msa_study", "replace_chart_rules", "insert_audit", "fetch_signal", "acknowledge_signal"):
            monkeypatch.setattr(repo, name, getattr(self, "_" + name))

    async def _fetch_parameter(self, param_id):
        ok = self.parameter and (param_id == 1 or param_id in getattr(self, "values_by_param", {}))
        row = {"PARAM_ID": param_id, "MACHINE_ID": "M1", "TAG": "T1", "UOM": "mm", "LSL": 1.0, "USL": 9.0,
               "TARGET": None, "RESOLUTION": 0.01, "IS_ONE_SIDED": False} if ok else None
        if row is not None and param_id in getattr(self, "param_specs", {}):
            row.update(self.param_specs[param_id])
        if row is not None:
            row.update(self.parameter_overrides)
        return repo.DictResult(row, "q-param")

    async def _fetch_chart(self, chart_id):
        return repo.DictResult(self.chart if chart_id == (self.chart or {}).get("CHART_ID") else None, "q-chart")

    async def _fetch_measurements(self, param_id, from_ts, to_ts, machine_id=None, product_id=None, limit=None):
        self.last_measurement_args = (param_id, machine_id, product_id)
        vals = self.values_by_param.get(param_id, self.values) if getattr(self, "values_by_param", None) else self.values
        df = measurements_frame(vals, first_id=1000 * param_id) if getattr(self, "frame_override", None) is None else self.frame_override
        df = df[(df["MEASURED_AT"] >= pd.Timestamp(from_ts)) & (df["MEASURED_AT"] < pd.Timestamp(to_ts))]
        if machine_id is not None and getattr(self, "frame_override", None) is not None:
            df = df[df["MACHINE_ID"] == machine_id]
        return repo.FrameResult(df if limit is None else df.head(limit), "q-meas")

    async def _select_exclusion_ids(self, *a):
        return repo.FrameResult(pd.DataFrame({"MEASUREMENT_ID": pd.Series(self.excluded_ids, dtype="int64")}), "q-excl")

    async def _fetch_limits(self, chart_id, from_ts, to_ts):
        df = pd.DataFrame(self.limits, columns=LIMIT_COLS)
        for c in ("VALID_FROM", "VALID_TO", "LOCKED_AT"):
            df[c] = pd.to_datetime(df[c], format="mixed", utc=(c == "LOCKED_AT"))
            if c == "LOCKED_AT":
                df[c] = df[c].dt.tz_localize(None)
        # same rule as the real query: [VALID_FROM, VALID_TO) overlaps [from_ts, to_ts); NULL VALID_TO is open-ended
        keep = (df["CHART_ID"] == chart_id) & (df["VALID_FROM"] < pd.Timestamp(to_ts)) & \
               (df["VALID_TO"].isna() | (df["VALID_TO"] > pd.Timestamp(from_ts)))
        df = df[keep].sort_values(["VALID_FROM", "LIMIT_ID"]).reset_index(drop=True)
        return repo.FrameResult(df, "q-limits")

    async def _insert_limits(self, **kw):
        self.inserted_limits.append(kw)
        lid = 500 + len(self.inserted_limits)
        self.limits.append({"LIMIT_ID": lid, "CHART_ID": kw["chart_id"], "CL": kw["cl"], "UCL": kw["ucl"],
                            "LCL": kw["lcl"], "SIGMA": kw["sigma"], "SIGMA_METHOD": kw["sigma_method"],
                            "N_POINTS": kw["n_points"], "LIMIT_SOURCE": kw["limit_source"],
                            "VALID_FROM": kw["valid_from"], "VALID_TO": kw["valid_to"], "LOCKED_BY": kw["locked_by"],
                            "LOCKED_AT": kw["locked_at"], "CONSTANTS_VERSION": kw["constants_version"],
                            "SOURCE_QUERY_ID": kw["source_query_id"], "BASELINE_FROM": kw.get("baseline_from"), "BASELINE_TO": kw.get("baseline_to")})
        return repo.InsertLimitsResult(lid, "q-insert-limits")

    async def _insert_chart(self, **kw):
        self.inserted_charts.append(kw)
        return repo.InsertChartResult(77, "q-insert-chart")

    async def _fetch_chart_rules(self, chart_id):
        return repo.FrameResult(pd.DataFrame(self.rules, columns=["RULE_CODE", "ENABLED", "PARAMS"]), "q-rules")


def chart_row(**kw):
    row = {"CHART_ID": 10, "PARAM_ID": 1, "CHART_TYPE": "I_MR", "SUBGROUP_MODE": "column", "SUBGROUP_SIZE": None,
           "SUBGROUP_SECONDS": None, "RULE_SET": "WE", "BASELINE_FROM": pd.Timestamp("2026-01-01 00:00"),
           "BASELINE_TO": pd.Timestamp("2026-01-01 00:10"), "LAMBDA": None, "EWMA_L": None, "CUSUM_K": None,
           "CUSUM_H": None, "IS_ACTIVE": True, "IS_CRITICAL": False}
    row.update(kw)
    return row


def _signals_methods():
    async def _insert_signals(self, chart_id, rows, window=None):
        self.signal_calls.append((chart_id, list(rows), window))
        self.stored_signals = list(rows)  # window replace: the new evaluation replaces the old one
        return repo.SignalsWriteResult(len(rows), 0, 0, "q-insert-signals")

    async def _fetch_signals(self, chart_id, param_id, from_ts, to_ts, rule_code=None):
        times = {1000 + i: pd.Timestamp("2026-01-01") + pd.Timedelta(minutes=i) for i in range(500)}
        recs = [
            {"SIGNAL_ID": i, "POINT_ID": r["point_id"], "MEASURED_AT": times[r["point_id"]], "RULE_CODE": r["rule_code"],
             "SIDE": r["side"], "SEVERITY": r["severity"], "PATTERN_POINT_IDS": json.dumps(r["pattern_point_ids"]),
             "LIMIT_ID": r["limit_id"], "DETECTED_AT": r["detected_at"], "ACKNOWLEDGED_BY": (self.acks.get(i) or (None,))[0],
             "ACKNOWLEDGED_AT": (self.acks.get(i) or (None, None))[1], "ACKNOWLEDGE_NOTE": (self.acks.get(i) or (None, None, None))[2]}
            for i, r in enumerate(self.stored_signals) if rule_code is None or r["rule_code"] == rule_code
        ]
        cols = ["SIGNAL_ID", "POINT_ID", "MEASURED_AT", "RULE_CODE", "SIDE", "SEVERITY", "PATTERN_POINT_IDS",
                "LIMIT_ID", "DETECTED_AT", "ACKNOWLEDGED_BY", "ACKNOWLEDGED_AT", "ACKNOWLEDGE_NOTE"]
        return repo.FrameResult(pd.DataFrame(recs, columns=cols), "q-fetch-signals")

    return _insert_signals, _fetch_signals


FakeRepo._insert_signals, FakeRepo._fetch_signals = _signals_methods()


async def _fetch_inspections(self, param_id, from_ts, to_ts, limit=None):
    df = self.inspections if self.inspections is not None else pd.DataFrame(
        columns=["INSPECTION_ID", "PARAM_ID", "INSPECTED_AT", "SAMPLE_SIZE", "DEFECTIVES", "DEFECTS", "OPPORTUNITIES", "UNITS"])
    if len(df):
        t = pd.to_datetime(df["INSPECTED_AT"])
        df = df[(t >= pd.Timestamp(from_ts)) & (t < pd.Timestamp(to_ts))]
    return repo.FrameResult(df if limit is None else df.head(limit), "q-insp")


FakeRepo._fetch_inspections = _fetch_inspections


async def _upload_readings(self, frame, replace=False):
    if self.upload_error is not None:
        raise self.upload_error
    self.uploads.append((frame, replace))
    pairs = list(frame[["MACHINE_ID", "TAG"]].drop_duplicates().itertuples(index=False, name=None))
    params = [{"param_id": 10 + i, "machine_id": m, "tag": t} for i, (m, t) in enumerate(pairs)]
    return repo.UploadResult(len(frame), params, frame["TS"].min().to_pydatetime(),
                             frame["TS"].max().to_pydatetime(), "q-upload")


FakeRepo._upload_readings = _upload_readings


async def _fetch_events(self, machine_id, from_ts, to_ts):
    cols = ["EVENT_ID", "MACHINE_ID", "EVENT_TYPE", "STARTED_AT", "ENDED_AT", "NOTE"]
    df = pd.DataFrame(self.events, columns=cols)
    df["STARTED_AT"] = pd.to_datetime(df["STARTED_AT"])
    return repo.FrameResult(df, "q-events")


FakeRepo._fetch_events = _fetch_events


async def _select_exclusion_reasons(self, param_id, t_from, t_to, machine_id, product_id):
    df = pd.DataFrame({"MEASUREMENT_ID": pd.Series(list(self.exclusion_reasons), dtype="int64"),
                       "REASON": pd.Series(list(self.exclusion_reasons.values()), dtype=object)})
    return repo.FrameResult(df, "q-reasons")


async def _fetch_measurement(self, measurement_id):
    known = {1000 + i for i in range(len(self.values))}
    row = {"MEASUREMENT_ID": measurement_id, "PARAM_ID": 1, "MACHINE_ID": "M1", "PRODUCT_ID": "P1",
           "MEASURED_AT": pd.Timestamp("2026-01-01"), "VALUE": 1.0, "QUALITY": 192} if measurement_id in known else None
    return repo.DictResult(row, "q-meas-one")


async def _set_exclusion(self, measurement_id, reason, excluded_by, excluded_at):
    self.exclusion_calls.append(("set", measurement_id, reason, excluded_by, excluded_at))
    self.exclusion_reasons[measurement_id] = reason
    if measurement_id not in self.excluded_ids:
        self.excluded_ids.append(measurement_id)
    return repo.ExecResult(1, "q-set-excl")


async def _clear_exclusion(self, measurement_id):
    self.exclusion_calls.append(("clear", measurement_id))
    self.exclusion_reasons.pop(measurement_id, None)
    return repo.ExecResult(1, "q-clear-excl")


FakeRepo._select_exclusion_reasons = _select_exclusion_reasons
FakeRepo._fetch_measurement = _fetch_measurement
FakeRepo._set_exclusion = _set_exclusion
FakeRepo._clear_exclusion = _clear_exclusion


async def _update_chart_config(self, chart_id, lam, ewma_l):
    if self.chart is None or chart_id != self.chart["CHART_ID"]:
        return repo.DictResult(None, "q-cfg")
    if lam is not None:
        self.chart["LAMBDA"] = lam
    if ewma_l is not None:
        self.chart["EWMA_L"] = ewma_l
    return repo.DictResult({"CHART_ID": chart_id, "LAMBDA": self.chart["LAMBDA"], "EWMA_L": self.chart["EWMA_L"]}, "q-cfg")


FakeRepo._update_chart_config = _update_chart_config


def inspections_frame(defectives, sizes, start="2026-01-01 00:00:00", step_minutes=1, first_id=5000, defects=None):
    t0 = pd.Timestamp(start)
    return pd.DataFrame({
        "INSPECTION_ID": [first_id + i for i in range(len(defectives))], "PARAM_ID": 1,
        "INSPECTED_AT": pd.to_datetime([t0 + pd.Timedelta(minutes=step_minutes * i) for i in range(len(defectives))]),
        "SAMPLE_SIZE": list(sizes), "DEFECTIVES": list(defectives), "DEFECTS": list(defects) if defects is not None else None, "OPPORTUNITIES": None, "UNITS": None})


async def _fetch_defect_classes(self, param_id):
    return repo.FrameResult(pd.DataFrame(self.defect_classes, columns=["DEFECT_CLASS_ID", "NAME", "WEIGHT"]), "q-classes")


async def _fetch_defect_counts(self, param_id, from_ts, to_ts):
    df = pd.DataFrame(self.defect_counts, columns=["INSPECTION_ID", "DEFECT_CLASS_ID", "DEFECT_COUNT"])
    ids = set(self._fetch_inspections_sync(from_ts, to_ts))
    return repo.FrameResult(df[df["INSPECTION_ID"].isin(ids)], "q-counts")


def _fetch_inspections_sync(self, from_ts, to_ts):
    df = self.inspections
    if df is None or not len(df):
        return []
    t = pd.to_datetime(df["INSPECTED_AT"])
    return df[(t >= pd.Timestamp(from_ts)) & (t < pd.Timestamp(to_ts))]["INSPECTION_ID"].tolist()


FakeRepo._fetch_defect_classes, FakeRepo._fetch_defect_counts = _fetch_defect_classes, _fetch_defect_counts
FakeRepo._fetch_inspections_sync = _fetch_inspections_sync


async def _fetch_msa_study(self, study_id):
    cols = ["STUDY_ID", "PART_NO", "OPERATOR_ID", "TRIAL_NO", "VALUE", "RATING", "REFERENCE_VALUE"]
    if self.msa_study is None or self.msa_study["STUDY_ID"] != study_id:
        return repo.MsaStudyResult(None, pd.DataFrame(columns=cols), "q-msa")
    df = pd.DataFrame([(study_id,) + tuple(r) for r in self.msa_readings], columns=cols)
    return repo.MsaStudyResult(self.msa_study, df, "q-msa")


FakeRepo._fetch_msa_study = _fetch_msa_study


async def _replace_chart_rules(self, chart_id, rule_set, rows):
    import json as _json
    self.rules = [(c, e, None if p in (None, "null") else _json.loads(p)) for c, e, p in rows]
    if self.chart is not None:
        self.chart["RULE_SET"] = rule_set
    return repo.DictResult({"CHART_ID": chart_id, "RULE_SET": rule_set}, "q-replace-rules")


FakeRepo._replace_chart_rules = _replace_chart_rules


async def _insert_audit(self, **kw):
    self.audit_log.append(kw)
    return repo.DictResult({"audited": True}, "q-audit")


async def _fetch_signal(self, chart_id, signal_id):
    if not 0 <= signal_id < len(self.stored_signals):
        return repo.DictResult(None, "q-sig")
    r = self.stored_signals[signal_id]
    a = self.acks.get(signal_id)
    return repo.DictResult({"SIGNAL_ID": signal_id, "CHART_ID": chart_id, "POINT_ID": r["point_id"], "RULE_CODE": r["rule_code"], "SIDE": r["side"],
                            "SEVERITY": r["severity"], "ACKNOWLEDGED_BY": a[0] if a else None, "ACKNOWLEDGED_AT": a[1] if a else None,
                            "ACKNOWLEDGE_NOTE": a[2] if a else None}, "q-sig")


async def _acknowledge_signal(self, chart_id, signal_id, user, note, at):
    if signal_id in self.acks:
        return repo.DictResult({"updated": 0}, "q-ack")
    self.acks[signal_id] = (user, at, note)
    return repo.DictResult({"updated": 1}, "q-ack")


FakeRepo._insert_audit, FakeRepo._fetch_signal, FakeRepo._acknowledge_signal = _insert_audit, _fetch_signal, _acknowledge_signal


# ---- SPC logic sheet: signal life cycle, charts of a parameter, exclusions, plans, revisions ----------------------------------------
_SIG_FIELDS = ("ACKNOWLEDGED_BY", "ACKNOWLEDGED_AT", "ACKNOWLEDGE_NOTE", "STATUS", "CAUSE_CODE", "ACTION_TEXT", "VERIFICATION", "CLOSED_BY", "CLOSED_AT")


def _sig_row(self, i, r):
    st = dict(self.sig_state.get(i, {}))
    if i in self.acks:
        st["ACKNOWLEDGED_BY"], st["ACKNOWLEDGED_AT"], st["ACKNOWLEDGE_NOTE"] = self.acks[i]
    return {"SIGNAL_ID": i, "CHART_ID": (self.chart or {}).get("CHART_ID", 10), "POINT_ID": r["point_id"], "RULE_CODE": r["rule_code"], "SIDE": r["side"], "SEVERITY": r["severity"],
            "LIMIT_ID": r["limit_id"], "DETECTED_AT": r["detected_at"], **{k: st.get(k) for k in _SIG_FIELDS}}


async def _fetch_signals2(self, chart_id, param_id, from_ts, to_ts, rule_code=None):
    times = {1000 + i: pd.Timestamp("2026-01-01") + pd.Timedelta(minutes=i) for i in range(500)}
    recs = []
    for i, r in enumerate(self.stored_signals):
        if rule_code is not None and r["rule_code"] != rule_code:
            continue
        recs.append({**self._sig_row(i, r), "MEASURED_AT": times[r["point_id"]], "PATTERN_POINT_IDS": json.dumps(r["pattern_point_ids"])})
    cols = ["SIGNAL_ID", "POINT_ID", "MEASURED_AT", "RULE_CODE", "SIDE", "SEVERITY", "PATTERN_POINT_IDS", "LIMIT_ID", "DETECTED_AT", *_SIG_FIELDS]
    return repo.FrameResult(pd.DataFrame(recs, columns=cols), "q-fetch-signals")


async def _fetch_signal2(self, chart_id, signal_id):
    if not 0 <= signal_id < len(self.stored_signals):
        return repo.DictResult(None, "q-sig")
    return repo.DictResult(self._sig_row(signal_id, self.stored_signals[signal_id]), "q-sig")


async def _fetch_signal_any(self, signal_id):
    return await self._fetch_signal2(None, signal_id)


async def _fetch_signals_of_charts(self, chart_ids, status=None):
    rows = [self._sig_row(i, r) for i, r in enumerate(self.stored_signals)]
    if status == "open":
        rows = [r for r in rows if r["STATUS"] in (None, "open")]
    elif status:
        rows = [r for r in rows if r["STATUS"] == status]
    return repo.FrameResult(pd.DataFrame(rows, columns=["SIGNAL_ID", "CHART_ID", "POINT_ID", "RULE_CODE", "SIDE", "SEVERITY", "LIMIT_ID", "DETECTED_AT", *_SIG_FIELDS]), "q-sigs")


async def _update_signal(self, signal_id, fields, require_status=None):
    cur = self.sig_state.setdefault(signal_id, {})
    if require_status is not None and cur.get("STATUS") not in require_status:
        return repo.DictResult({"updated": 0}, "q-upd")
    cur.update(fields)
    self.acks[signal_id] = (cur.get("ACKNOWLEDGED_BY"), cur.get("ACKNOWLEDGED_AT"), cur.get("ACKNOWLEDGE_NOTE"))
    return repo.DictResult({"updated": 1}, "q-upd")


async def _withdraw_signals_of_point(self, chart_ids, point_id, closed_by, at, reason):
    n = 0
    for i, r in enumerate(self.stored_signals):
        if int(r["point_id"]) == int(point_id) and self.sig_state.get(i, {}).get("STATUS") not in ("closed", "closed_no_cause"):
            self.sig_state.setdefault(i, {}).update(STATUS="closed", CAUSE_CODE="EXCLUDED_POINT", ACTION_TEXT=reason, CLOSED_BY=closed_by, CLOSED_AT=at)
            n += 1
    return repo.DictResult({"withdrawn": n}, "q-withdraw")


async def _fetch_charts_of_param(self, param_id):
    rows = [self.chart] if self.chart and self.chart.get("PARAM_ID") == param_id else []
    return repo.FrameResult(pd.DataFrame(rows, columns=list(chart_row().keys())), "q-charts")


async def _fetch_charts_of_machine(self, machine_id):
    rows = [self.chart] if self.chart else []
    return repo.FrameResult(pd.DataFrame(rows, columns=list(chart_row().keys())), "q-charts-m")


async def _fetch_event(self, event_id):
    for r in self.events:
        if r[0] == event_id:
            return repo.DictResult({"EVENT_ID": r[0], "MACHINE_ID": r[1], "EVENT_TYPE": r[2], "STARTED_AT": pd.Timestamp(r[3]), "ENDED_AT": None if r[4] is None else pd.Timestamp(r[4]), "NOTE": r[5]}, "q-ev")
    return repo.DictResult(None, "q-ev")


async def _set_exclusion_with_code(self, measurement_id, reason, excluded_by, excluded_at, code, event_id):
    self.exclusion_calls.append(("set", measurement_id, reason, excluded_by, excluded_at))
    self.exclusion_meta[measurement_id] = {"code": code, "event_id": event_id}
    self.exclusion_reasons[measurement_id] = reason
    if measurement_id not in self.excluded_ids:
        self.excluded_ids.append(measurement_id)
    return repo.ExecResult(1, "q-set-excl")


async def _fetch_exclusions_of_param(self, param_id):
    f = measurements_frame(self.values)
    rows = [{"MEASUREMENT_ID": int(m), "MEASURED_AT": f.loc[f["MEASUREMENT_ID"] == m, "MEASURED_AT"].iloc[0], "VALUE": float(f.loc[f["MEASUREMENT_ID"] == m, "VALUE"].iloc[0]), "REASON": r,
             "CODE": self.exclusion_meta.get(m, {}).get("code"), "EVENT_ID": self.exclusion_meta.get(m, {}).get("event_id"), "EXCLUDED_BY": "alice", "EXCLUDED_AT": pd.Timestamp("2026-01-02")}
            for m, r in self.exclusion_reasons.items() if (f["MEASUREMENT_ID"] == m).any()]
    return repo.FrameResult(pd.DataFrame(rows, columns=["MEASUREMENT_ID", "MEASURED_AT", "VALUE", "REASON", "CODE", "EVENT_ID", "EXCLUDED_BY", "EXCLUDED_AT"]), "q-excls")


async def _fetch_reaction_plan(self, chart_id):
    return repo.FrameResult(pd.DataFrame(self.reaction_plan, columns=["SEVERITY", "STEP_NO", "STEP_TEXT"]), "q-plan")


async def _replace_reaction_plan(self, chart_id, steps):
    self.reaction_plan = list(steps)
    return repo.DictResult({"steps": len(steps)}, "q-plan-w")


async def _set_chart_active(self, chart_id, active):
    if self.chart is not None:
        self.chart["IS_ACTIVE"] = active
    return repo.DictResult({"active": active}, "q-active")


async def _fetch_msa_studies_of_param(self, param_id):
    return repo.FrameResult(pd.DataFrame(self.msa_studies, columns=["STUDY_ID", "PARAM_ID", "STUDY_TYPE", "STUDY_DATE", "N_PARTS", "N_OPERATORS", "N_TRIALS"]), "q-msas")


async def _close_limit(self, limit_id, valid_to):
    for r in self.limits:
        if r["LIMIT_ID"] == limit_id and r.get("VALID_TO") is None:
            r["VALID_TO"] = valid_to
            return repo.DictResult({"updated": 1}, "q-close")
    return repo.DictResult({"updated": 0}, "q-close")


async def _insert_revision(self, **kw):
    rid = len(self.revisions) + 1
    self.revisions[rid] = {"REVISION_ID": rid, "CHART_ID": kw["chart_id"], "REQUESTED_BY": kw["requested_by"], "REQUESTED_AT": kw["requested_at"], "STATUS": kw["status"],
                           "CHANGE_EVENT_ID": kw["change_event_id"], "JUSTIFICATION": kw["justification"], "BASELINE_FROM": kw["baseline_from"], "BASELINE_TO": kw["baseline_to"],
                           "APPROVED_BY": None, "APPROVED_AT": None, "LIMIT_ID": None}
    return repo.DictResult({"revision_id": rid}, "q-rev")


async def _fetch_revision(self, revision_id):
    return repo.DictResult(self.revisions.get(revision_id), "q-rev")


async def _update_revision(self, revision_id, fields):
    self.revisions[revision_id].update(fields)
    return repo.DictResult({"updated": 1}, "q-rev-u")


_NEW = {"_sig_row": _sig_row, "_fetch_signals": _fetch_signals2, "_fetch_signal2": _fetch_signal2, "_fetch_signal": _fetch_signal2, "_fetch_signal_any": _fetch_signal_any,
        "_fetch_signals_of_charts": _fetch_signals_of_charts, "_update_signal": _update_signal, "_withdraw_signals_of_point": _withdraw_signals_of_point,
        "_fetch_charts_of_param": _fetch_charts_of_param, "_fetch_charts_of_machine": _fetch_charts_of_machine, "_fetch_event": _fetch_event,
        "_set_exclusion_with_code": _set_exclusion_with_code, "_fetch_exclusions_of_param": _fetch_exclusions_of_param, "_fetch_reaction_plan": _fetch_reaction_plan,
        "_replace_reaction_plan": _replace_reaction_plan, "_set_chart_active": _set_chart_active, "_fetch_msa_studies_of_param": _fetch_msa_studies_of_param,
        "_close_limit": _close_limit, "_insert_revision": _insert_revision, "_fetch_revision": _fetch_revision, "_update_revision": _update_revision}
for _k, _v in _NEW.items():
    setattr(FakeRepo, _k, _v)
_PATCHED = ("fetch_signal_any", "fetch_signals_of_charts", "update_signal", "withdraw_signals_of_point", "fetch_charts_of_param", "fetch_charts_of_machine", "fetch_event",
            "set_exclusion_with_code", "fetch_exclusions_of_param", "fetch_reaction_plan", "replace_reaction_plan", "set_chart_active", "fetch_msa_studies_of_param", "close_limit",
            "insert_revision", "fetch_revision", "update_revision")
_orig_init = FakeRepo.__init__


def _init(self, monkeypatch, *a, **k):
    self.sig_state, self.exclusion_meta, self.reaction_plan, self.msa_studies, self.revisions = {}, {}, [], [], {}
    _orig_init(self, monkeypatch, *a, **k)
    monkeypatch.setenv("APP_CONFIG", json.dumps({"GOOD_QUALITY_CODES": [192], "FREEZE_GUARDS": False, "EXCLUSION_GUARDS": False}))
    for name in _PATCHED:
        monkeypatch.setattr(repo, name, getattr(self, "_" + name))


FakeRepo.__init__ = _init


async def _insert_notice(self, chart_id, limit_id, kind, details, created_by, created_at):
    self.notices.append({"NOTICE_ID": len(self.notices) + 1, "CHART_ID": chart_id, "LIMIT_ID": limit_id, "KIND": kind, "DETAILS": details, "CREATED_AT": created_at, "CREATED_BY": created_by})
    return repo.DictResult({"inserted": 1}, "q-notice")


async def _fetch_notices(self, chart_id):
    rows = [n for n in self.notices if n["CHART_ID"] == chart_id]
    return repo.FrameResult(pd.DataFrame(rows, columns=["NOTICE_ID", "CHART_ID", "LIMIT_ID", "KIND", "DETAILS", "CREATED_AT", "CREATED_BY"]), "q-notices")


async def _fetch_audit_by_action(self, action):
    rows = [{"EVENT_AT": pd.Timestamp("2026-01-01"), "ACTOR": a["actor"], "ACTOR_ROLE": a["role"], "ACTION": a["action"], "ENTITY_TYPE": a["entity_type"], "ENTITY_ID": a["entity_id"],
             "DETAILS": a["details"]} for a in self.audit_log if a["action"] == action]
    return repo.FrameResult(pd.DataFrame(rows, columns=["EVENT_AT", "ACTOR", "ACTOR_ROLE", "ACTION", "ENTITY_TYPE", "ENTITY_ID", "DETAILS"]), "q-audit-by")


for _n, _f in (("_insert_notice", _insert_notice), ("_fetch_notices", _fetch_notices), ("_fetch_audit_by_action", _fetch_audit_by_action)):
    setattr(FakeRepo, _n, _f)
_PATCHED = _PATCHED + ("insert_notice", "fetch_notices", "fetch_audit_by_action")
_init2 = FakeRepo.__init__


def _init3(self, monkeypatch, *a, **k):
    self.notices = []
    _init2(self, monkeypatch, *a, **k)
    for name in ("insert_notice", "fetch_notices", "fetch_audit_by_action"):
        monkeypatch.setattr(repo, name, getattr(self, "_" + name))


FakeRepo.__init__ = _init3
