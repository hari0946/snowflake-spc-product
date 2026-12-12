"""One JSON-schema test per response model: validate REAL output against model_json_schema."""
import json

import pandas as pd
import pytest
from fastapi import FastAPI
from fastapi.routing import APIRoute
from fastapi.testclient import TestClient
from jsonschema import Draft202012Validator
from pydantic import TypeAdapter

from app import errors
from app.db import repo
from app.main import app
from app.api import events as events_api, previews as previews_api
from app.api import accounts as accounts_api, advisor as advisor_api, basic_stats as basic_stats_api, charts, health, parameters, readings, readings_csv as readings_csv_api, subgroups as subgroups_api, exclusions as exclusions_api, multivariate as multivariate_api, capability as capability_api, distribution_checks as dist_api, inference as inference_api, msa as msa_api, run_length as rl_api, supporting as sup_api, rules as rules_route, logic as logic_api
from tests.fakes import FakeRepo, chart_row
from tests.fixtures import SAMPLE_A
from app.models.schemas import ErrorBody, InsufficientDataBody, WindowTooLargeBody


def _strict_load(text: str):
    def bad(c):
        raise AssertionError(f"non-finite JSON constant {c}")

    return json.loads(text, parse_constant=bad)


def _assert_valid(model, body) -> None:
    schema = TypeAdapter(model).json_schema(mode="serialization")
    Draft202012Validator.check_schema(schema)
    errs = list(Draft202012Validator(schema).iter_errors(body))
    assert not errs, [e.message for e in errs]


def _stub_repo(monkeypatch):
    async def ins(sql, rows):
        return repo.ExecResult(len(list(rows)), "qid-i")

    async def sel(sensor_id, limit):
        df = pd.DataFrame([{
            "READING_ID": 1, "SENSOR_ID": "s", "MEASURED_AT": pd.Timestamp("2026-01-01"),
            "VALUE": 2.0, "SUBGROUP_ID": "g", "INGESTED_AT": pd.Timestamp("2026-01-02"),
        }])
        return repo.FrameResult(df, "qid-s")

    monkeypatch.setattr(repo, "execute_many", ins)
    monkeypatch.setattr(repo, "select_readings", sel)


def _call_health(c):
    return c.get("/health")


def _call_post_readings(c):
    return c.post("/api/v1/readings", json={"readings": [
        {"sensor_id": "s", "measured_at": "2026-01-01T00:00:00Z", "value": 1.0}]})


def _call_get_readings(c):
    return c.get("/api/v1/readings", params={"sensor_id": "s"})


def _call_get_parameter(c):
    return c.get("/api/v1/parameters/1")


def _call_post_chart(c):
    return c.post("/api/v1/charts", json={"param_id": 1, "chart_type": "I_MR", "subgroup_mode": "column",
                                          "rule_set": "WE", "baseline_from": "2026-01-01T00:00:00Z",
                                          "baseline_to": "2026-01-01T00:10:00Z"})


def _call_freeze(c):
    return c.post("/api/v1/charts/10/limits/freeze", headers={"X-User": "alice", "X-Role": "quality_engineer"})


def _call_series(c):
    return c.get("/api/v1/charts/10/series", params={"from": "2026-01-01T00:00:00Z", "to": "2026-01-02T00:00:00Z"})


REAL_FETCH_MSA = repo.fetch_msa_study
REAL_FETCH_INSPECTIONS = repo.fetch_inspections
REAL_FETCH_CHART = repo.fetch_chart       # taken before any fake replaces it


def _call_msa_preview(c):
    from unittest import mock
    readings = [{"part_no": 1, "operator_id": "A", "trial_no": i + 1, "value": 10.0 + 0.01 * (i % 3), "reference_value": 10.0} for i in range(25)]
    with mock.patch.object(repo, "fetch_msa_study", REAL_FETCH_MSA):
        return c.post("/api/v1/msa/studies/preview/bias", json={"param_id": 1, "study_type": "BIAS", "readings": readings})


_WIN = {"from": "2026-01-01T00:00:00Z", "to": "2026-01-02T00:00:00Z"}
_ROWS = {"rows": [{"sample_size": 100, "defectives": 4 + i % 3, "defects": 5 + i % 4, "opportunities": 4, "units": 100} for i in range(8)]}


def _call_dpmo_preview(c):
    from unittest import mock
    with mock.patch.object(repo, "fetch_inspections", REAL_FETCH_INSPECTIONS):      # it answers the typed rows without a database
        return c.post("/api/v1/quality/preview/dpmo", params={"param_id": 1, **_WIN}, json=_ROWS)


def _call_attribute_preview(c):
    from unittest import mock
    with mock.patch.object(repo, "fetch_inspections", REAL_FETCH_INSPECTIONS):      # it answers the typed rows without a database
        return c.post("/api/v1/quality/preview/attribute-capability", params={"param_id": 1, "model": "binomial", **_WIN}, json=_ROWS)


def _call_reliability_preview(c):
    return c.post("/api/v1/assets/M1/reliability-preview", params=_WIN, json={"events": [
        {"event_type": "BREAKDOWN", "started_at": "2026-01-01T02:00:00", "ended_at": "2026-01-01T03:00:00"},
        {"event_type": "BREAKDOWN", "started_at": "2026-01-01T09:00:00", "ended_at": "2026-01-01T09:30:00"}]})


def _call_rty(c):
    return c.post("/api/v1/calculators/rolled-throughput-yield", json={"steps": [{"units_in": 100, "first_pass_good": 95}, {"units_in": 95, "first_pass_good": 90}]})


def _call_preview(c):
    from unittest import mock
    with mock.patch.object(repo, "fetch_chart", REAL_FETCH_CHART):             # it answers the temporary preview chart without a database
        return _preview_request(c)


def _preview_request(c):
    return c.get("/api/v1/charts/preview/series", params={"param_id": 1, "chart_type": "I_MR", "machine_id": "M1", "from": "2026-01-01T00:00:00Z",
                                                         "to": "2026-01-02T00:00:00Z"})


def _call_signals(c):
    return c.get("/api/v1/charts/10/signals", params={"from": "2026-01-01T00:00:00Z", "to": "2026-01-02T00:00:00Z"})


def _call_recommend(c):
    return c.post("/api/v1/chart-advisor/recommend", json={
        "subject": {"param_id": 1}, "window": {"from": "2026-01-01T00:00:00Z", "to": "2026-01-02T00:00:00Z"},
        "intent": "prioritise"})


def _call_mean(c):
    return c.get("/api/v1/parameters/1/stats/mean", params={"from": "2026-01-01T00:00:00Z", "to": "2026-01-02T00:00:00Z",
                                                                  "machine_id": "M1", "product_id": "P1"})


def _call_median(c):
    return c.get("/api/v1/parameters/1/stats/median", params={"from": "2026-01-01T00:00:00Z", "to": "2026-01-02T00:00:00Z",
                                                              "machine_id": "M1", "product_id": "P1"})


def _call_upload_csv(c):
    csv = b"MACHINE_ID,TAG,TS,VALUE,QUALITY\nM1,T1,2026-01-01T00:00:00Z,12,192\nM1,T1,2026-01-01T00:01:00Z,15,192\n"
    return c.post("/api/v1/readings/csv", files={"file": ("r.csv", csv, "text/csv")})


def _call_upload_inspections(c):
    csv = b"MACHINE_ID,TAG,TS,SAMPLE_SIZE,DEFECTIVES,DEFECTS\nM1,T1,2026-01-01T00:00:00Z,50,2,3\nM1,T1,2026-01-01T00:01:00Z,50,1,1\n"
    return c.post("/api/v1/inspections/csv", files={"file": ("i.csv", csv, "text/csv")})


def _call_upload_events(c):
    csv = b"MACHINE_ID,EVENT_TYPE,STARTED_AT,ENDED_AT\nM1,BREAKDOWN,2026-01-01T08:00:00Z,2026-01-01T08:10:00Z\n"
    return c.post("/api/v1/events/csv", files={"file": ("e.csv", csv, "text/csv")})


def _call_upload_defects(c):
    csv = b"MACHINE_ID,TAG,TS,DEFECT_CLASS,DEFECT_COUNT,WEIGHT\nM1,T1,2026-01-01T00:00:00Z,SCRATCH,2,1\n"
    return c.post("/api/v1/defects/csv", files={"file": ("d.csv", csv, "text/csv")})


def _call_upload_defect_records(c):
    csv = (b"RECORD_TYPE,MACHINE_ID,TAG,TS,SAMPLE_SIZE,DEFECTIVES,DEFECTS,EVENT_TYPE,STARTED_AT\n"
           b"INSPECTION,M1,T1,2026-01-01T00:00:00Z,50,2,3,,\nEVENT,M1,,,,,,BREAKDOWN,2026-01-01T08:00:00Z\n")
    return c.post("/api/v1/defect-records/csv", files={"file": ("d.csv", csv, "text/csv")})


def _call_register(c):
    return c.post("/api/v1/auth/register", json={"name": "Test Person", "email": "Test.Person@Example.com", "password": "a long enough password"})


def _call_login(c):
    c.post("/api/v1/auth/register", json={"name": "Test Person", "email": "test.person@example.com", "password": "a long enough password"})
    return c.post("/api/v1/auth/login", json={"email": "test.person@example.com", "password": "a long enough password"})


def _call_me(c):
    return c.get("/api/v1/auth/me")


def _call_logout(c):
    return c.post("/api/v1/auth/logout")


def _call_gauge_stability(c):
    return c.get("/api/v1/parameters/1/gauge-stability", params={"from": "2026-01-01T00:00:00Z", "to": "2026-01-02T00:00:00Z", "machine_id": "M1", "product_id": "P1"})


def _call_mode(c):
    return c.get("/api/v1/parameters/1/stats/mode", params={"from": "2026-01-01T00:00:00Z", "to": "2026-01-02T00:00:00Z",
                                                            "machine_id": "M1", "product_id": "P1"})


def _call_range(c):
    return c.get("/api/v1/parameters/1/stats/range", params={"by": "all", "from": "2026-01-01T00:00:00Z",
                                                             "to": "2026-01-02T00:00:00Z", "machine_id": "M1", "product_id": "P1"})


def _call_variance(c):
    return c.get("/api/v1/parameters/1/stats/variance", params={"from": "2026-01-01T00:00:00Z", "to": "2026-01-02T00:00:00Z",
                                                                "machine_id": "M1", "product_id": "P1"})


def _call_stddev(c):
    return c.get("/api/v1/parameters/1/stats/stddev", params={"from": "2026-01-01T00:00:00Z", "to": "2026-01-02T00:00:00Z",
                                                              "machine_id": "M1", "product_id": "P1"})


def _call_pop_variance(c):
    return c.get("/api/v1/parameters/1/stats/population-variance",
                 params={"from": "2026-01-01T00:00:00Z", "to": "2026-01-02T00:00:00Z", "machine_id": "M1", "product_id": "P1"})


def _call_sem(c):
    return c.get("/api/v1/parameters/1/stats/sem", params={"from": "2026-01-01T00:00:00Z", "to": "2026-01-02T00:00:00Z",
                                                           "machine_id": "M1", "product_id": "P1"})


def _call_cv(c):
    return c.get("/api/v1/parameters/1/stats/cv", params={"from": "2026-01-01T00:00:00Z", "to": "2026-01-02T00:00:00Z",
                                                          "machine_id": "M1", "product_id": "P1"})


def _call_skewness(c):
    return c.get("/api/v1/parameters/1/stats/skewness", params={"from": "2026-01-01T00:00:00Z", "to": "2026-01-02T00:00:00Z",
                                                                "machine_id": "M1", "product_id": "P1"})


def _call_kurtosis(c):
    return c.get("/api/v1/parameters/1/stats/kurtosis", params={"from": "2026-01-01T00:00:00Z", "to": "2026-01-02T00:00:00Z",
                                                                "machine_id": "M1", "product_id": "P1"})


def _call_percentile(c):
    return c.get("/api/v1/parameters/1/stats/percentile", params={"p": [25, 75], "from": "2026-01-01T00:00:00Z",
                                                                  "to": "2026-01-02T00:00:00Z", "machine_id": "M1",
                                                                  "product_id": "P1"})


def _call_quartiles(c):
    return c.get("/api/v1/parameters/1/stats/quartiles", params={"from": "2026-01-01T00:00:00Z", "to": "2026-01-02T00:00:00Z",
                                                                 "machine_id": "M1", "product_id": "P1"})


def _call_mad(c):
    return c.get("/api/v1/parameters/1/stats/mad", params={"from": "2026-01-01T00:00:00Z", "to": "2026-01-02T00:00:00Z",
                                                           "machine_id": "M1", "product_id": "P1"})


def _call_zscores(c):
    return c.get("/api/v1/parameters/1/zscores", params={"mode": "descriptive", "from": "2026-01-01T00:00:00Z",
                                                         "to": "2026-01-02T00:00:00Z", "machine_id": "M1", "product_id": "P1"})


def _call_moving_range(c):
    return c.get("/api/v1/parameters/1/moving-range", params={"from": "2026-01-01T00:00:00Z", "to": "2026-01-02T00:00:00Z",
                                                              "machine_id": "M1", "product_id": "P1"})


def _call_pooled(c):
    return c.get("/api/v1/parameters/1/sigma/pooled", params={"subgroup_size": 5, "from": "2026-01-01T00:00:00Z",
                                                              "to": "2026-01-02T00:00:00Z", "machine_id": "M1", "product_id": "P1"})


def _call_grand_mean(c):
    return c.get("/api/v1/parameters/1/stats/grand-mean", params={"subgroup_size": 5, "from": "2026-01-01T00:00:00Z",
                                                                  "to": "2026-01-02T00:00:00Z", "machine_id": "M1",
                                                                  "product_id": "P1"})


def _call_mean_ci(c):
    return c.get("/api/v1/parameters/1/stats/mean-ci", params={"confidence": 0.95, "from": "2026-01-01T00:00:00Z",
                                                               "to": "2026-01-02T00:00:00Z", "machine_id": "M1",
                                                               "product_id": "P1"})


def _call_sigma_ci(c):
    return c.get("/api/v1/parameters/1/stats/sigma-ci", params={"confidence": 0.95, "from": "2026-01-01T00:00:00Z",
                                                                "to": "2026-01-02T00:00:00Z", "machine_id": "M1",
                                                                "product_id": "P1"})


def _call_tolerance(c):
    return c.get("/api/v1/parameters/1/stats/tolerance-interval",
                 params={"coverage": 0.99, "confidence": 0.95, "from": "2026-01-01T00:00:00Z",
                         "to": "2026-01-02T00:00:00Z", "machine_id": "M1", "product_id": "P1"})


def _call_prediction(c):
    return c.get("/api/v1/parameters/1/stats/prediction-interval",
                 params={"confidence": 0.95, "from": "2026-01-01T00:00:00Z", "to": "2026-01-02T00:00:00Z",
                         "machine_id": "M1", "product_id": "P1"})


def _call_subgroups(c):
    return c.get("/api/v1/parameters/1/subgroups", params={"n": 5, "from": "2026-01-01T00:00:00Z",
                                                           "to": "2026-01-02T00:00:00Z", "machine_id": "M1", "product_id": "P1"})


def _call_subgroup_stats(c):
    return c.get("/api/v1/parameters/1/subgroup-stats", params={"subgroup_size": 5, "from": "2026-01-01T00:00:00Z",
                                                                "to": "2026-01-02T00:00:00Z", "machine_id": "M1",
                                                                "product_id": "P1"})


def _call_centre_lines(c):
    return c.get("/api/v1/charts/10/centre-lines")


def _call_constants(c):
    return c.get("/api/v1/constants/5")


def _call_c4(c):
    return c.get("/api/v1/constants/c4", params={"n": 17})


def _call_sigma(c):
    return c.get("/api/v1/parameters/1/sigma", params={"method": "all", "subgroup_size": 5, "from": "2026-01-01T00:00:00Z",
                                                       "to": "2026-01-02T00:00:00Z", "machine_id": "M1", "product_id": "P1"})


def _call_trial(c):
    return c.post("/api/v1/charts/10/limits/trial")


def _call_exclusion(c):
    return c.patch("/api/v1/measurements/1000/exclusion", json={"is_excluded": True, "code": "BAD_BATCH", "reason": "bad batch 17"},
                   headers={"X-User": "alice", "X-Role": "quality_engineer"})


def _call_bulk_exclusion(c):
    async def ev(event_id):
        return repo.DictResult({"EVENT_ID": 7, "MACHINE_ID": "M1", "EVENT_TYPE": "TOOL_CHANGE", "STARTED_AT": pd.Timestamp("2026-01-01"), "ENDED_AT": None, "NOTE": None}, "q-ev")
    from unittest import mock
    with mock.patch.object(repo, "fetch_event", ev):
        return _bulk_post(c)


def _bulk_post(c):
    return c.post("/api/v1/measurements/exclusions/bulk", json={"measurement_ids": [1000, 1001], "code": "BAD_BATCH", "reason": "bad batch 17 scrapped", "event_id": 7},
                  headers={"X-User": "alice", "X-Role": "quality_engineer"})


def _call_normality_acceptance(c):
    return c.post("/api/v1/parameters/1/normality-acceptance", json={"reason": "very large n with a small skewness"}, headers={"X-User": "alice", "X-Role": "quality_engineer"})


def _call_correction(c):
    return c.post("/api/v1/measurements/1000/correction", json={"value": 2.5, "reason": "typed 25 instead of 2.5"}, headers={"X-User": "alice", "X-Role": "quality_engineer"})


# (method, path) -> request. Add a row for every new route; the completeness test enforces it.
def _call_variance_components(c):
    return c.get("/api/v1/charts/10/variance-components")


def _call_run_chart(c):
    return c.get("/api/v1/parameters/1/run-chart", params={"from": "2026-01-01T00:00:00Z", "to": "2026-01-02T00:00:00Z",
                                                           "machine_id": "M1", "product_id": "P1"})


def _call_event(c):
    return c.post("/api/v1/events", json={"machine_id": "M1", "event_type": "CORRECTIVE_ACTION", "started_at": "2026-01-01T06:00:00Z",
                  "reason": "nozzle replaced after the signal"}, headers={"X-User": "alice", "X-Role": "quality_engineer"})


def _call_spec_patch(c):
    return c.patch("/api/v1/parameters/1/specification", json={"lsl": 1.0, "usl": 9.0, "target": 5.0, "reason": "customer drawing revision C"},
                   headers={"X-User": "alice", "X-Role": "quality_engineer"})


def _call_chart_list(c):
    from unittest import mock

    async def catalog():
        row = {"CHART_ID": 1, "PARAM_ID": 1, "CHART_TYPE": "I_MR", "SUBGROUP_MODE": "column", "SUBGROUP_SIZE": None, "RULE_SET": "WE", "IS_ACTIVE": True, "CHART_MACHINE_ID": None,
               "CHART_PRODUCT_ID": None, "MACHINE_ID": "M1", "TAG": "T1", "UOM": None, "N_FROZEN": 1, "M_FIRST_AT": pd.Timestamp("2026-01-01"), "M_LAST_AT": pd.Timestamp("2026-01-02"),
               "M_ROWS": 4, "I_FIRST_AT": pd.NaT, "I_LAST_AT": pd.NaT, "I_ROWS": None, "E_FIRST_AT": pd.NaT, "E_LAST_AT": pd.NaT, "E_ROWS": None}
        return repo.FrameResult(pd.DataFrame([row]), "q-charts")
    with mock.patch.object(repo, "fetch_chart_catalog", catalog):
        return c.get("/api/v1/charts")


def _call_parameter_list(c):
    from unittest import mock

    async def catalog():
        return repo.FrameResult(pd.DataFrame([{"PARAM_ID": 1, "MACHINE_ID": "M1", "TAG": "T1", "UOM": None, "PRODUCT_ID": "P1", "FIRST_AT": pd.Timestamp("2026-01-01"),
                                               "LAST_AT": pd.Timestamp("2026-01-02"), "N_READINGS": 4}]), "q-catalog")
    with mock.patch.object(repo, "fetch_parameter_catalog", catalog):
        return c.get("/api/v1/parameters")


def _call_flags_patch(c):
    return c.patch("/api/v1/parameters/1/flags", json={"expected_drift": True, "reason": "tool wear is expected between tool changes"},
                   headers={"X-User": "alice", "X-Role": "quality_engineer"})


def _call_msa_study(c):
    return c.post("/api/v1/msa/studies", json={"param_id": 1, "study_type": "GRR", "readings": [
        {"part_no": 1, "operator_id": "op1", "trial_no": 1, "value": 10.0}, {"part_no": 1, "operator_id": "op1", "trial_no": 2, "value": 10.1}]},
        headers={"X-User": "alice", "X-Role": "quality_engineer"})


def _call_pre_control_log(c):
    return c.post("/api/v1/parameters/1/pre-control/log", params={"from": "2026-01-01T00:00:00Z", "to": "2026-01-02T00:00:00Z",
                  "machine_id": "M1", "product_id": "P1"}, headers={"X-User": "alice", "X-Role": "operator"})


def _call_pre_control(c):
    return c.get("/api/v1/parameters/1/pre-control", params={"from": "2026-01-01T00:00:00Z", "to": "2026-01-02T00:00:00Z",
                                                             "machine_id": "M1", "product_id": "P1"})


def _call_put_config(c):
    return c.put("/api/v1/charts/10/config", json={"lambda": 0.2, "L": 3.0})


def _call_model_fit(c):
    return c.post("/api/v1/charts/10/model/fit")


def _mv_call(path, extra=None):
    """Multivariate routes need two correlated parameters: patch the reads for the duration of the call."""
    import numpy as np
    from unittest import mock
    x = np.random.default_rng(1).multivariate_normal([10, 5], [[2.5, 1.0], [1.0, 2.0]], size=60)

    async def meas(param_id, from_ts, to_ts, machine_id=None, product_id=None, limit=None):
        from tests.fakes import measurements_frame
        return repo.FrameResult(measurements_frame(x[:, param_id - 1].tolist(), first_id=1000 * param_id), "q")

    async def par(param_id):
        return repo.DictResult({"PARAM_ID": param_id, "MACHINE_ID": "M1", "TAG": "T", "UOM": None, "LSL": 1.0, "USL": 19.0, "TARGET": None,
                                "RESOLUTION": None, "IS_ONE_SIDED": False}, "q")

    win = {"from": "2026-01-01T00:00:00Z", "to": "2026-01-02T00:00:00Z"}
    body = {"param_ids": [1, 2], "baseline": win, **(extra or {})}
    if path.endswith("/mahalanobis"):
        body = {"param_ids": [1, 2], "reference": win}
    if path.endswith("/regression/multiple"):
        body = {"param_y": 1, "params_x": [2], "window": win}
    if path.endswith("/multivariate-capability"):
        body = {"param_ids": [1, 2], "window": win}

    def call(c):
        with mock.patch.object(repo, "fetch_measurements", meas), mock.patch.object(repo, "fetch_parameter", par):
            return c.post("/api/v1/analysis" + path, json=body)
    return call


def _cap_call(method, path, params=None, json=None):
    """Capability routes need 60+ readings, a specification and inspections: patch the reads for the duration of the call."""
    import numpy as np
    from unittest import mock
    x = np.random.default_rng(3).normal(13.5, 1.8, 60).round(2)

    async def meas(param_id, from_ts, to_ts, machine_id=None, product_id=None, limit=None):
        from tests.fakes import measurements_frame
        df = measurements_frame(x.tolist())
        return repo.FrameResult(df[(df["MEASURED_AT"] >= pd.Timestamp(from_ts)) & (df["MEASURED_AT"] < pd.Timestamp(to_ts))], "q")

    async def par(param_id):
        return repo.DictResult({"PARAM_ID": 1, "MACHINE_ID": "M1", "TAG": "T", "UOM": None, "LSL": 8.0, "USL": 19.0, "TARGET": 13.0,
                                "RESOLUTION": None, "IS_ONE_SIDED": False}, "q")

    async def insp(param_id, from_ts, to_ts, limit=None):
        from tests.fakes import inspections_frame
        f = inspections_frame([5, 6, 4, 5, 7], [100] * 5, defects=[3, 4, 2, 5, 6])
        f["OPPORTUNITIES"], f["UNITS"] = 4, 100
        return repo.FrameResult(f, "q")

    win = {"from": "2026-01-01T00:00:00Z", "to": "2026-01-02T00:00:00Z"}

    def call(c):
        with mock.patch.object(repo, "fetch_measurements", meas), mock.patch.object(repo, "fetch_parameter", par),                 mock.patch.object(repo, "fetch_inspections", insp):
            return c.request(method, path, params={**(win if json is None else {}), **(params or {})}, json=json)
    return call


def _grp_call(path, body=None, params=None):
    """Grouped-comparison routes need readings from several machines (and defect classes for the Pareto): patch the reads."""
    import numpy as np
    from unittest import mock
    x = np.random.default_rng(3).normal(13.5, 1.8, 60).round(2)

    async def meas(param_id, from_ts, to_ts, machine_id=None, product_id=None, limit=None):
        from tests.fakes import measurements_frame
        df = measurements_frame(x.tolist())
        df["MACHINE_ID"] = ["A", "B", "C"] * 20
        return repo.FrameResult(df, "q")

    async def par(param_id):
        return repo.DictResult({"PARAM_ID": 1, "MACHINE_ID": "M1", "TAG": "T", "UOM": None, "LSL": 8.0, "USL": 19.0, "TARGET": 13.0,
                                "RESOLUTION": None, "IS_ONE_SIDED": False}, "q")

    async def classes(param_id):
        return repo.FrameResult(pd.DataFrame({"DEFECT_CLASS_ID": [1, 2], "NAME": ["Scratch", "Dent"], "WEIGHT": [1.0, 1.0]}), "q")

    async def counts(param_id, a, b):
        return repo.FrameResult(pd.DataFrame({"INSPECTION_ID": [1, 2], "DEFECT_CLASS_ID": [1, 2], "DEFECT_COUNT": [7, 3]}), "q")

    def call(c):
        with mock.patch.object(repo, "fetch_measurements", meas), mock.patch.object(repo, "fetch_parameter", par),                 mock.patch.object(repo, "fetch_defect_classes", classes), mock.patch.object(repo, "fetch_defect_counts", counts):
            return c.request("POST" if body is not None else "GET", path, json=body, params=params)
    return call


_QEH = {"X-User": "alice", "X-Role": "quality_engineer"}


def _msa_call(path, kind="cube", method="POST", params=None, json=None, headers=None):
    """MSA routes read a study (header + readings): patch the study read for the duration of the call."""
    import numpy as np
    from unittest import mock
    cube = np.array([[[10.1, 10.2], [10.3, 10.2]], [[12.0, 12.1], [12.2, 12.1]], [[14.1, 14.0], [14.2, 14.3]]])
    if kind == "cube":
        rows = [(p + 1, f"op{o + 1}", t + 1, float(cube[p, o, t]), None, None) for p in range(3) for o in range(2) for t in range(2)]
    elif kind == "single":
        rows = [(1, "op1", i + 1, v, None, 10.0) for i, v in enumerate([10.1, 10.3, 10.2, 10.0, 10.2, 10.3, 10.1, 10.2])]
    elif kind == "stable25":
        rng0 = np.random.default_rng(3)
        rows = [(i + 1, "op1", 1, float(10 + rng0.normal(0, 0.01)), None, 10.0) for i in range(25)]
    elif kind == "linearity":
        rows = [(1, "op1", i + 1, 2.0 * (j + 1) + 0.05 * (j + 1) + 0.01 * i, None, 2.0 * (j + 1)) for j in range(5) for i in range(3)]
    else:
        rng = np.random.default_rng(1)
        rows = [(pt + 1, op, tr, None, float(pt % 2 if rng.random() > 0.05 else 1 - pt % 2), float(pt % 2)) for pt in range(40) for op in ("A", "B") for tr in (1, 2)]
    cols = ["STUDY_ID", "PART_NO", "OPERATOR_ID", "TRIAL_NO", "VALUE", "RATING", "REFERENCE_VALUE"]

    async def study(study_id):
        return repo.MsaStudyResult({"STUDY_ID": 5, "PARAM_ID": 1, "STUDY_TYPE": "X", "STUDY_DATE": None, "N_PARTS": 3, "N_OPERATORS": 2, "N_TRIALS": 2},
                                   pd.DataFrame([(5,) + r for r in rows], columns=cols), "q")

    async def par(param_id):
        return repo.DictResult({"PARAM_ID": 1, "MACHINE_ID": "M1", "TAG": "T", "UOM": None, "LSL": 8.0, "USL": 10.0, "TARGET": 9.0,
                                "RESOLUTION": None, "IS_ONE_SIDED": False}, "q")

    def call(c):
        with mock.patch.object(repo, "fetch_msa_study", study), mock.patch.object(repo, "fetch_parameter", par):
            return c.request(method, path, params=params, json=json, headers=headers)
    return call


def _ack_call(c):
    """Acknowledging needs a stored signal: patch the two signal reads."""
    from datetime import datetime
    from unittest import mock

    async def sig(chart_id, signal_id):
        return repo.DictResult({"SIGNAL_ID": signal_id, "CHART_ID": chart_id, "POINT_ID": 9007199254740993, "RULE_CODE": "beyond_limit", "SIDE": "UPPER",
                                "SEVERITY": "high", "ACKNOWLEDGED_BY": None, "ACKNOWLEDGED_AT": None, "ACKNOWLEDGE_NOTE": None}, "q")

    async def ack(chart_id, signal_id, user, note, at):
        return repo.DictResult({"updated": 1}, "q")
    with mock.patch.object(repo, "fetch_signal", sig), mock.patch.object(repo, "acknowledge_signal", ack):
        return c.post("/api/v1/charts/10/signals/3/acknowledge", json={"note": "checked"}, headers={"X-User": "alice", "X-Role": "quality_engineer"})


CASES = {
    ("GET", "/health"): _call_health,
    ("POST", "/api/v1/analysis/multivariate/t2"): _mv_call("/multivariate/t2"),
    ("POST", "/api/v1/analysis/multivariate/t2-subgroups"): _mv_call("/multivariate/t2-subgroups", {"subgroup_size": 5}),
    ("POST", "/api/v1/analysis/multivariate/mewma"): _mv_call("/multivariate/mewma", {"lambda": 0.2}),
    ("POST", "/api/v1/analysis/multivariate/mcusum"): _mv_call("/multivariate/mcusum"),
    ("POST", "/api/v1/analysis/multivariate/pca"): _mv_call("/multivariate/pca"),
    ("POST", "/api/v1/analysis/multivariate/generalized-variance"): _mv_call("/multivariate/generalized-variance", {"subgroup_size": 5}),
    ("POST", "/api/v1/analysis/mahalanobis"): _mv_call("/mahalanobis"),
    ("POST", "/api/v1/analysis/multivariate-capability"): _mv_call("/multivariate-capability"),
    ("GET", "/api/v1/parameters/{param_id}/capability"): _cap_call("GET", "/api/v1/parameters/1/capability"),
    ("GET", "/api/v1/parameters/{param_id}/capability/non-normal"): _cap_call("GET", "/api/v1/parameters/1/capability/non-normal"),
    ("GET", "/api/v1/parameters/{param_id}/capability/attribute"): _cap_call("GET", "/api/v1/parameters/1/capability/attribute"),
    ("POST", "/api/v1/parameters/{param_id}/transform/box-cox/fit"): _cap_call("POST", "/api/v1/parameters/1/transform/box-cox/fit"),
    ("POST", "/api/v1/parameters/{param_id}/transform/johnson/fit"): _cap_call("POST", "/api/v1/parameters/1/transform/johnson/fit"),
    ("GET", "/api/v1/parameters/{param_id}/taguchi-loss"): _cap_call("GET", "/api/v1/parameters/1/taguchi-loss", {"cost_at_lsl": 50, "cost_at_usl": 50}),
    ("GET", "/api/v1/quality/dpmo"): _cap_call("GET", "/api/v1/quality/dpmo", {"param_id": 1}),
    ("POST", "/api/v1/calculators/z-shift"): _cap_call("POST", "/api/v1/calculators/z-shift", json={"z_st": 4.5}),
    ("POST", "/api/v1/calculators/taguchi-loss"): _cap_call("POST", "/api/v1/calculators/taguchi-loss", json={"y": 11, "target": 10, "limit": 12, "cost_at_limit": 50}),
    ("GET", "/api/v1/parameters/{param_id}/histogram"): _cap_call("GET", "/api/v1/parameters/1/histogram"),
    ("GET", "/api/v1/parameters/{param_id}/boxplot"): _cap_call("GET", "/api/v1/parameters/1/boxplot"),
    ("GET", "/api/v1/parameters/{param_id}/normality"): _cap_call("GET", "/api/v1/parameters/1/normality"),
    ("GET", "/api/v1/parameters/{param_id}/probability-plot"): _cap_call("GET", "/api/v1/parameters/1/probability-plot"),
    ("POST", "/api/v1/parameters/{param_id}/distribution-fit"): _cap_call("POST", "/api/v1/parameters/1/distribution-fit"),
    ("GET", "/api/v1/parameters/{param_id}/outliers/modified-z"): _cap_call("GET", "/api/v1/parameters/1/outliers/modified-z"),
    ("GET", "/api/v1/parameters/{param_id}/outliers/grubbs"): _cap_call("GET", "/api/v1/parameters/1/outliers/grubbs"),
    ("GET", "/api/v1/parameters/{param_id}/outliers/dixon"): _cap_call("GET", "/api/v1/parameters/1/outliers/dixon",
                                                                     {"to": "2026-01-01T00:20:00Z"}),                        # 20 readings: the test takes 3 to 30
    ("GET", "/api/v1/parameters/{param_id}/autocorrelation"): _cap_call("GET", "/api/v1/parameters/1/autocorrelation"),
    ("GET", "/api/v1/parameters/{param_id}/independence-test"): _cap_call("GET", "/api/v1/parameters/1/independence-test"),
    ("GET", "/api/v1/parameters/{param_id}/runs-test"): _cap_call("GET", "/api/v1/parameters/1/runs-test"),
    ("GET", "/api/v1/parameters/{param_id}/trend-test"): _cap_call("GET", "/api/v1/parameters/1/trend-test"),
    ("POST", "/api/v1/analysis/ks"): _cap_call("POST", "/api/v1/analysis/ks", json={"param_id": 1, "window": {"from": "2026-01-01T00:00:00Z", "to": "2026-01-02T00:00:00Z"}, "params": [13.5, 1.8]}),
    ("POST", "/api/v1/analysis/chi-square-gof"): _cap_call("POST", "/api/v1/analysis/chi-square-gof", json={"observed": [8, 12, 20, 6, 4], "expected": [6, 14, 18, 8, 4]}),
    ("POST", "/api/v1/analysis/outliers/grubbs"): _cap_call("POST", "/api/v1/analysis/outliers/grubbs", json={"param_id": 1, "window": {"from": "2026-01-01T00:00:00Z", "to": "2026-01-02T00:00:00Z"}}),
    ("POST", "/api/v1/analysis/outliers/dixon"): _cap_call("POST", "/api/v1/analysis/outliers/dixon", json={"values": [10, 11, 11, 12, 12, 12, 13, 15, 20]}),
    ("POST", "/api/v1/analysis/t-test/one-sample"): _cap_call("POST", "/api/v1/analysis/t-test/one-sample", json={"param_id": 1, "window": {"from": "2026-01-01T00:00:00Z", "to": "2026-01-02T00:00:00Z"}}),
    ("POST", "/api/v1/analysis/t-test/two-sample"): _cap_call("POST", "/api/v1/analysis/t-test/two-sample", json={"param_id": 1, "group_a": {"window": {"from": "2026-01-01T00:30:00Z", "to": "2026-01-02T00:00:00Z"}}, "group_b": {"window": {"from": "2026-01-01T00:00:00Z", "to": "2026-01-01T00:30:00Z"}}}),
    ("POST", "/api/v1/analysis/t-test/paired"): _cap_call("POST", "/api/v1/analysis/t-test/paired", json={"param_id": 1, "condition_a": {"window": {"from": "2026-01-01T00:00:00Z", "to": "2026-01-02T00:00:00Z"}}, "condition_b": {"window": {"from": "2026-01-01T00:00:00Z", "to": "2026-01-02T00:00:00Z"}}}),
    ("POST", "/api/v1/analysis/variance-test/two-sample"): _cap_call("POST", "/api/v1/analysis/variance-test/two-sample", json={"param_id": 1, "group_a": {"window": {"from": "2026-01-01T00:00:00Z", "to": "2026-01-01T00:30:00Z"}}, "group_b": {"window": {"from": "2026-01-01T00:30:00Z", "to": "2026-01-01T01:00:00Z"}}}),
    ("POST", "/api/v1/analysis/mann-whitney"): _cap_call("POST", "/api/v1/analysis/mann-whitney", json={"param_id": 1, "group_a": {"window": {"from": "2026-01-01T00:00:00Z", "to": "2026-01-01T00:30:00Z"}}, "group_b": {"window": {"from": "2026-01-01T00:30:00Z", "to": "2026-01-01T01:00:00Z"}}}),
    ("POST", "/api/v1/analysis/proportion-test"): _cap_call("POST", "/api/v1/analysis/proportion-test", json={"mode": "one", "p0": 0.05, "group_a": {"defectives": 12, "n": 100}}),
    ("POST", "/api/v1/analysis/chi-square-independence"): _cap_call("POST", "/api/v1/analysis/chi-square-independence", json={"table": [[20, 10], [15, 35]]}),
    ("POST", "/api/v1/analysis/correlation"): _cap_call("POST", "/api/v1/analysis/correlation", json={"param_x": 1, "param_y": 1, "window": {"from": "2026-01-01T00:00:00Z", "to": "2026-01-02T00:00:00Z"}}),
    ("GET", "/api/v1/analysis/correlation-matrix"): _cap_call("GET", "/api/v1/analysis/correlation-matrix", {"param_ids": "1,2", "from": "2026-01-01T00:00:00Z", "to": "2026-01-02T00:00:00Z"}),
    ("POST", "/api/v1/analysis/regression/simple"): _cap_call("POST", "/api/v1/analysis/regression/simple", json={"param_x": 1, "param_y": 1, "window": {"from": "2026-01-01T00:00:00Z", "to": "2026-01-02T00:00:00Z"}}),
    ("POST", "/api/v1/calculators/sample-size"): _cap_call("POST", "/api/v1/calculators/sample-size", json={"sigma": 1.5, "delta": 1}),
    ("POST", "/api/v1/calculators/power"): _cap_call("POST", "/api/v1/calculators/power", json={"sigma": 1.5, "delta": 1, "n": 37}),
    ("POST", "/api/v1/analysis/variance-test/levene"): _grp_call("/api/v1/analysis/variance-test/levene", {"param_id": 1, "group_by": "machine", "window": {"from": "2026-01-01T00:00:00Z", "to": "2026-01-02T00:00:00Z"}}),
    ("POST", "/api/v1/analysis/variance-test/bartlett"): _grp_call("/api/v1/analysis/variance-test/bartlett", {"param_id": 1, "group_by": "machine", "window": {"from": "2026-01-01T00:00:00Z", "to": "2026-01-02T00:00:00Z"}}),
    ("POST", "/api/v1/analysis/anova/one-way"): _grp_call("/api/v1/analysis/anova/one-way", {"param_id": 1, "group_by": "machine", "window": {"from": "2026-01-01T00:00:00Z", "to": "2026-01-02T00:00:00Z"}}),
    ("POST", "/api/v1/analysis/anova/tukey"): _grp_call("/api/v1/analysis/anova/tukey", {"param_id": 1, "group_by": "machine", "window": {"from": "2026-01-01T00:00:00Z", "to": "2026-01-02T00:00:00Z"}}),
    ("POST", "/api/v1/analysis/kruskal-wallis"): _grp_call("/api/v1/analysis/kruskal-wallis", {"param_id": 1, "group_by": "machine", "window": {"from": "2026-01-01T00:00:00Z", "to": "2026-01-02T00:00:00Z"}}),
    ("POST", "/api/v1/analysis/variance-components"): _grp_call("/api/v1/analysis/variance-components", {"param_id": 1, "nesting": ["machine"], "window": {"from": "2026-01-01T00:00:00Z", "to": "2026-01-02T00:00:00Z"}}),
    ("GET", "/api/v1/quality/pareto"): _grp_call("/api/v1/quality/pareto", None, {"param_id": 1, "from": "2026-01-01T00:00:00Z", "to": "2026-01-02T00:00:00Z"}),
    ("POST", "/api/v1/analysis/regression/multiple"): _mv_call("/regression/multiple"),
    ("POST", "/api/v1/msa/studies/{study_id}/grr"): _msa_call("/api/v1/msa/studies/5/grr", "cube"),
    ("POST", "/api/v1/msa/studies/{study_id}/bias"): _msa_call("/api/v1/msa/studies/5/bias", "single"),
    ("POST", "/api/v1/msa/studies/{study_id}/linearity"): _msa_call("/api/v1/msa/studies/5/linearity", "linearity", params={"process_variation": 2.0}),
    ("POST", "/api/v1/msa/studies/{study_id}/type1"): _msa_call("/api/v1/msa/studies/5/type1", "single"),
    ("POST", "/api/v1/msa/studies/{study_id}/attribute-agreement"): _msa_call("/api/v1/msa/studies/5/attribute-agreement", "attr"),
    ("GET", "/api/v1/msa/studies/{study_id}/stability"): _msa_call("/api/v1/msa/studies/5/stability", "single", "GET"),
    ("POST", "/api/v1/msa/studies/{study_id}/stability/freeze"): _msa_call("/api/v1/msa/studies/5/stability/freeze", "stable25", headers=_QEH),
    ("POST", "/api/v1/msa/studies/{study_id}/stability/master-replaced"): _msa_call("/api/v1/msa/studies/5/stability/master-replaced", "single", json={"reason": "master damaged and replaced"}, headers=_QEH),
    ("POST", "/api/v1/calculators/uncertainty"): _msa_call("/api/v1/calculators/uncertainty", "cube", json={"sources": [{"source": "g", "type": "B", "value": 0.03, "distribution": "standard"}]}),
    ("GET", "/api/v1/charts/{chart_id}/arl"): lambda c: c.get("/api/v1/charts/10/arl", params={"shift": 1.0, "interval_seconds": 3600}),
    ("POST", "/api/v1/calculators/arl"): lambda c: c.post("/api/v1/calculators/arl", json={"chart_family": "xbar", "n": 5, "shift": 1.0}),
    ("POST", "/api/v1/calculators/xbar-power"): lambda c: c.post("/api/v1/calculators/xbar-power", json={"n": 5, "shift_sigma": 1.0}),
    ("POST", "/api/v1/calculators/ats"): lambda c: c.post("/api/v1/calculators/ats", json={"arl": 2, "interval": 3600}),
    ("POST", "/api/v1/calculators/subgroup-size"): lambda c: c.post("/api/v1/calculators/subgroup-size", json={"shift_sigma": 1.0}),
    ("GET", "/api/v1/rule-sets/arl"): lambda c: c.get("/api/v1/rule-sets/arl", params={"rules": "WE1,WE2"}),
    ("POST", "/api/v1/sampling/oc-curve"): lambda c: c.post("/api/v1/sampling/oc-curve", json={"n": 50, "c": 2}),
    ("POST", "/api/v1/sampling/aoq"): lambda c: c.post("/api/v1/sampling/aoq", json={"lot_size": 1000, "n": 50, "c": 2, "p": 0.02}),
    ("POST", "/api/v1/sampling/variables/decide"): lambda c: c.post("/api/v1/sampling/variables/decide", json={"values": [12, 15, 11, 14, 13, 16, 12, 14, 15, 13], "k": 1.5, "usl": 19}),
    ("POST", "/api/v1/sampling/variables/design"): lambda c: c.post("/api/v1/sampling/variables/design", json={"p1": 0.01, "alpha": 0.05, "p2": 0.08, "beta": 0.1}),
    ("POST", "/api/v1/sampling/sprt/design"): lambda c: c.post("/api/v1/sampling/sprt/design", json={"p0": 0.01, "p1": 0.05, "alpha": 0.05, "beta": 0.1}),
    ("POST", "/api/v1/sampling/sprt/evaluate"): lambda c: c.post("/api/v1/sampling/sprt/evaluate", json={"design": {"p0": 0.01, "p1": 0.05, "alpha": 0.05, "beta": 0.1}, "results": [0, 1, 0]}),
    ("POST", "/api/v1/reliability/weibull/fit"): lambda c: c.post("/api/v1/reliability/weibull/fit", json={"failures": [50, 60, 80, 90, 110, 130, 150], "suspensions": [200]}),
    ("POST", "/api/v1/reliability/weibull/evaluate"): lambda c: c.post("/api/v1/reliability/weibull/evaluate", json={"beta": 2, "eta": 100, "t": 50}),
    ("POST", "/api/v1/calculators/oee"): lambda c: c.post("/api/v1/calculators/oee", json={"rows": [{"planned_min": 480, "run_min": 432, "total_count": 410, "good_count": 400, "ideal_cycle_min": 1}]}),
    ("POST", "/api/v1/calculators/copq"): lambda c: c.post("/api/v1/calculators/copq", json={"entries": [{"period": "2026-01", "category": "internal_failure", "amount": 100}]}),
    ("POST", "/api/v1/doe/effects"): lambda c: c.post("/api/v1/doe/effects", json={"levels": [[-1, -1], [1, -1], [-1, 1], [1, 1]], "responses": [[10], [14], [11], [17]]}),
    ("POST", "/api/v1/sampling/plan"): lambda c: c.post("/api/v1/sampling/plan", json={"aql": 0.01, "ltpd": 0.08}),
    ("POST", "/api/v1/doe/design"): lambda c: c.post("/api/v1/doe/design", json={"factor_names": ["A", "B", "C"]}),
    ("POST", "/api/v1/doe/rsm"): lambda c: c.post("/api/v1/doe/rsm", json={"x": [[-1], [0], [1]], "y": [8, 10, 9]}),
    ("POST", "/api/v1/doe/signal-to-noise"): lambda c: c.post("/api/v1/doe/signal-to-noise", json={"levels": [[-1], [1]], "responses": [[10, 12, 11], [20, 22, 21]], "type": "larger"}),
    ("GET", "/api/v1/assets/{machine_id}/reliability"): lambda c: c.get("/api/v1/assets/M1/reliability", params={"from": "2026-01-01T00:00:00Z", "to": "2026-01-05T00:00:00Z"}),
    ("GET", "/api/v1/rules"): lambda c: c.get("/api/v1/rules"),
    ("PUT", "/api/v1/charts/{chart_id}/rules"): lambda c: c.put("/api/v1/charts/10/rules", json={"rule_set": "NELSON", "acknowledge_false_alarm_rate": True}),
    ("POST", "/api/v1/charts/{chart_id}/signals/{signal_id}/acknowledge"): _ack_call,
    ("POST", "/api/v1/readings"): _call_post_readings,
    ("GET", "/api/v1/readings"): _call_get_readings,
    ("GET", "/api/v1/parameters/{param_id}"): _call_get_parameter,
    ("POST", "/api/v1/charts"): _call_post_chart,
    ("POST", "/api/v1/charts/{chart_id}/limits/freeze"): _call_freeze,
    ("GET", "/api/v1/charts/{chart_id}/series"): _call_series,
    ("GET", "/api/v1/charts/preview/series"): _call_preview,
    ("POST", "/api/v1/quality/preview/dpmo"): _call_dpmo_preview,
    ("POST", "/api/v1/quality/preview/attribute-capability"): _call_attribute_preview,
    ("POST", "/api/v1/assets/{machine_id}/reliability-preview"): _call_reliability_preview,
    ("POST", "/api/v1/calculators/rolled-throughput-yield"): _call_rty,
    ("POST", "/api/v1/msa/studies/preview/{kind}"): _call_msa_preview,
    ("PUT", "/api/v1/charts/{chart_id}/config"): _call_put_config,
    ("POST", "/api/v1/charts/{chart_id}/model/fit"): _call_model_fit,
    ("GET", "/api/v1/charts/{chart_id}/variance-components"): _call_variance_components,
    ("GET", "/api/v1/charts/{chart_id}/signals"): _call_signals,
    ("POST", "/api/v1/chart-advisor/recommend"): _call_recommend,
    ("GET", "/api/v1/parameters/{param_id}/stats/mean"): _call_mean,
    ("GET", "/api/v1/parameters/{param_id}/stats/median"): _call_median,
    ("POST", "/api/v1/readings/csv"): _call_upload_csv,
    ("POST", "/api/v1/inspections/csv"): _call_upload_inspections,
    ("POST", "/api/v1/events/csv"): _call_upload_events,
    ("GET", "/api/v1/parameters/{param_id}/gauge-stability"): _call_gauge_stability,
    ("POST", "/api/v1/auth/register"): _call_register,
    ("POST", "/api/v1/auth/login"): _call_login,
    ("GET", "/api/v1/auth/me"): _call_me,
    ("POST", "/api/v1/auth/logout"): _call_logout,
    ("POST", "/api/v1/defects/csv"): _call_upload_defects,
    ("POST", "/api/v1/defect-records/csv"): _call_upload_defect_records,
    ("GET", "/api/v1/parameters/{param_id}/stats/mode"): _call_mode,
    ("GET", "/api/v1/parameters/{param_id}/stats/range"): _call_range,
    ("GET", "/api/v1/parameters/{param_id}/stats/variance"): _call_variance,
    ("GET", "/api/v1/parameters/{param_id}/stats/stddev"): _call_stddev,
    ("GET", "/api/v1/parameters/{param_id}/stats/population-variance"): _call_pop_variance,
    ("GET", "/api/v1/parameters/{param_id}/stats/sem"): _call_sem,
    ("GET", "/api/v1/parameters/{param_id}/stats/cv"): _call_cv,
    ("GET", "/api/v1/parameters/{param_id}/stats/skewness"): _call_skewness,
    ("GET", "/api/v1/parameters/{param_id}/stats/kurtosis"): _call_kurtosis,
    ("GET", "/api/v1/parameters/{param_id}/stats/percentile"): _call_percentile,
    ("GET", "/api/v1/parameters/{param_id}/stats/quartiles"): _call_quartiles,
    ("GET", "/api/v1/parameters/{param_id}/stats/mad"): _call_mad,
    ("GET", "/api/v1/parameters/{param_id}/zscores"): _call_zscores,
    ("GET", "/api/v1/parameters/{param_id}/moving-range"): _call_moving_range,
    ("GET", "/api/v1/parameters/{param_id}/run-chart"): _call_run_chart,
    ("GET", "/api/v1/parameters/{param_id}/pre-control"): _call_pre_control,
    ("POST", "/api/v1/parameters/{param_id}/pre-control/log"): _call_pre_control_log,
    ("POST", "/api/v1/events"): _call_event,
    ("POST", "/api/v1/msa/studies"): _call_msa_study,
    ("GET", "/api/v1/parameters"): _call_parameter_list,
    ("GET", "/api/v1/charts"): _call_chart_list,
    ("GET", "/api/v1/parameters/{param_id}/page-statistics"): lambda c: c.get(
        "/api/v1/parameters/1/page-statistics", params={"from": "2026-01-01T00:00:00Z", "to": "2026-01-02T00:00:00Z", "machine_id": "M1", "product_id": "P1",
                                                        "subgroup_size": 2, "group": "quick"}),
    ("PATCH", "/api/v1/parameters/{param_id}/flags"): _call_flags_patch,
    ("POST", "/api/v1/parameters/{param_id}/control-lots"): lambda c: c.post("/api/v1/parameters/1/control-lots", json={"lot_id": "L1", "level_id": "LEVEL1", "assigned_mean": 100.0, "assigned_sd": 2.0, "reason": "values from the package insert"}, headers=_QEH),
    ("PUT", "/api/v1/parameters/{param_id}/defect-classes"): lambda c: c.put("/api/v1/parameters/1/defect-classes", json={"classes": [{"name": "crit", "weight": 5.0}], "reason": "customer re-rated defects"}, headers=_QEH),
    ("PATCH", "/api/v1/parameters/{param_id}/specification"): _call_spec_patch,
    ("GET", "/api/v1/parameters/{param_id}/sigma/pooled"): _call_pooled,
    ("GET", "/api/v1/parameters/{param_id}/stats/grand-mean"): _call_grand_mean,
    ("GET", "/api/v1/parameters/{param_id}/stats/mean-ci"): _call_mean_ci,
    ("GET", "/api/v1/parameters/{param_id}/stats/sigma-ci"): _call_sigma_ci,
    ("GET", "/api/v1/parameters/{param_id}/stats/tolerance-interval"): _call_tolerance,
    ("GET", "/api/v1/parameters/{param_id}/stats/prediction-interval"): _call_prediction,
    ("GET", "/api/v1/parameters/{param_id}/subgroups"): _call_subgroups,
    ("GET", "/api/v1/parameters/{param_id}/subgroup-stats"): _call_subgroup_stats,
    ("GET", "/api/v1/charts/{chart_id}/centre-lines"): _call_centre_lines,
    ("GET", "/api/v1/constants/{n}"): _call_constants,
    ("GET", "/api/v1/constants/c4"): _call_c4,
    ("GET", "/api/v1/parameters/{param_id}/sigma"): _call_sigma,
    ("POST", "/api/v1/charts/{chart_id}/limits/trial"): _call_trial,
    ("PATCH", "/api/v1/measurements/{measurement_id}/exclusion"): _call_exclusion,
    ("POST", "/api/v1/measurements/exclusions/bulk"): _call_bulk_exclusion,
    ("POST", "/api/v1/parameters/{param_id}/normality-acceptance"): _call_normality_acceptance,
    ("POST", "/api/v1/measurements/{measurement_id}/correction"): _call_correction,
}


def _logic_cases():
    """SPC logic sheet routes: the happy path of each, with the repo / service stubs they need."""
    import asyncio
    from unittest import mock
    from app.services import logic as lsvc
    from app.services.charts import Outcome
    QE = {"X-User": "alice", "X-Role": "quality_engineer"}
    OP = {"X-User": "olga", "X-Role": "operator"}
    sig = {"SIGNAL_ID": 3, "CHART_ID": 10, "POINT_ID": 1004, "RULE_CODE": "beyond_limit", "SIDE": "UPPER", "SEVERITY": "high", "LIMIT_ID": 1, "DETECTED_AT": pd.Timestamp("2026-01-01"),
           "ACKNOWLEDGED_BY": None, "ACKNOWLEDGED_AT": None, "ACKNOWLEDGE_NOTE": None, "STATUS": None, "CAUSE_CODE": None, "ACTION_TEXT": None, "VERIFICATION": None, "CLOSED_BY": None, "CLOSED_AT": None}

    async def one(*a, **k):
        return repo.DictResult(dict(sig), "q")

    async def upd(*a, **k):
        return repo.DictResult({"updated": 1}, "q")

    def ack(c):
        with mock.patch.object(repo, "fetch_signal_any", one), mock.patch.object(repo, "update_signal", upd):
            return c.post("/api/v1/signals/3/acknowledge", json={"cause_code": "TOOL"}, headers=OP)

    def close(c):
        async def acked(*a, **k):
            return repo.DictResult({**sig, "STATUS": "acknowledged"}, "q")
        with mock.patch.object(repo, "fetch_signal_any", acked), mock.patch.object(repo, "update_signal", upd):
            return c.post("/api/v1/signals/3/close", json={"cause_code": "TOOL", "action_text": "fixed", "verification": "ok"}, headers=OP)

    def activate(c):
        async def plan(*a, **k):
            return repo.FrameResult(pd.DataFrame([("high", 1, "stop")], columns=["SEVERITY", "STEP_NO", "STEP_TEXT"]), "q")
        with mock.patch.object(repo, "fetch_reaction_plan", plan):
            return c.post("/api/v1/charts/10/activate", headers=QE)

    def stubbed(name, outcome, call):
        async def fn(*a, **k):
            return outcome
        def case(c):
            with mock.patch.object(lsvc, name, fn):
                return call(c)
        return case

    def history(c):
        def answer(frame):
            async def fn(*a, **k):
                return repo.FrameResult(pd.DataFrame(frame), "q")
            return fn
        with mock.patch.object(repo, "fetch_parameters_and_last_reading", answer({"PARAM_ID": [1], "TAG": ["t"], "LAST_AT": [pd.Timestamp("2026-01-02")]})), \
             mock.patch.object(repo, "fetch_base_statistics_of_machine", answer({"PARAM_ID": [1], "PRODUCT_KEY": ["p"], "N": [40], "MEAN": [2.0], "LO": [0.0], "HI": [4.0], "SS": [80.0]})), \
             mock.patch.object(repo, "fetch_readings_of_machine", answer({"PARAM_ID": [1, 1], "PRODUCT_KEY": ["p", "p"], "VALUE": [2.0, 9.0]})):
            return c.get("/api/v1/lines/M1/history-check")

    win = {"from": "2026-01-01T00:00:00Z", "to": "2026-01-02T00:00:00Z"}
    return {
        ("GET", "/api/v1/lines/{line_id}/history-check"): history,
        ("GET", "/api/v1/charts/{chart_id}/status"): lambda c: c.get("/api/v1/charts/10/status"),
        ("GET", "/api/v1/lines/{line_id}/status"): lambda c: c.get("/api/v1/lines/M1/status"),
        ("GET", "/api/v1/lines/{line_id}/health-check"): lambda c: c.get("/api/v1/lines/M1/health-check"),
        ("GET", "/api/v1/lines/{line_id}/reaction-metrics"): lambda c: c.get("/api/v1/lines/M1/reaction-metrics"),
        ("GET", "/api/v1/signals"): lambda c: c.get("/api/v1/signals", params={"chart_id": 10}),
        ("POST", "/api/v1/signals/{signal_id}/acknowledge"): ack,
        ("POST", "/api/v1/signals/{signal_id}/close"): close,
        ("GET", "/api/v1/charts/{chart_id}/reaction-plan"): lambda c: c.get("/api/v1/charts/10/reaction-plan"),
        ("PUT", "/api/v1/charts/{chart_id}/reaction-plan"): lambda c: c.put("/api/v1/charts/10/reaction-plan", json={"steps": {"high": ["stop"]}}, headers=QE),
        ("POST", "/api/v1/charts/{chart_id}/activate"): activate,
        ("GET", "/api/v1/charts/{chart_id}/subgroup-audit"): lambda c: c.get("/api/v1/charts/10/subgroup-audit"),
        ("GET", "/api/v1/charts/{chart_id}/resolution-check"): lambda c: c.get("/api/v1/charts/10/resolution-check"),
        ("GET", "/api/v1/charts/{chart_id}/stream-check"): lambda c: c.get("/api/v1/charts/10/stream-check"),
        ("GET", "/api/v1/charts/{chart_id}/sample-size-check"): stubbed("sample_size_check", Outcome({"model": "binomial", "rate": 0.05, "n_min": 100.0, "expected_count_min": 5.0, "share_zero_samples": 0.006,
                                                                                                       "status": "adequate", "recommended_n_for_lcl": 172, "recommended_chart": None}, "q"),
                                                                            lambda c: c.get("/api/v1/charts/10/sample-size-check")),
        ("GET", "/api/v1/charts/{chart_id}/adjustment-audit"): lambda c: c.get("/api/v1/charts/10/adjustment-audit", params=win),
        ("GET", "/api/v1/charts/{chart_id}/limits"): lambda c: c.get("/api/v1/charts/10/limits"),
        ("POST", "/api/v1/charts/{chart_id}/limits/manual"): lambda c: c.post("/api/v1/charts/10/limits/manual", json={"mu0": 13.5, "sigma0": 1.5, "justification": "standard from the study"}, headers=QE),
        ("POST", "/api/v1/charts/{chart_id}/limits/revise"): stubbed("revise_limits", (Outcome({"revision_id": 1, "status": "approved", "chart_id": 10, "exception": False, "n_points": 25,
                                                                                               "valid_from": pd.Timestamp("2026-04-10").to_pydatetime(), "limit_id": 5, "old_limit_id": 1,
                                                                                               "limit_status": "provisional"}, "q"), 201),
                                                                      lambda c: c.post("/api/v1/charts/10/limits/revise", json={"change_event_id": 7, "justification": "new tooling installed in April", "baseline_from": "2026-04-10T00:00:00Z",
                                                                                                                                  "baseline_to": "2026-04-12T00:00:00Z"}, headers=QE)),
        ("POST", "/api/v1/charts/{chart_id}/limits/revisions/{revision_id}/approve"): stubbed("approve_revision", Outcome({"revision_id": 1, "status": "approved", "limit_id": 5, "old_limit_id": 1}, "q"),
                                                                                              lambda c: c.post("/api/v1/charts/10/limits/revisions/1/approve", headers=QE)),
        ("GET", "/api/v1/exceptions"): lambda c: c.get("/api/v1/exceptions"),
        ("GET", "/api/v1/parameters/{param_id}/msa-status"): lambda c: c.get("/api/v1/parameters/1/msa-status"),
        ("GET", "/api/v1/parameters/{param_id}/exclusions"): lambda c: c.get("/api/v1/parameters/1/exclusions"),
        ("POST", "/api/v1/calculators/sampling-frequency"): lambda c: c.post("/api/v1/calculators/sampling-frequency", json={"design": {"n": 4, "rules": ["WE1"]}, "shift_sigma": 1.5, "interval_s": 3600, "rate_per_h": 600}),
    }


CASES.update(_logic_cases())


ROUTERS = [previews_api.router, basic_stats_api.zscore_router, health.router, readings.router, parameters.router, charts.router, advisor_api.router, basic_stats_api.router, readings_csv_api.router, readings_csv_api.inspections_router, readings_csv_api.events_router, readings_csv_api.defects_router, readings_csv_api.records_router, accounts_api.router, subgroups_api.router, subgroups_api.chart_router, subgroups_api.constants_router, exclusions_api.router, multivariate_api.router, capability_api.router, capability_api.quality_router, capability_api.calc_router, dist_api.router, dist_api.analysis, inference_api.router, inference_api.calc, inference_api.quality, msa_api.router, msa_api.calc, rl_api.router, rl_api.calc, rl_api.rule_sets, sup_api.sampling, sup_api.reliab, sup_api.assets, sup_api.calc, sup_api.doe, rules_route.router, exclusions_api.param_router, events_api.router, logic_api.charts, logic_api.signals, logic_api.lines, logic_api.params, logic_api.calc, logic_api.exceptions]  # add each new router here


def _router_routes():
    return [r for rt in ROUTERS for r in rt.routes if isinstance(r, APIRoute)]


def _openapi_operations():
    return {(m.upper(), path) for path, ops in app.openapi()["paths"].items() for m in ops}


def test_every_route_has_a_schema_case_and_a_response_model():
    from_routers = {(m, r.path) for r in _router_routes() for m in r.methods}
    assert _openapi_operations() == from_routers, "a router is missing from ROUTERS"
    assert from_routers == set(CASES), "add a CASES entry for each new route"
    for r in _router_routes():
        assert r.response_model is not None, f"{r.path} has no response model"


@pytest.mark.parametrize("key", sorted(CASES))
def test_success_body_matches_response_model_schema(key, monkeypatch):
    _stub_repo(monkeypatch)
    ctype = "THREE_WAY" if key[1].endswith("/variance-components") else "EWMA_PRED" if key[1].endswith("/model/fit") else "I_MR"
    if key[1].endswith("/model/fit"):                 # needs 30 baseline readings
        import numpy as np
        FakeRepo(monkeypatch, values=list(np.tile(SAMPLE_A, 4)), chart=chart_row(
            CHART_TYPE=ctype, BASELINE_TO=__import__("pandas").Timestamp("2026-01-01 01:00")))
    else:
        from tests.test_charts_api import frozen_row
        limits = [frozen_row("2026-01-01 00:00", None, 1, cl=13.5, sigma=1.5)] if key[1].endswith("/signals") else None     # signals need a frozen row (409 otherwise)
        FakeRepo(monkeypatch, values=SAMPLE_A, chart=chart_row(CHART_TYPE=ctype, SUBGROUP_MODE="size", SUBGROUP_SIZE=2), limits=limits)  # chart/parameter routes
    route = next(r for r in _router_routes() if r.path == key[1] and key[0] in r.methods)
    with TestClient(app) as c:
        resp = CASES[key](c)
    assert resp.status_code in (200, 201), resp.text
    _assert_valid(route.response_model, _strict_load(resp.text))


def _error_app():
    a = FastAPI()
    errors.register_error_handlers(a)

    @a.get("/e/{kind}")
    async def e(kind: str):
        raise {
            "invalid": errors.InvalidInput("bad"),
            "notfound": errors.NotFound("none"),
            "conflict": errors.PreconditionFailed("LIMITS_NOT_FROZEN", "freeze first"),
            "insufficient": errors.InsufficientData(3, 5),
            "toolarge": errors.WindowTooLarge(10),
        }[kind]

    return a


@pytest.mark.parametrize("kind,status,model", [
    ("invalid", 400, ErrorBody), ("notfound", 404, ErrorBody), ("conflict", 409, ErrorBody),
    ("insufficient", 422, InsufficientDataBody), ("toolarge", 422, WindowTooLargeBody),
])
def test_error_bodies_match_schema(kind, status, model):
    r = TestClient(_error_app()).get(f"/e/{kind}")
    assert r.status_code == status
    _assert_valid(model, _strict_load(r.text))


def test_validation_error_body_matches_error_schema():
    with TestClient(app) as c:
        r = c.post("/api/v1/readings", json={"readings": []})
    assert r.status_code == 400
    _assert_valid(ErrorBody, _strict_load(r.text))
