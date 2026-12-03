import math

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.db import repo
from app.errors import InsufficientData
from app.main import app
from app.spc.basic_stats import pooled_standard_deviation
from app.spc.subgroups import grand_mean_and_average_spread as centre
from tests.fakes import FakeRepo, chart_row, measurements_frame
from tests.fixtures import SAMPLE_B, SAMPLE_B_2D
from tests.helpers import assert_close

TOL = 1e-4  # the TEST line's absolute tolerance
URL = "/api/v1/charts/10/centre-lines"
UNEQUAL = [[9, 10, 11], [10, 11, 12, 13, 14], [13, 15]]          # sizes 3, 5, 2 with means 10, 12, 14


# ---- pure function: the TEST line ----

def test_sample_b_equal_sizes():
    r = centre(SAMPLE_B_2D)
    assert (r.k, r.n, r.equal_n, r.is_trial) == (4, 5, True, True)
    assert_close(r.xbarbar, (13 + 14 + 12 + 15) / 4, TOL)
    assert_close(r.xbarbar, 13.5, TOL)
    assert_close(r.rbar, 4.0, TOL)
    assert_close(r.sbar, 1.5811, TOL)


def test_boundary_sizes_3_5_2_means_10_12_14():
    r = centre(UNEQUAL)
    assert (r.k, r.n, r.equal_n) == (3, None, False)
    assert_close(r.xbarbar, 11.8, TOL)
    assert r.rbar is None


# ---- the method ----

def test_unequal_sbar_is_the_pooled_s():
    r = centre(UNEQUAL)
    assert_close(r.sbar, pooled_standard_deviation(UNEQUAL).s_pooled, 1e-12)
    plain_mean_of_s = float(np.mean([np.std(g, ddof=1) for g in UNEQUAL]))
    assert abs(r.sbar - plain_mean_of_s) > 1e-3                       # not the plain average of the S_j


def test_equal_sizes_formulas_against_numpy():
    rng = np.random.default_rng(1)
    groups = [rng.normal(10, 2, size=4) for _ in range(25)]
    r = centre(groups)
    assert r.is_trial is False and r.k == 25 and r.n == 4
    assert_close(r.xbarbar, float(np.mean([g.mean() for g in groups])), 1e-12)
    assert_close(r.rbar, float(np.mean([np.ptp(g) for g in groups])), 1e-12)
    assert_close(r.sbar, float(np.mean([g.std(ddof=1) for g in groups])), 1e-12)


def test_is_trial_below_20_subgroups():
    mk = lambda k: centre([[1.0, 2.0, 3.0]] * k)  # noqa: E731
    assert mk(19).is_trial is True and mk(20).is_trial is False and mk(2).is_trial is True


def test_weighted_mean_equals_the_mean_of_all_readings():
    groups = [np.random.default_rng(i).normal(size=int(n)) for i, n in enumerate([3, 7, 2, 5, 1])]
    assert_close(centre(groups).xbarbar, float(np.mean(np.concatenate(groups))), 1e-12)


def test_size_one_subgroups_count_in_k_and_in_the_weighted_mean():
    r = centre([[10.0], [20.0, 30.0], [40.0, 50.0, 60.0]])
    assert (r.k, r.equal_n, r.n, r.rbar) == (3, False, None, None)
    assert_close(r.xbarbar, (10 + 50 + 150) / 6, 1e-12)
    assert_close(r.sbar, pooled_standard_deviation([[10.0], [20.0, 30.0], [40.0, 50.0, 60.0]]).s_pooled, 1e-12)


def test_all_subgroups_of_one_reading_have_no_r_or_s():
    r = centre([[5.0], [7.0], [9.0]])
    assert (r.k, r.n, r.equal_n, r.rbar, r.sbar) == (3, 1, True, None, None)
    assert_close(r.xbarbar, 7.0, 1e-12)


def test_all_ranges_zero_gives_rbar_zero():
    r = centre([[5.0, 5.0], [6.0, 6.0], [7.0, 7.0]])
    assert r.rbar == 0.0 and r.sbar == 0.0


def test_k_below_two_is_insufficient_and_empty_groups_do_not_count():
    for groups, found in (([], 0), ([[1.0, 2.0]], 1), ([[1.0, 2.0], []], 1)):
        with pytest.raises(InsufficientData) as e:
            centre(groups)
        assert (e.value.extra["n_found"], e.value.extra["n_required"]) == (found, 2)
    with pytest.raises(ValueError):
        centre([[1.0, float("nan")], [2.0, 3.0]])


# ---- route ----

def get(monkeypatch, values, chart=None, limits=None):
    fake = FakeRepo(monkeypatch, values=values, chart=chart if chart is not None else
                    chart_row(SUBGROUP_MODE="size", SUBGROUP_SIZE=5, BASELINE_FROM=pd.Timestamp("2026-01-01 00:00"),
                              BASELINE_TO=pd.Timestamp("2026-01-01 01:00")))
    with TestClient(app) as c:
        return c.get(URL), fake


def test_route_sample_b(monkeypatch):
    r, _ = get(monkeypatch, SAMPLE_B)
    assert r.status_code == 200, r.text
    d, m = r.json()["data"], r.json()["meta"]
    assert set(d) == {"k", "n", "equal_n", "xbarbar", "rbar", "sbar", "is_trial", "rbar_reason_code"}
    assert (d["k"], d["n"], d["equal_n"], d["is_trial"]) == (4, 5, True, True)
    assert_close(d["xbarbar"], 13.5, TOL)
    assert_close(d["rbar"], 4.0, TOL)
    assert_close(d["sbar"], 1.5811, TOL)
    assert (m["n_used"], m["n_excluded"], m["n_null"]) == (20, 0, 0)


def test_route_uses_the_charts_subgroup_rule_and_baseline_window(monkeypatch):
    chart = chart_row(SUBGROUP_MODE="size", SUBGROUP_SIZE=4, BASELINE_FROM=pd.Timestamp("2026-01-01 00:00"),
                      BASELINE_TO=pd.Timestamp("2026-01-01 00:08"))          # only the first 8 readings
    d = get(monkeypatch, SAMPLE_B, chart)[0].json()["data"]
    assert (d["k"], d["n"]) == (2, 4)
    chart = chart_row(SUBGROUP_MODE="time", SUBGROUP_SECONDS=300, BASELINE_FROM=pd.Timestamp("2026-01-01 00:00"),
                      BASELINE_TO=pd.Timestamp("2026-01-01 01:00"))
    d = get(monkeypatch, SAMPLE_B, chart)[0].json()["data"]
    assert (d["k"], d["n"]) == (4, 5)


def test_route_short_last_subgroup_makes_sizes_unequal(monkeypatch):
    d = get(monkeypatch, list(SAMPLE_B) + [3.0, 4.0])[0].json()["data"]       # 22 readings -> 4 x 5 + one of 2
    assert (d["k"], d["equal_n"], d["n"], d["rbar"]) == (5, False, None, None)
    assert d["sbar"] is not None
    assert_close(d["xbarbar"], (270 + 7) / 22, 1e-9)


def test_route_recorded_subgroups_with_unequal_sizes(monkeypatch):
    FakeRepo(monkeypatch, values=[0] * 10, chart=chart_row(SUBGROUP_MODE="size", SUBGROUP_SIZE=5,
                                                          BASELINE_FROM=pd.Timestamp("2026-01-01 00:00"),
                                                          BASELINE_TO=pd.Timestamp("2026-01-01 01:00")))
    frame = measurements_frame([float(v) for g in UNEQUAL for v in g])
    frame["SUBGROUP_ID"] = [f"g{i}" for i, g in enumerate(UNEQUAL) for _ in g]

    async def with_ids(param_id, from_ts, to_ts, machine_id=None, product_id=None, limit=None):
        return repo.FrameResult(frame, "q-ids")

    monkeypatch.setattr(repo, "fetch_measurements", with_ids)
    with TestClient(app) as c:
        d = c.get(URL).json()["data"]
    assert (d["k"], d["equal_n"], d["rbar"]) == (3, False, None)
    assert_close(d["xbarbar"], 11.8, TOL)


def test_route_excluded_readings_are_dropped_before_grouping(monkeypatch):
    chart = chart_row(SUBGROUP_MODE="size", SUBGROUP_SIZE=5, BASELINE_FROM=pd.Timestamp("2026-01-01 00:00"),
                      BASELINE_TO=pd.Timestamp("2026-01-01 01:00"))
    fake = FakeRepo(monkeypatch, values=SAMPLE_B, chart=chart)
    fake.excluded_ids = [1004]                                                  # the 5th reading
    with TestClient(app) as c:
        r = c.get(URL)
    d, m = r.json()["data"], r.json()["meta"]
    assert m["n_excluded"] == 1 and m["n_used"] == 19
    assert (d["k"], d["equal_n"]) == (4, False)                                  # 19 readings -> 5, 5, 5, 4


def test_route_errors(monkeypatch):
    r, _ = get(monkeypatch, SAMPLE_B, chart=chart_row(SUBGROUP_MODE="size", SUBGROUP_SIZE=5, BASELINE_FROM=None, BASELINE_TO=None))
    assert r.status_code == 409 and r.json()["code"] == "BASELINE_NOT_SET"
    FakeRepo(monkeypatch, values=SAMPLE_B, chart=None)
    with TestClient(app) as c:
        r = c.get("/api/v1/charts/99/centre-lines")
    assert r.status_code == 404 and r.json()["code"] == "CHART_NOT_FOUND"


def test_route_k_below_two_is_422(monkeypatch):
    r, _ = get(monkeypatch, [1.0, 2.0, 3.0, 4.0, 5.0])                          # one subgroup of 5
    assert r.status_code == 422 and (r.json()["n_found"], r.json()["n_required"]) == (1, 2)
    assert get(monkeypatch, [])[0].status_code == 422
    chart = chart_row(SUBGROUP_MODE="column", BASELINE_FROM=pd.Timestamp("2026-01-01 00:00"), BASELINE_TO=pd.Timestamp("2026-01-01 01:00"))
    assert get(monkeypatch, SAMPLE_B, chart)[0].status_code == 422              # 'column' mode with no recorded ids: no subgroups


def test_route_window_too_large(monkeypatch):
    import json
    FakeRepo(monkeypatch, values=SAMPLE_B, chart=chart_row(SUBGROUP_MODE="size", SUBGROUP_SIZE=5, BASELINE_FROM=pd.Timestamp("2026-01-01 00:00"),
                                                          BASELINE_TO=pd.Timestamp("2026-01-01 01:00")))
    monkeypatch.setenv("APP_CONFIG", json.dumps({"GOOD_QUALITY_CODES": [192], "MAX_ROWS": 3}))
    with TestClient(app) as c:
        r = c.get(URL)
    assert r.status_code == 422 and r.json()["code"] == "WINDOW_TOO_LARGE"
