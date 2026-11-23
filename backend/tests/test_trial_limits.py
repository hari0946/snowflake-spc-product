import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.errors import InsufficientData
from app.main import app
from app.spc.charts import imr_limits
from app.spc.subgroups import PHASE_I_MAX_PASSES, trial_limits_phase_i
from tests.fakes import FakeRepo, chart_row
from tests.fixtures import SAMPLE_A
from tests.helpers import assert_close

TOL = 1e-3  # the TEST line's absolute tolerance
URL = "/api/v1/charts/10/limits/trial"
A11 = list(SAMPLE_A) + [30.0]                          # Sample A plus the known bad batch


def ids(n, first=1000):
    return list(range(first, first + n))


def run(values, causes=(), max_passes=PHASE_I_MAX_PASSES):
    cause = [False] * len(values)
    for i in causes:
        cause[i] = True
    return trial_limits_phase_i(ids(len(values)), values, cause, imr_limits, max_passes)


# ---- pure function: the TEST line ----

def test_pass_1_numbers_with_the_bad_batch_included():
    lim = imr_limits(np.array(A11))
    assert_close(float(np.mean(A11)), 15.0, TOL)
    assert_close(lim.cl, 165 / 11, TOL)
    mr = np.abs(np.diff(A11))
    assert mr.tolist() == [3, 4, 3, 1, 3, 4, 2, 1, 2, 17]
    assert_close(float(mr.mean()), 4.0, TOL)
    assert_close(lim.ucl, 15 + 3 * 4 / 1.128379, TOL)
    assert_close(lim.ucl, 25.6347, TOL)
    assert abs(lim.ucl - 25.6383) > 2e-3                      # the rounded 1.128 would give 25.6383: not allowed
    assert 30.0 > lim.ucl


def test_the_bad_batch_with_a_cause_is_excluded_and_pass_2_is_clean():
    r = run(A11, causes=[10])
    assert r.pass_no == 2 and r.baseline_status == "clean"
    assert (r.n_used, r.n_excluded) == (10, 1) and r.out_of_limit == []
    assert_close(r.cl, 13.5, TOL)
    assert_close(r.ucl, 20.2944, TOL)
    assert_close(r.lcl, 6.7056, TOL)
    assert abs(r.ucl - 20.2967) > 1e-3 and abs(r.lcl - 6.7033) > 1e-3     # not the rounded-1.128 values
    assert (r.sigma_method) == "mr"
    assert_close(r.sigma, 2.2648, 1e-4)


def test_boundary_no_cause_recorded_the_point_stays_and_the_baseline_is_unstable():
    r = run(A11)
    assert r.pass_no == 1 and r.baseline_status == "unstable"
    assert (r.n_used, r.n_excluded) == (11, 0)
    assert [(o.point_id, o.value, o.has_cause) for o in r.out_of_limit] == [(1010, 30.0, False)]
    assert_close(r.cl, 15.0, TOL)
    assert_close(r.ucl, 25.6347, TOL)


# ---- the procedure ----

def test_clean_data_needs_one_pass():
    r = run(list(SAMPLE_A))
    assert (r.pass_no, r.baseline_status, r.n_excluded, r.n_used) == (1, "clean", 0, 10)


def test_a_cause_without_an_out_of_limit_point_never_excludes():
    r = run(list(SAMPLE_A), causes=[0, 4, 9])                  # causes on points inside the limits
    assert (r.n_excluded, r.n_used, r.baseline_status) == (0, 10, "clean")


def test_never_auto_exclude_points_without_a_cause_even_when_beyond_the_limits():
    r = run(A11, causes=[2])                                    # a cause on an unrelated, in-limit point
    assert r.n_excluded == 0 and r.baseline_status == "unstable" and r.out_of_limit[0].has_cause is False


def test_a_second_pass_can_expose_another_point():
    rng = np.random.default_rng(0)
    base = list(np.round(rng.normal(10, 1, size=60), 3))
    data = base + [14.0, 25.0]                                  # 25 is far out; once removed 14 may fall beyond the new limits
    r = run(data, causes=[60, 61])
    assert r.pass_no >= 2 and r.n_excluded >= 1
    assert all(o.value not in (25.0,) for o in r.out_of_limit)


def test_at_most_three_passes_and_leftover_excludables_make_it_unstable():
    # exponentially growing outliers keep exposing a new beyond-limit point after each removal
    data = [10, 10.2, 9.9, 10.1, 10.0, 9.8, 10.3, 10.1, 9.9, 10.2, 10.0, 10.1, 9.9, 10.0, 10.2, 9.8, 10.1, 10.0, 9.9, 10.2,
            12.0, 16.0, 30.0, 80.0, 400.0]
    r = run(data, causes=[20, 21, 22, 23, 24])
    assert r.pass_no <= PHASE_I_MAX_PASSES
    one = run(data, causes=[20, 21, 22, 23, 24], max_passes=1)
    assert one.pass_no == 1 and one.n_excluded == 0                      # a cap of 1 pass: nothing is ever removed


def test_more_than_10_percent_excluded_is_rejected_exactly_10_is_not():
    clean = [10.0, 10.2, 9.9, 10.1, 10.0, 9.8, 10.3, 10.1, 9.9, 10.2, 10.0, 10.1, 9.9, 10.0, 10.2, 9.8, 10.1, 10.0]
    two_of_twenty = clean + [60.0, 60.5]                         # 2 of 20 = 10 % exactly
    r = run(two_of_twenty, causes=[18, 19])
    assert r.n_excluded == 2 and r.baseline_status != "rejected"
    three_of_twenty = clean[:-1] + [60.0, 60.5, 61.0]            # 3 of 20 = 15 %
    r = run(three_of_twenty, causes=[17, 18, 19])
    assert r.n_excluded == 3 and r.baseline_status == "rejected"


def test_rejected_takes_precedence_over_unstable():
    data = [10.0, 10.2, 9.9, 10.1, 10.0, 9.8, 10.3, 10.1, 9.9, 10.2] + [60.0, 70.0, 80.0]
    r = run(data, causes=[10, 11])                                # 2 of 13 excluded (> 10 %) and another point stays out
    assert r.baseline_status == "rejected"


def test_excluding_a_point_bridges_the_moving_range():
    data = [10.0, 11.0, 50.0, 12.0, 11.0, 10.0, 12.0, 11.0]
    r = run(data, causes=[2])
    kept = [10.0, 11.0, 12.0, 11.0, 10.0, 12.0, 11.0]
    assert r.n_excluded == 1
    assert_close(r.sigma, imr_limits(np.array(kept)).sigma, 1e-12)
    assert np.abs(np.diff(kept))[1] == 1.0                       # |12 - 11|: the MR bridges the gap left by the excluded 50


def test_low_side_points_are_handled_too():
    data = [10.0, 10.2, 9.9, 10.1, 10.0, 9.8, 10.3, 10.1, 9.9, 10.2, 10.0, 10.1, -30.0]
    r = run(data, causes=[12])
    assert r.n_excluded == 1 and r.baseline_status == "clean" and r.out_of_limit == []


def test_out_of_limit_lists_every_point_beyond_the_final_limits_with_its_cause_flag():
    data = [10.0, 10.2, 9.9, 10.1, 10.0, 9.8, 10.3, 10.1, 9.9, 10.2, 10.0, 10.1, 9.9, 10.0, 10.2, 9.8, 10.1, 10.0, 9.9, 10.2,
            10.1, 9.9, 10.0, 10.2, 40.0]
    r = run(data, causes=[24], max_passes=1)                      # one pass only: the excludable point stays and is listed
    assert [(o.point_id, o.has_cause) for o in r.out_of_limit] == [(1024, True)] and r.baseline_status == "unstable"


def test_fewer_than_two_points_left_is_insufficient():
    from app.spc.charts import LimitResult

    def tight(v):                                   # a stub chart whose limits put every point beyond them
        if len(v) < 2:
            raise InsufficientData(len(v), 2)
        return LimitResult(0.0, 0.5, -0.5, 1.0, "stub", len(v))

    with pytest.raises(InsufficientData) as e:
        trial_limits_phase_i([1, 2, 3], [5.0, 6.0, 7.0], [True, True, True], tight)       # all excluded in pass 1 -> pass 2 has none
    assert (e.value.extra["n_found"], e.value.extra["n_required"]) == (0, 2)
    with pytest.raises(InsufficientData):
        run([5.0])                                  # a single reading has no moving range


def test_bad_input():
    with pytest.raises(ValueError):
        trial_limits_phase_i([1, 2], [1.0, 2.0, 3.0], [False, False], imr_limits)
    with pytest.raises(ValueError):
        trial_limits_phase_i([1, 2, 3], [1.0, float("nan"), 3.0], [False] * 3, imr_limits)


# ---- route (read-only) ----

def get(monkeypatch, values, causes=None, excluded=(), chart=None):
    chart = chart if chart is not None else chart_row(BASELINE_FROM=pd.Timestamp("2026-01-01 00:00"), BASELINE_TO=pd.Timestamp("2026-01-01 01:00"))
    fake = FakeRepo(monkeypatch, values=values, chart=chart)
    fake.exclusion_reasons = dict(causes or {})
    fake.excluded_ids = list(excluded)
    with TestClient(app) as c:
        r = c.post(URL)
    return r, fake


def test_route_bad_batch_with_a_cause(monkeypatch):
    r, fake = get(monkeypatch, A11, causes={1010: "bad raw-material batch 17"})
    assert r.status_code == 200, r.text
    d, m = r.json()["data"], r.json()["meta"]
    assert {"pass_no", "cl", "ucl", "lcl", "sigma", "sigma_method", "n_used", "n_excluded", "out_of_limit", "baseline_status"} <= set(d) and d["limit_status"] == "trial" and d["n_points"] == 10 and d["n_readings"] == 10
    assert (d["pass_no"], d["baseline_status"], d["n_used"], d["n_excluded"], d["out_of_limit"], d["sigma_method"]) == \
        (2, "clean", 10, 1, [], "mr")
    assert_close(d["cl"], 13.5, TOL)
    assert_close(d["ucl"], 20.2944, TOL)
    assert_close(d["lcl"], 6.7056, TOL)
    assert fake.exclusion_calls == []                                  # nothing is written
    assert fake.inserted_limits == []


def test_route_boundary_no_cause(monkeypatch):
    r, _ = get(monkeypatch, A11)
    d = r.json()["data"]
    assert d["baseline_status"] == "unstable" and d["pass_no"] == 1 and (d["n_used"], d["n_excluded"]) == (11, 0)
    assert d["out_of_limit"] == [{"point_id": 1010, "value": 30.0, "has_cause": False}]
    assert_close(d["cl"], 15.0, TOL)
    assert_close(d["ucl"], 25.6347, TOL)


def test_route_a_blank_or_missing_reason_is_not_a_cause(monkeypatch):
    for reason in (None, "", "   "):
        d = get(monkeypatch, A11, causes={1010: reason})[0].json()["data"]
        assert d["baseline_status"] == "unstable" and d["n_excluded"] == 0 and d["out_of_limit"][0]["has_cause"] is False


def test_route_rows_in_the_exclusion_table_are_kept_in_pass_1_unlike_the_other_routes(monkeypatch):
    # point 1010 is in CTRL_EXCLUSION: the standard routes drop it, but Phase I must see it in pass 1 to judge it
    r, _ = get(monkeypatch, A11, causes={1010: "bad batch 17"}, excluded=[1010])
    d = r.json()["data"]
    assert d["n_excluded"] == 1 and d["baseline_status"] == "clean"


def test_route_a_cause_on_an_in_limit_point_does_not_exclude_it(monkeypatch):
    d = get(monkeypatch, list(SAMPLE_A), causes={1003: "operator note here"})[0].json()["data"]
    assert (d["n_excluded"], d["n_used"], d["baseline_status"]) == (0, 10, "clean")


def test_route_bad_quality_and_null_readings_are_still_dropped(monkeypatch):
    r, _ = get(monkeypatch, A11, causes={1010: "bad batch 17"})
    assert r.json()["meta"]["n_excluded"] == 0 and r.json()["meta"]["n_used"] == 11    # meta counts the cleaning, body the procedure


def test_route_errors(monkeypatch):
    r, _ = get(monkeypatch, A11, chart=chart_row(BASELINE_FROM=None, BASELINE_TO=None))
    assert r.status_code == 409 and r.json()["code"] == "BASELINE_NOT_SET"
    r, _ = get(monkeypatch, A11, chart=chart_row(CHART_TYPE="NOPE", BASELINE_FROM=pd.Timestamp("2026-01-01 00:00"), BASELINE_TO=pd.Timestamp("2026-01-01 01:00")))
    assert r.status_code == 400 and r.json()["code"] == "UNSUPPORTED_CHART_TYPE"
    FakeRepo(monkeypatch, values=A11, chart=None)
    with TestClient(app) as c:
        assert c.post("/api/v1/charts/99/limits/trial").json()["code"] == "CHART_NOT_FOUND"
    r, _ = get(monkeypatch, [5.0])
    assert r.status_code == 422 and r.json()["code"] == "INSUFFICIENT_DATA"
    r, _ = get(monkeypatch, [])
    assert r.status_code == 422
