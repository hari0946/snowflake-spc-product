import math

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.db import repo
from app.errors import InsufficientData
from app.main import app
from app.spc.subgroups import subgroup_mean_range_and_standard_deviation as sgstats
from tests.fakes import FakeRepo, measurements_frame
from tests.fixtures import SAMPLE_B, SAMPLE_B_SUBGROUPS
from tests.helpers import assert_close

TOL = 1e-4  # the TEST line's absolute tolerance
URL = "/api/v1/parameters/1/subgroup-stats"
Q = {"from": "2026-01-01T00:00:00Z", "to": "2026-01-02T00:00:00Z", "machine_id": "M1", "product_id": "P1"}
T0 = pd.Timestamp("2026-01-01 00:00:00")


def run(values, keys):
    times = [T0 + pd.Timedelta(minutes=i) for i in range(len(values))]
    return sgstats(values, keys, times)


# ---- pure function: the TEST line ----

def test_sample_b_each_subgroup():
    keys = [i // 5 for i in range(20)]
    r = run(SAMPLE_B, keys)
    assert [p.subgroup_id for p in r.points] == [1, 2, 3, 4] and [p.n for p in r.points] == [5] * 4
    for p, (xbar, rng) in zip(r.points, [(13.0, 4.0), (14.0, 4.0), (12.0, 4.0), (15.0, 4.0)]):
        assert_close(p.xbar, xbar, TOL)
        assert_close(p.r, rng, TOL)
        assert_close(p.s, 1.5811, TOL)
    assert r.has_unequal_n is False
    assert [sg for sg in SAMPLE_B_SUBGROUPS] == [(12, 15, 11, 14, 13), (16, 12, 14, 15, 13), (11, 13, 12, 14, 10), (15, 14, 16, 13, 17)]


def test_boundary_single_reading_subgroup():
    # a single reading is not a subgroup (eval SUB-05); a one-reading subgroup BESIDE real ones is still returned (below)
    with pytest.raises(InsufficientData):
        run([7.0], ["a"])
    with pytest.raises(InsufficientData):
        run([7.0, 8.0], ["a", "b"])


# ---- the method ----

def test_formulas_against_numpy():
    rng = np.random.default_rng(5)
    values = rng.normal(10, 2, size=21)
    keys = [i // 3 for i in range(21)]
    r = run(values, keys)
    for j, p in enumerate(r.points):
        g = values[j * 3:(j + 1) * 3]
        assert_close(p.xbar, float(g.mean()), 1e-12)
        assert_close(p.r, float(g.max() - g.min()), 1e-12)
        assert_close(p.s, float(g.std(ddof=1)), 1e-12)
        assert_close(p.median, float(np.median(g)), 1e-12)


def test_median_midpoint_rule_for_even_sizes():
    p = run([1, 2, 4, 9], ["a"] * 4).points[0]
    assert p.median == 3.0 and p.n == 4


def test_identical_readings_give_r_and_s_zero():
    p = run([5.0, 5.0, 5.0], ["a"] * 3).points[0]
    assert (p.xbar, p.r, p.s) == (5.0, 0.0, 0.0)


def test_unequal_sizes_set_the_flag_and_a_size_one_subgroup_counts():
    r = run([1, 2, 3, 4, 5, 6], ["a", "a", "a", "b", "b", "c"])
    assert [p.n for p in r.points] == [3, 2, 1] and r.has_unequal_n is True
    assert r.points[2].r is None and r.points[2].s is None and r.points[2].xbar == 6.0
    assert run([1, 2, 3, 4], ["a", "a", "b", "b"]).has_unequal_n is False


def test_t_is_the_time_of_the_last_reading_and_ids_follow_first_appearance():
    r = run([1, 2, 3, 4], ["z", "z", "a", "a"])
    assert [p.subgroup_id for p in r.points] == [1, 2]
    assert r.points[0].t == (T0 + pd.Timedelta(minutes=1)).to_pydatetime()
    assert r.points[1].t == (T0 + pd.Timedelta(minutes=3)).to_pydatetime()


def test_readings_without_a_key_are_not_part_of_any_subgroup():
    r = run([1, 2, 3, 4], ["a", "a", None, "b"])
    assert [(p.n, p.xbar) for p in r.points] == [(2, 1.5), (1, 4.0)]


def test_large_offset_small_spread():
    r = run(1_000_000.0 + np.array([0.0, 0.002, 0.004]), ["a"] * 3)
    assert_close(r.points[0].s, 0.002, 1e-9)


def test_no_readings_and_bad_input():
    with pytest.raises(InsufficientData) as e:
        sgstats([], [], [])
    assert (e.value.extra["n_found"], e.value.extra["n_required"]) == (0, 1)
    with pytest.raises(ValueError):
        sgstats([1.0, float("nan")], ["a", "a"], [T0, T0])
    with pytest.raises(ValueError):
        sgstats([1.0], ["a", "b"], [T0])


# ---- route ----

def get(monkeypatch, values, params=None):
    FakeRepo(monkeypatch, values=values)
    with TestClient(app) as c:
        merged = {**Q, "subgroup_size": 5, **(params or {})}
        return c.get(URL, params={k: v for k, v in merged.items() if v is not None})


def test_route_sample_b(monkeypatch):
    r = get(monkeypatch, SAMPLE_B)
    assert r.status_code == 200, r.text
    d, m = r.json()["data"], r.json()["meta"]
    assert set(d) == {"points", "has_unequal_n"} and d["has_unequal_n"] is False
    assert set(d["points"][0]) == {"subgroup_id", "t", "n", "xbar", "r", "s", "median", "hollow", "range_not_recommended"}
    assert [p["xbar"] for p in d["points"]] == [13.0, 14.0, 12.0, 15.0]
    assert [p["r"] for p in d["points"]] == [4.0] * 4
    assert all(abs(p["s"] - 1.5811) < TOL for p in d["points"])
    assert [p["median"] for p in d["points"]] == [13.0, 14.0, 12.0, 15.0]
    assert [p["subgroup_id"] for p in d["points"]] == [1, 2, 3, 4]
    assert d["points"][0]["t"] == "2026-01-01T00:04:00.000000Z"                   # the 5th reading
    assert (m["n_used"], m["n_excluded"], m["n_null"]) == (20, 0, 0)


def test_route_subgroup_seconds(monkeypatch):
    d = get(monkeypatch, SAMPLE_B, {"subgroup_size": None, "subgroup_seconds": 300}).json()["data"]
    assert [p["xbar"] for p in d["points"]] == [13.0, 14.0, 12.0, 15.0]


def test_route_short_last_subgroup_is_a_one_reading_point(monkeypatch):
    d = get(monkeypatch, list(SAMPLE_B) + [9.0]).json()["data"]
    last = d["points"][-1]
    assert (last["n"], last["xbar"], last["r"], last["s"]) == (1, 9.0, None, None)
    assert d["has_unequal_n"] is True and len(d["points"]) == 5


def test_route_recorded_subgroups_with_unequal_sizes(monkeypatch):
    FakeRepo(monkeypatch, values=[0] * 9)
    frame = measurements_frame([float(i) for i in range(1, 10)])
    frame["SUBGROUP_ID"] = ["a"] * 4 + ["b"] * 5

    async def with_ids(param_id, from_ts, to_ts, machine_id=None, product_id=None, limit=None):
        return repo.FrameResult(frame, "q-ids")

    monkeypatch.setattr(repo, "fetch_measurements", with_ids)
    with TestClient(app) as c:
        d = c.get(URL, params={**Q, "subgroup_size": 5}).json()["data"]
    assert [p["n"] for p in d["points"]] == [4, 5] and d["has_unequal_n"] is True
    assert [p["xbar"] for p in d["points"]] == [2.5, 7.0]


def test_route_identical_readings(monkeypatch):
    d = get(monkeypatch, [5.0] * 10).json()["data"]
    assert all(p["r"] == 0.0 and p["s"] == 0.0 for p in d["points"])


def test_route_no_readings_is_422(monkeypatch):
    r = get(monkeypatch, [])
    assert r.status_code == 422 and (r.json()["n_found"], r.json()["n_required"]) == (0, 1)


@pytest.mark.parametrize("params", [{"subgroup_size": None}, {"subgroup_seconds": 60}, {"subgroup_size": 0}])
def test_route_needs_exactly_one_valid_subgroup_argument(monkeypatch, params):
    r = get(monkeypatch, SAMPLE_B, params)
    assert r.status_code == 400 and r.json()["code"] == "INVALID_INPUT"


@pytest.mark.parametrize("missing", ["machine_id", "product_id"])
def test_machine_and_product_are_required(monkeypatch, missing):
    FakeRepo(monkeypatch, values=SAMPLE_B)
    with TestClient(app) as c:
        r = c.get(URL, params={**{k: v for k, v in Q.items() if k != missing}, "subgroup_size": 5})
    assert r.status_code == 400 and missing in r.json()["detail"]


def test_route_errors(monkeypatch):
    FakeRepo(monkeypatch, values=SAMPLE_B)
    with TestClient(app) as c:
        assert c.get("/api/v1/parameters/9/subgroup-stats", params={**Q, "subgroup_size": 5}).status_code == 404
        assert c.get(URL, params={**Q, "subgroup_size": 5, "from": Q["to"], "to": Q["from"]}).status_code == 400
