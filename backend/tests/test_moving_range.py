import math

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.db import repo
from app.errors import InsufficientData
from app.main import app
from app.spc import constants
from app.spc.basic_stats import moving_range
from app.spc.sigma import estimate_sigma
from tests.fakes import FakeRepo, measurements_frame
from tests.fixtures import SAMPLE_A, SAMPLE_E
from tests.helpers import assert_close

TOL = 1e-4  # the TEST line's absolute tolerance
URL = "/api/v1/parameters/1/moving-range"
Q = {"from": "2026-01-01T00:00:00Z", "to": "2026-01-02T00:00:00Z", "machine_id": "M1", "product_id": "P1"}


def get(monkeypatch, values):
    FakeRepo(monkeypatch, values=values)
    with TestClient(app) as c:
        return c.get(URL, params=Q)


# ---- pure function: the TEST line ----

def test_sample_a():
    r = moving_range(SAMPLE_A)
    assert r.mr == [None, 3, 4, 3, 1, 3, 4, 2, 1, 2]
    assert sum(v for v in r.mr if v is not None) == 23
    assert r.n == 10 and r.n_mr == 9
    assert_close(r.mr_bar, 23 / 9, TOL) and round(r.mr_bar, 4) == 2.5556
    assert_close(r.sigma_mr, (23 / 9) / (2 / math.sqrt(math.pi)), 1e-12)
    assert_close(r.sigma_mr, 2.2648, TOL)


def test_boundary_two_readings():
    r = moving_range([10, 12])
    assert r.mr == [None, 2.0] and r.n_mr == 1
    assert_close(r.mr_bar, 2.0, TOL)


# ---- the method ----

def test_d2_of_2_is_two_over_root_pi():
    assert_close(constants.d2(2), 2 / math.sqrt(math.pi), 1e-12)
    assert round(constants.d2(2), 6) == 1.128379


@pytest.mark.parametrize("x", [SAMPLE_A, SAMPLE_E, np.random.default_rng(4).normal(size=40)])
def test_agrees_with_estimate_sigma_mr(x):
    assert_close(moving_range(x).sigma_mr, estimate_sigma(x, "mr"), 1e-12)


def test_order_matters_and_signs_do_not():
    assert moving_range([1, 5, 2]).mr == [None, 4.0, 3.0]
    assert moving_range([2, 5, 1]).mr == [None, 3.0, 4.0]
    assert moving_range([3, -1, 3]).mr == [None, 4.0, 4.0]
    assert all(v >= 0 for v in moving_range(np.random.default_rng(1).normal(size=30)).mr[1:])


def test_large_offset_small_steps():
    x = 1_000_000.0 + np.array([0.0, 0.001, 0.0, 0.001])
    assert_close(moving_range(x).mr_bar, 0.001, 1e-9)


# ---- hint ----

@pytest.mark.parametrize("values,hint", [
    ([5, 5, 5, 5], "resolution too coarse"),              # 3 of 3 zero
    ([5, 5, 5, 9], "resolution too coarse"),              # 2 of 3 zero
    ([5, 5, 9, 9, 1], None),                              # MR 0, 4, 0, 8: exactly half zero is not MORE than half
    ([1, 2, 4, 7], None),
])
def test_hint_when_more_than_half_the_ranges_are_zero(values, hint):
    assert moving_range(values).hint == hint


def test_identical_readings_give_zero_mr():
    r = moving_range([3.3] * 5)
    assert r.mr[1:] == [0.0] * 4 and r.mr_bar == 0.0 and r.sigma_mr == 0.0 and r.hint == "resolution too coarse"


def test_n_below_two_is_insufficient():
    for v, found in (([], 0), ([3.0], 1)):
        with pytest.raises(InsufficientData) as e:
            moving_range(v)
        assert (e.value.extra["n_found"], e.value.extra["n_required"]) == (found, 2)
    with pytest.raises(ValueError):
        moving_range([1.0, float("nan")])


# ---- route ----

def test_route_sample_a(monkeypatch):
    r = get(monkeypatch, SAMPLE_A)
    assert r.status_code == 200, r.text
    d, m = r.json()["data"], r.json()["meta"]
    assert set(d) == {"n", "n_mr", "mr_bar", "sigma_mr", "points", "hint", "n_gaps"}
    assert (d["n"], d["n_mr"], d["hint"]) == (10, 9, None)
    assert_close(d["mr_bar"], 23 / 9, TOL)
    assert_close(d["sigma_mr"], 2.2648, TOL)
    assert [p["mr"] for p in d["points"]] == [None, 3, 4, 3, 1, 3, 4, 2, 1, 2]
    assert [p["measurement_id"] for p in d["points"]] == list(range(1000, 1010))
    assert d["points"][0]["measured_at"] == "2026-01-01T00:00:00.000000Z"
    assert set(d["points"][0]) == {"measurement_id", "measured_at", "mr"}
    assert (m["n_used"], m["n_excluded"], m["n_null"]) == (10, 0, 0)


def test_route_boundary_and_hint(monkeypatch):
    d = get(monkeypatch, [10, 12]).json()["data"]
    assert d["n_mr"] == 1 and d["mr_bar"] == 2.0 and d["points"][1]["mr"] == 2.0
    assert get(monkeypatch, [5, 5, 5, 9]).json()["data"]["hint"] == "resolution too coarse"


def test_route_tied_timestamps_are_ordered_by_measurement_id(monkeypatch):
    fake = FakeRepo(monkeypatch, values=[0, 0, 0])
    frame = measurements_frame([10.0, 99.0, 11.0])
    frame["MEASURED_AT"] = pd.Timestamp("2026-01-01 00:00:00")            # all three tied
    frame["MEASUREMENT_ID"] = [30, 10, 20]                                # id order: 99 (10), 11 (20), 10 (30)

    async def tied(param_id, from_ts, to_ts, machine_id=None, product_id=None, limit=None):
        return repo.FrameResult(frame, "q-tied")

    monkeypatch.setattr(repo, "fetch_measurements", tied)
    with TestClient(app) as c:
        d = c.get(URL, params=Q).json()["data"]
    assert [p["measurement_id"] for p in d["points"]] == [10, 20, 30]
    assert [p["mr"] for p in d["points"]] == [None, 88.0, 1.0]            # |11 - 99|, |10 - 11|


def test_route_n_below_two_is_422(monkeypatch):
    r = get(monkeypatch, [7.0])
    assert r.status_code == 422 and (r.json()["n_found"], r.json()["n_required"]) == (1, 2)
    assert get(monkeypatch, []).status_code == 422


@pytest.mark.parametrize("missing", ["machine_id", "product_id"])
def test_machine_and_product_are_required(monkeypatch, missing):
    FakeRepo(monkeypatch, values=SAMPLE_A)
    with TestClient(app) as c:
        r = c.get(URL, params={k: v for k, v in Q.items() if k != missing})
    assert r.status_code == 400 and missing in r.json()["detail"]


def test_route_errors(monkeypatch):
    FakeRepo(monkeypatch, values=SAMPLE_A)
    with TestClient(app) as c:
        assert c.get("/api/v1/parameters/9/moving-range", params=Q).status_code == 404
        assert c.get(URL, params={**Q, "from": Q["to"], "to": Q["from"]}).status_code == 400
