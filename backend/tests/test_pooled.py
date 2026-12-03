import math

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.db import repo
from app.errors import InsufficientData
from app.main import app
from app.spc import constants
from app.spc.basic_stats import pooled_standard_deviation as pooled, split_by_key
from app.spc.sigma import estimate_sigma
from tests.fakes import FakeRepo, measurements_frame
from tests.fixtures import SAMPLE_B, SAMPLE_B_2D
from tests.helpers import assert_close

TOL = 1e-3  # the TEST line's absolute tolerance (its inputs are rounded to 4 decimals)
URL = "/api/v1/parameters/1/sigma/pooled"
Q = {"from": "2026-01-01T00:00:00Z", "to": "2026-01-02T00:00:00Z", "machine_id": "M1", "product_id": "P1"}

# Subgroups with exactly the TEST line's sizes and standard deviations (sums of squares 10, 10, 17.5, 10):
#   n = 4, s = 1.8257 (var 10/3)   n = 5, s = 1.5811 (var 2.5)   n = 6, s = 1.8708 (var 3.5)   n = 5, s = 1.5811
UNEQUAL = [[1, 2, 4, 5], [1, 2, 3, 4, 5], [1, 2, 3, 4, 5, 6], [11, 12, 13, 14, 15]]


# ---- pure function: the TEST line ----

def test_unequal_sizes_4_5_6_5():
    assert [round(float(np.std(g, ddof=1)), 4) for g in UNEQUAL] == [1.8257, 1.5811, 1.8708, 1.5811]
    r = pooled(UNEQUAL)
    num = sum((len(g) - 1) * np.var(g, ddof=1) for g in UNEQUAL)
    assert_close(float(num), 47.5, 1e-9)
    assert r.df == 16 and r.k == 4 and r.n_subgroups_skipped == 0
    assert_close(r.s_pooled, math.sqrt(47.5 / 16), 1e-12) and round(r.s_pooled, 4) == 1.7230
    assert_close(r.s_pooled, 1.7230, TOL)
    assert_close(r.c4, 0.9845, TOL)
    assert_close(r.sigma_unbiased, 1.7501, TOL)
    assert_close(r.sigma_unbiased, r.s_pooled / r.c4, 1e-12)


def test_the_s_i_are_not_averaged_directly():
    r = pooled(UNEQUAL)
    plain_mean_of_s = float(np.mean([np.std(g, ddof=1) for g in UNEQUAL]))      # 1.7147: the wrong way
    assert abs(r.s_pooled - plain_mean_of_s) > 5e-3


def test_boundary_equal_sizes_and_equal_s_sample_b():
    r = pooled(SAMPLE_B_2D)
    assert r.k == 4 and r.df == 16 and r.n_subgroups_skipped == 0
    assert_close(r.s_pooled, 1.5811, TOL)
    assert_close(r.s_pooled, math.sqrt(2.5), 1e-12)


# ---- the method ----

def test_matches_estimate_sigma_pooled():
    assert_close(pooled(UNEQUAL).sigma_unbiased, estimate_sigma(UNEQUAL, "pooled"), 1e-12)     # s_p / c4(nu + 1)


def test_c4_is_the_exact_formula_for_any_df_including_above_25():
    big = [np.random.default_rng(i).normal(size=8) for i in range(6)]          # nu = 42, c4(43)
    r = pooled(big)
    assert r.df == 42
    assert_close(r.c4, constants.c4_exact(43), 1e-15) and 0.99 < r.c4 < 1
    small = pooled([[1, 2], [3, 5]])                                           # nu = 2, c4(3)
    assert_close(small.c4, constants.c4(3), 1e-12)


def test_single_reading_subgroups_are_skipped_and_counted():
    r = pooled([[1, 2, 3], [9], [4, 6], [7]])
    assert r.k == 2 and r.df == 3 and r.n_subgroups_skipped == 2
    assert_close(r.s_pooled, pooled([[1, 2, 3], [4, 6]]).s_pooled, 1e-15)


def test_all_variances_zero_gives_zero():
    r = pooled([[5, 5, 5], [7, 7]])
    assert r.s_pooled == 0.0 and r.sigma_unbiased == 0.0 and r.df == 3


def test_large_offset_small_spread():
    r = pooled([1_000_000.0 + np.array([-0.001, 0.0, 0.001]), 1_000_000.0 + np.array([0.0, 0.002])])
    assert_close(r.s_pooled, math.sqrt((2e-6 + 2e-6) / 3), 1e-9)


def test_nu_zero_is_insufficient():
    for groups, found in (([], 0), ([[1.0]], 1), ([[1.0], [2.0], [3.0]], 1)):
        with pytest.raises(InsufficientData) as e:
            pooled(groups)
        assert (e.value.extra["n_found"], e.value.extra["n_required"]) == (found, 2)


def test_split_by_key_keeps_first_appearance_order_and_drops_missing_keys():
    groups = split_by_key([1, 2, 3, 4, 5], ["b", "b", None, "a", "a"])
    assert [g.tolist() for g in groups] == [[1.0, 2.0], [4.0, 5.0]]
    with pytest.raises(ValueError):
        split_by_key([1, 2], ["a"])


# ---- route ----

def get(monkeypatch, values, params=None):
    FakeRepo(monkeypatch, values=values)
    with TestClient(app) as c:
        merged = {**Q, "subgroup_size": 5, **(params or {})}
        return c.get(URL, params={k: v for k, v in merged.items() if v is not None})    # None removes a parameter


def test_route_equal_subgroups_sample_b(monkeypatch):
    r = get(monkeypatch, SAMPLE_B)
    assert r.status_code == 200, r.text
    d, m = r.json()["data"], r.json()["meta"]
    assert set(d) == {"k", "df", "s_pooled", "c4", "sigma_unbiased", "n_subgroups_skipped", "reason_code"}
    assert (d["k"], d["df"], d["n_subgroups_skipped"]) == (4, 16, 0)
    assert_close(d["s_pooled"], 1.5811, TOL)
    assert_close(d["c4"], 0.9845, TOL)
    assert (m["n_used"], m["n_excluded"], m["n_null"]) == (20, 0, 0)


def test_route_unequal_subgroups_from_existing_subgroup_ids(monkeypatch):
    FakeRepo(monkeypatch, values=[0] * 20)
    values = [v for g in UNEQUAL for v in g]
    frame = measurements_frame([float(v) for v in values])
    frame["SUBGROUP_ID"] = [f"g{i}" for i, g in enumerate(UNEQUAL) for _ in g]

    async def with_ids(param_id, from_ts, to_ts, machine_id=None, product_id=None, limit=None):
        return repo.FrameResult(frame, "q-ids")

    monkeypatch.setattr(repo, "fetch_measurements", with_ids)
    with TestClient(app) as c:
        d = c.get(URL, params={**Q, "subgroup_size": 5}).json()["data"]
    assert (d["k"], d["df"]) == (4, 16)
    assert_close(d["s_pooled"], 1.7230, TOL)
    assert_close(d["sigma_unbiased"], 1.7501, TOL)


def test_route_skips_a_short_last_subgroup(monkeypatch):
    d = get(monkeypatch, list(SAMPLE_B) + [3.0]).json()["data"]            # 21 readings -> 4 full subgroups + 1 of size 1
    assert (d["k"], d["df"], d["n_subgroups_skipped"]) == (4, 16, 1)


def test_route_subgroup_seconds(monkeypatch):
    d = get(monkeypatch, SAMPLE_B, {"subgroup_seconds": 300, "subgroup_size": None}).json()["data"]
    assert (d["k"], d["df"]) == (4, 16)


def test_route_nu_zero_is_422(monkeypatch):
    r = get(monkeypatch, SAMPLE_B, {"subgroup_size": 1})
    assert r.status_code == 422 and (r.json()["n_found"], r.json()["n_required"]) == (1, 2)
    r = get(monkeypatch, [], {"subgroup_size": 3})
    assert r.status_code == 422 and r.json()["n_found"] == 0


@pytest.mark.parametrize("params", [{"subgroup_size": None}, {"subgroup_seconds": 60}, {"subgroup_size": 0}, {"subgroup_size": -2}])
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
        assert c.get("/api/v1/parameters/9/sigma/pooled", params={**Q, "subgroup_size": 5}).status_code == 404
        assert c.get(URL, params={**Q, "subgroup_size": 5, "from": Q["to"], "to": Q["from"]}).status_code == 400
