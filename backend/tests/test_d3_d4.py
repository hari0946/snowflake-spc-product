import math

import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.spc import constants
from app.spc.subgroups import d2_n, d3_and_d4, d3_n
from tests.helpers import assert_close

TOL = 1e-4  # the TEST line's absolute tolerance


# ---- the TEST line ----

def test_n5_step_by_step():
    assert_close(3 * 0.8641 / 2.3259, 1.1145, TOL)
    d3f, d4f, clamped = d3_and_d4(5)
    unclamped = 1 - 3 * d3_n(5) / d2_n(5)
    assert_close(unclamped, -0.1145, TOL)
    assert d3f == 0.0 and clamped is True                 # D3 = max(0, -0.1145)
    assert_close(d4f, 2.1145, TOL)


def test_boundaries_n2_and_n7():
    d3f, d4f, clamped = d3_and_d4(2)
    assert_close(d4f, 3.2665, TOL) and d3f == 0.0 and clamped is True       # the 3.267 used for moving ranges
    d3f, d4f, clamped = d3_and_d4(7)
    assert_close(d3f, 0.0757, TOL)
    assert clamped is False and round(d3f, 3) == 0.076


# ---- published values and the clamp ----

def test_published_d4_values():
    for n, v in {2: 3.2665, 3: 2.5746, 4: 2.2820, 5: 2.1145}.items():
        assert_close(d3_and_d4(n)[1], v, TOL)               # the published values are rounded to 4 decimals
    assert round(d3_and_d4(4)[1], 4) == 2.2821              # exact 2.28205...: the printed 2.2820 / 2.282 is a truncation


def test_d3_is_zero_up_to_n_6_and_positive_from_n_7():
    for n in range(2, 7):
        d3f, _, clamped = d3_and_d4(n)
        assert d3f == 0.0 and clamped is True and 1 - 3 * d3_n(n) / d2_n(n) < 0, n
    for n in range(7, 26):
        d3f, _, clamped = d3_and_d4(n)
        assert d3f > 0 and clamped is False, n
    assert [n for n in range(2, 26) if d3_and_d4(n)[2]] == [2, 3, 4, 5, 6]


@pytest.mark.parametrize("n", range(2, 26))
def test_formulas_for_every_n(n):
    d3f, d4f, _ = d3_and_d4(n)
    ratio = 3 * d3_n(n) / d2_n(n)
    assert_close(d4f, 1 + ratio, 1e-15)
    assert_close(d3f, max(0.0, 1 - ratio), 1e-15)
    assert (d3f, d4f) == (constants.D3(n), constants.D4(n))              # the stored table, one constants version
    assert d4f > 1 and d3f < 1 and d3f < d4f


def test_unclamped_d3_and_d4_are_symmetric_about_one():
    for n in range(7, 26):
        d3f, d4f, _ = d3_and_d4(n)
        assert_close(d3f + d4f, 2.0, 1e-12)


def test_d4_decreases_with_n():
    d4s = [d3_and_d4(n)[1] for n in range(2, 26)]
    assert d4s == sorted(d4s, reverse=True)


def test_the_factors_give_three_sigma_limits_for_the_range():
    # for a given sigma, R-bar = d2 sigma and sigma_R = d3 sigma: UCL = D4 R-bar = (d2 + 3 d3) sigma, LCL = (d2 - 3 d3) sigma
    n, sigma = 5, 2.0
    d3f, d4f, _ = d3_and_d4(n)
    rbar = d2_n(n) * sigma
    assert_close(d4f * rbar, (d2_n(n) + 3 * d3_n(n)) * sigma, 1e-12)
    assert (d2_n(n) - 3 * d3_n(n)) * sigma < 0 and d3f * rbar == 0.0       # the lower limit would be negative: floor 0


@pytest.mark.parametrize("bad", [1, 0, -2, 26, 2.5, "5", None, True])
def test_n_outside_2_to_25_is_rejected(bad):
    with pytest.raises(ValueError):
        d3_and_d4(bad)


# ---- served as D3, D4 and lcl_is_clamped of ConstantsOut ----

def test_route_fields():
    with TestClient(app) as c:
        d = c.get("/api/v1/constants/5").json()["data"]
        assert (d["D3"], d["D4"], d["lcl_is_clamped"]) == d3_and_d4(5) and d["D3"] == 0.0 and d["lcl_is_clamped"] is True
        assert_close(d["D4"], 2.1145, TOL)
        assert_close(c.get("/api/v1/constants/2").json()["data"]["D4"], 3.2665, TOL)
        s = c.get("/api/v1/constants/7").json()["data"]
        assert_close(s["D3"], 0.0757, TOL) and s["lcl_is_clamped"] is False
        assert c.get("/api/v1/constants/1").status_code == 400


def test_route_flag_flips_between_n_6_and_n_7():
    with TestClient(app) as c:
        flags = {n: c.get(f"/api/v1/constants/{n}").json()["data"]["lcl_is_clamped"] for n in (2, 6, 7, 25)}
    assert flags == {2: True, 6: True, 7: False, 25: False}


def test_route_d3_d4_use_the_same_d2_d3_as_the_other_fields():
    with TestClient(app) as c:
        d = c.get("/api/v1/constants/9").json()["data"]
    assert_close(d["D4"], 1 + 3 * d["d3"] / d["d2"], 1e-15)
    assert_close(d["D3"], max(0.0, 1 - 3 * d["d3"] / d["d2"]), 1e-15)
