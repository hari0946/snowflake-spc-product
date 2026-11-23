import math

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.spc import constants
from app.spc.subgroups import a2_and_a3, c4_n, d2_n
from tests.fixtures import SAMPLE_B_2D
from tests.helpers import assert_close

TOL = 1e-4  # the TEST line's absolute tolerance


# ---- the TEST line ----

def test_n5_step_by_step():
    assert_close(3 / (2.3259 * 2.2361), 0.5768, TOL)
    assert_close(3 / (0.9400 * 2.2361), 1.4273, TOL)
    a2, a3 = a2_and_a3(5)
    assert_close(a2, 0.5768, TOL)
    assert_close(a3, 1.4273, TOL)


def test_boundary_n2():
    a2, a3 = a2_and_a3(2)
    assert_close(a2, 1.8800, TOL)
    assert_close(a3, 2.6587, TOL)


# ---- published values ----

def test_published_values_to_4_decimals():
    for n, v in {2: 1.8800, 3: 1.0233, 4: 0.7286, 5: 0.5768}.items():
        assert round(a2_and_a3(n)[0], 4) == v, n
    for n, v in {2: 2.6587, 5: 1.4273, 10: 0.9754}.items():
        assert round(a2_and_a3(n)[1], 4) == v, n


# ---- the method ----

@pytest.mark.parametrize("n", range(2, 26))
def test_formulas_for_every_n_with_the_same_constants_version(n):
    a2, a3 = a2_and_a3(n)
    assert_close(a2, 3 / (d2_n(n) * math.sqrt(n)), 1e-15)
    assert_close(a3, 3 / (c4_n(n) * math.sqrt(n)), 1e-15)
    assert (a2, a3) == (constants.A2(n), constants.A3(n))             # the stored values, built with d2 and c4


def test_other_multipliers_are_L_over_d2_root_n():
    for L in (1.0, 2.0, 2.5, 3.5):
        a2, a3 = a2_and_a3(7, L)
        assert_close(a2, L / (d2_n(7) * math.sqrt(7)), 1e-15)
        assert_close(a3, L / (c4_n(7) * math.sqrt(7)), 1e-15)
        assert_close(a2, a2_and_a3(7)[0] * L / 3, 1e-12)               # proportional to L
    assert a2_and_a3(5, 3) == a2_and_a3(5, 3.0) == a2_and_a3(5)


def test_a2_a3_decrease_with_n_and_a3_exceeds_a2():
    pairs = [a2_and_a3(n) for n in range(2, 26)]
    assert [p[0] for p in pairs] == sorted((p[0] for p in pairs), reverse=True)
    assert [p[1] for p in pairs] == sorted((p[1] for p in pairs), reverse=True)
    assert all(a3 > a2 for a2, a3 in pairs)


def test_the_factors_give_three_sigma_limits_on_sample_b():
    n, k = 5, 4
    xbar = SAMPLE_B_2D.mean(axis=1)
    rbar = float(np.mean(np.ptp(SAMPLE_B_2D, axis=1)))
    sbar = float(np.mean(SAMPLE_B_2D.std(axis=1, ddof=1)))
    a2, a3 = a2_and_a3(n)
    assert_close(a2 * rbar, 3 * (rbar / d2_n(n)) / math.sqrt(n), 1e-12)       # 3 * sigma_R / sqrt(n)
    assert_close(a3 * sbar, 3 * (sbar / c4_n(n)) / math.sqrt(n), 1e-12)       # 3 * sigma_S / sqrt(n)
    assert_close(a2 * rbar, 2.3073, TOL)
    assert k == len(xbar)


@pytest.mark.parametrize("bad", [1, 0, -2, 26, 2.5, "5", None, True])
def test_n_outside_2_to_25_is_rejected(bad):
    with pytest.raises(ValueError):
        a2_and_a3(bad)


@pytest.mark.parametrize("L", [0, -3, float("nan"), float("inf")])
def test_multiplier_must_be_positive_and_finite(L):
    with pytest.raises(ValueError):
        a2_and_a3(5, L)


# ---- served as A2 and A3 of ConstantsOut ----

def test_route_fields_a2_and_a3():
    with TestClient(app) as c:
        d = c.get("/api/v1/constants/5").json()["data"]
        assert (d["A2"], d["A3"]) == a2_and_a3(5) and d["version"] == "v1"
        assert_close(d["A2"], 0.5768, TOL)
        assert_close(d["A3"], 1.4273, TOL)
        d2 = c.get("/api/v1/constants/2").json()["data"]
        assert_close(d2["A2"], 1.8800, TOL)
        assert_close(d2["A3"], 2.6587, TOL)
        assert round(c.get("/api/v1/constants/10").json()["data"]["A3"], 4) == 0.9754
        assert c.get("/api/v1/constants/1").status_code == 400


def test_route_factors_use_the_same_version_as_d2_and_c4():
    with TestClient(app) as c:
        d = c.get("/api/v1/constants/8").json()["data"]
    assert_close(d["A2"], 3 / (d["d2"] * math.sqrt(8)), 1e-15)
    assert_close(d["A3"], 3 / (d["c4"] * math.sqrt(8)), 1e-15)
