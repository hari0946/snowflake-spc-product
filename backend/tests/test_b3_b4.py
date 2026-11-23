import math

import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.spc import constants
from app.spc.subgroups import b3_and_b4, c4_n
from tests.helpers import assert_close

TOL = 1e-4  # the TEST line's absolute tolerance


# ---- the TEST line ----

def test_n5_step_by_step():
    assert_close(c4_n(5), 0.9400, TOL)
    assert_close(math.sqrt(1 - 0.9400 ** 2), 0.3412, TOL)
    assert_close(3 * 0.3412 / 0.9400, 1.0890, TOL)
    b3, b4, clamped = b3_and_b4(5)
    assert_close(1 - 3 * math.sqrt(1 - c4_n(5) ** 2) / c4_n(5), -0.0890, TOL)
    assert b3 == 0.0 and clamped is True                       # B3 = max(0, -0.0890)
    assert_close(b4, 2.0890, TOL)


def test_boundary_n10():
    b3, b4, clamped = b3_and_b4(10)
    assert_close(b3, 0.2837, TOL)
    assert_close(b4, 1.7163, TOL)
    assert clamped is False


# ---- published values and the clamp ----

def test_published_b4_values():
    for n, v in {2: 3.2665, 5: 2.0890, 10: 1.7163}.items():
        assert_close(b3_and_b4(n)[1], v, TOL)
        assert round(b3_and_b4(n)[1], 4) == v


def test_b3_is_zero_up_to_n_5_and_positive_from_n_6():
    for n in range(2, 6):
        b3, _, clamped = b3_and_b4(n)
        assert b3 == 0.0 and clamped is True, n
    for n in range(6, 26):
        b3, _, clamped = b3_and_b4(n)
        assert b3 > 0 and clamped is False, n
    assert_close(b3_and_b4(6)[0], 0.0304, TOL) and round(b3_and_b4(6)[0], 3) == 0.030
    assert [n for n in range(2, 40) if b3_and_b4(n)[2]] == [2, 3, 4, 5]


@pytest.mark.parametrize("n", range(2, 26))
def test_formulas_for_every_n(n):
    b3, b4, _ = b3_and_b4(n)
    c4 = c4_n(n)
    r = 3 * math.sqrt(1 - c4 ** 2) / c4
    assert_close(b4, 1 + r, 1e-12)
    assert_close(b3, max(0.0, 1 - r), 1e-12)
    assert (b3, b4) == (constants.B3(n), constants.B4(n))       # the stored table, one constants version
    assert b4 > 1 and b3 < 1


def test_unclamped_b3_and_b4_are_symmetric_about_one():
    for n in range(6, 100):
        b3, b4, _ = b3_and_b4(n)
        assert_close(b3 + b4, 2.0, 1e-12)


def test_b4_decreases_and_b3_increases_with_n():
    b4s = [b3_and_b4(n)[1] for n in range(2, 200)]
    b3s = [b3_and_b4(n)[0] for n in range(2, 200)]
    assert b4s == sorted(b4s, reverse=True) and b3s == sorted(b3s)


# ---- large n: (1 - c4)(1 + c4) instead of 1 - c4^2 ----

def test_one_minus_c4_squared_is_computed_without_cancellation():
    n = 10**6
    c4 = c4_n(n)
    naive = 1 - c4 ** 2
    om = constants._one_minus_c4(n)
    assert_close(om, 1 / (4 * (n - 1)), 1e-12)                          # 1 - c4 ~ 1/(4(n-1)) to leading order
    safe = om * (1 + c4)
    assert abs(naive - safe) / safe > 1e-12                               # the direct subtraction has already lost digits
    b3, b4, clamped = b3_and_b4(n)
    assert_close(b4 - 1, 3 / math.sqrt(2 * (n - 1)), 1e-5 * (b4 - 1))   # sigma_s / c4 ~ 1 / sqrt(2(n-1)) for large n
    assert 0 < b3 < 1 < b4 and clamped is False


@pytest.mark.parametrize("n", [1001, 5000, 10**5, 10**7, 10**9, 10**12])
def test_large_n_is_smooth_finite_and_converges_to_one(n):
    b3, b4, clamped = b3_and_b4(n)
    assert math.isfinite(b3) and math.isfinite(b4) and 0 < b3 < 1 < b4 and clamped is False
    assert_close(b3 + b4, 2.0, 1e-12)
    assert_close(b4 - 1, 3 / math.sqrt(2 * (n - 1)), 2e-4 * (b4 - 1) + 1e-15)
    nxt = b3_and_b4(n * 2)[1]
    assert nxt < b4


def test_no_jump_where_the_c4_method_switches_at_n_1000():
    assert b3_and_b4(999)[1] > b3_and_b4(1000)[1] > b3_and_b4(1001)[1] > b3_and_b4(1002)[1]
    before = b3_and_b4(999)[1] - b3_and_b4(1000)[1]
    after = b3_and_b4(1000)[1] - b3_and_b4(1001)[1]
    assert abs(after - before) / before < 5e-3                        # steps shrink smoothly (~1.5/n): no jump at the switch


@pytest.mark.parametrize("bad", [1, 0, -2, 2.5, "5", None, True])
def test_n_below_2_or_not_an_integer_is_rejected(bad):
    with pytest.raises(ValueError):
        b3_and_b4(bad)


# ---- served as B3, B4 and s_lcl_is_clamped of ConstantsOut ----

def test_route_fields():
    with TestClient(app) as c:
        d = c.get("/api/v1/constants/5").json()["data"]
        assert (d["B3"], d["B4"], d["s_lcl_is_clamped"]) == b3_and_b4(5) and d["B3"] == 0.0 and d["s_lcl_is_clamped"] is True
        assert_close(d["B4"], 2.0890, TOL)
        t = c.get("/api/v1/constants/10").json()["data"]
        assert_close(t["B3"], 0.2837, TOL)
        assert_close(t["B4"], 1.7163, TOL)
        assert t["s_lcl_is_clamped"] is False
        assert_close(c.get("/api/v1/constants/2").json()["data"]["B4"], 3.2665, TOL)
        assert c.get("/api/v1/constants/1").status_code == 400


def test_route_flags_flip_at_the_right_n_and_are_independent():
    with TestClient(app) as c:
        rows = {n: c.get(f"/api/v1/constants/{n}").json()["data"] for n in (5, 6, 7)}
    assert (rows[5]["lcl_is_clamped"], rows[5]["s_lcl_is_clamped"]) == (True, True)       # R chart (n <= 6) and S chart (n <= 5)
    assert (rows[6]["lcl_is_clamped"], rows[6]["s_lcl_is_clamped"]) == (True, False)      # they differ at n = 6
    assert (rows[7]["lcl_is_clamped"], rows[7]["s_lcl_is_clamped"]) == (False, False)


def test_route_b3_b4_use_the_same_c4_as_the_other_fields():
    with TestClient(app) as c:
        d = c.get("/api/v1/constants/9").json()["data"]
    r = 3 * math.sqrt(1 - d["c4"] ** 2) / d["c4"]
    assert_close(d["B4"], 1 + r, 1e-12)
    assert_close(d["B3"], max(0.0, 1 - r), 1e-12)
