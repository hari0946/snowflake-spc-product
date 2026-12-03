"""Structure/consistency tests. Expected numeric TEST lines have not been supplied yet, so nothing
here asserts a hand-copied table value; constants are checked against the stated formulas."""
import math

import numpy as np
import pytest
from scipy import integrate
from scipy.special import gammaln, ndtr

from app.errors import InsufficientData
from app.spc import constants as c
from app.spc.sigma import estimate_sigma
from tests.fixtures import SAMPLE_A, SAMPLE_B, SAMPLE_B_2D, SAMPLE_C
from tests.helpers import assert_close

NS = range(2, 26)


@pytest.mark.parametrize("n", NS)
def test_derived_constants_follow_the_stated_formulas(n):
    d2, d3, c4 = c.d2(n), c.d3(n), c.c4(n)
    assert_close(c.A2(n), 3 / (d2 * math.sqrt(n)), 1e-12)
    assert_close(c.A3(n), 3 / (c4 * math.sqrt(n)), 1e-12)
    assert_close(c.D3(n), max(0.0, 1 - 3 * d3 / d2), 1e-12)
    assert_close(c.D4(n), 1 + 3 * d3 / d2, 1e-12)
    s = math.sqrt(1 - c4 * c4) / c4
    assert_close(c.B3(n), max(0.0, 1 - 3 * s), 1e-12)
    assert_close(c.B4(n), 1 + 3 * s, 1e-12)
    assert_close(c.E2(n), 3 / d2, 1e-12)


@pytest.mark.parametrize("n", NS)
def test_c4_matches_gamma_formula(n):
    expected = math.sqrt(2 / (n - 1)) * math.exp(gammaln(n / 2) - gammaln((n - 1) / 2))
    assert_close(c.c4(n), expected, 1e-12)


@pytest.mark.parametrize("n", [2, 7, 25])
def test_d2_matches_independent_integration(n):
    v, _ = integrate.quad(lambda x: 1 - ndtr(x) ** n - (1 - ndtr(x)) ** n, -12, 12, epsabs=1e-12)
    assert_close(c.d2(n), v, 1e-9)


@pytest.mark.parametrize("n", [2, 6])
def test_d3_matches_monte_carlo_of_the_range(n):
    rng = np.random.default_rng(12345)
    r = np.ptp(rng.standard_normal((400_000, n)), axis=1)
    assert_close(r.mean(), c.d2(n), 5e-3)
    assert_close(r.std(), c.d3(n), 5e-3)


def test_monotonic_and_bounds():
    d2s = [c.d2(n) for n in NS]
    assert d2s == sorted(d2s) and len(set(d2s)) == len(d2s)
    c4s = [c.c4(n) for n in NS]
    assert c4s == sorted(c4s) and all(0 < v < 1 for v in c4s)
    assert all(c.D3(n) >= 0 and c.B3(n) >= 0 and c.D4(n) > 1 and c.B4(n) > 1 for n in NS)


@pytest.mark.parametrize("bad", [1, 26, 0, -3, 2.5, "5", None, True])
def test_n_out_of_range_or_not_integer(bad):
    with pytest.raises(ValueError):
        c.d2(bad)


def test_numpy_int_accepted_and_float_keys_rejected():
    assert c.d2(np.int64(5)) == c.d2(5)
    with pytest.raises(ValueError):                         # guardrail 26.5: the lookup key is an integer, 5.0 is not one
        c.d2(5.0)


def test_tables_are_read_only():
    with pytest.raises(TypeError):
        c._TABLES["d2"][2] = 0.0  # type: ignore[index]


def test_constants_version_defined():
    assert hasattr(c, "CONSTANTS_VERSION")


# ---- estimate_sigma (formulas as stated; fixtures A, B, C) ----

def test_rbar_sample_b():
    ranges = SAMPLE_B_2D.max(axis=1) - SAMPLE_B_2D.min(axis=1)
    assert_close(estimate_sigma(SAMPLE_B_2D, "rbar"), ranges.mean() / c.d2(5))
    assert_close(estimate_sigma(list(SAMPLE_B_2D), "rbar"), ranges.mean() / c.d2(5))


def test_sbar_sample_b():
    sbar = np.std(SAMPLE_B_2D, axis=1, ddof=1).mean()
    assert_close(estimate_sigma(SAMPLE_B_2D, "sbar"), sbar / c.c4(5))


def test_mr_and_overall_samples():
    assert_close(estimate_sigma(SAMPLE_A, "mr"), np.abs(np.diff(SAMPLE_A)).mean() / c.d2(2))
    assert_close(estimate_sigma(SAMPLE_C, "overall"), np.std(SAMPLE_C, ddof=1))


def test_pooled_equal_sizes_and_unequal_sizes():
    s2 = np.var(SAMPLE_B_2D, axis=1, ddof=1)
    nu = 16
    assert_close(estimate_sigma(SAMPLE_B_2D, "pooled"), math.sqrt(s2.mean()) / c.c4_exact(nu + 1))     # s_p / c4(nu + 1)
    groups = [SAMPLE_A[:4], SAMPLE_A[4:10]]
    expect = math.sqrt((3 * np.var(groups[0], ddof=1) + 5 * np.var(groups[1], ddof=1)) / 8) / c.c4_exact(8 + 1)
    assert_close(estimate_sigma(groups, "pooled"), expect)


def test_constant_data_gives_zero_sigma():
    assert estimate_sigma(np.full(6, 3.0), "overall") == 0.0
    assert estimate_sigma(np.full((3, 4), 3.0), "rbar") == 0.0


@pytest.mark.parametrize("data,method,found,required", [
    ([1.0], "mr", 1, 2), ([], "overall", 0, 2), ([[1.0], [2.0]], "pooled", 2, 2), ([[1.0], [2.0]], "rbar", 1, 2),
])
def test_insufficient_data(data, method, found, required):
    with pytest.raises(InsufficientData) as e:
        estimate_sigma(data, method)
    assert (e.value.extra["n_found"], e.value.extra["n_required"]) == (found, required)


def test_invalid_inputs():
    with pytest.raises(ValueError):
        estimate_sigma(SAMPLE_A, "bogus")
    with pytest.raises(ValueError):
        estimate_sigma([[1.0, 2.0], [1.0, 2.0, 3.0]], "rbar")
    with pytest.raises(ValueError):
        estimate_sigma(np.array([1.0, np.nan, 3.0]), "overall")
    with pytest.raises(ValueError):
        estimate_sigma(SAMPLE_B_2D, "overall")
