import numpy as np
import pytest
from fastapi.testclient import TestClient
from scipy import stats

from app.errors import InsufficientData
from app.main import app
from app.spc.basic_stats import MAD_TO_SIGMA, median_absolute_deviation_mad as mad_stat
from tests.fakes import FakeRepo
from tests.fixtures import SAMPLE_A, SAMPLE_C, SAMPLE_E
from tests.helpers import assert_close

TOL = 1e-4  # the TEST line's absolute tolerance
URL = "/api/v1/parameters/1/stats/mad"
Q = {"from": "2026-01-01T00:00:00Z", "to": "2026-01-02T00:00:00Z", "machine_id": "M1", "product_id": "P1"}


def get(monkeypatch, values):
    FakeRepo(monkeypatch, values=values)
    with TestClient(app) as c:
        return c.get(URL, params=Q)


# ---- pure function: the TEST line ----

def test_sample_a():
    absdev = np.abs(SAMPLE_A - 13.5)
    assert absdev.tolist() == [1.5, 1.5, 2.5, 0.5, 0.5, 2.5, 1.5, 0.5, 1.5, 0.5]
    assert sorted(absdev.tolist()) == [0.5] * 4 + [1.5] * 4 + [2.5] * 2
    r = mad_stat(SAMPLE_A)
    assert r.n == 10
    assert_close(r.median, 13.5, TOL)
    assert_close(r.mad, 1.5, TOL)
    assert_close(r.robust_sigma, 2.2239, TOL)
    assert_close(r.robust_sigma, 1.5 / stats.norm.ppf(0.75), 1e-12)


def test_sample_e():
    r = mad_stat(SAMPLE_E)
    assert_close(r.median, 12.0, TOL)
    assert_close(r.mad, 1.0, TOL)
    assert_close(r.robust_sigma, 1.4826, TOL)


# ---- the method ----

def test_constant_is_one_over_the_75th_percentile_of_the_normal():
    assert abs(MAD_TO_SIGMA - 1 / stats.norm.ppf(0.75)) < 1e-12


@pytest.mark.parametrize("x", [SAMPLE_A, SAMPLE_C, SAMPLE_E, np.random.default_rng(3).normal(size=51)])
def test_matches_scipy_and_numpy(x):
    r = mad_stat(x)
    assert_close(r.mad, float(stats.median_abs_deviation(x, scale=1.0)), 1e-12)
    assert_close(r.median, float(np.median(x)), 1e-12)
    assert_close(r.s, float(np.std(x, ddof=1)), 1e-12)
    assert_close(r.ratio_s_to_robust, r.s / (MAD_TO_SIGMA * r.mad), 1e-12)


def test_midpoint_rule_for_even_n_for_both_medians():
    r = mad_stat([1, 2, 4, 9])          # median 3; |dev| = 2, 1, 1, 6 -> sorted 1, 1, 2, 6 -> MAD (1 + 2) / 2
    assert r.median == 3.0 and r.mad == 1.5


def test_medians_are_not_rounded():
    r = mad_stat([0.1000001, 0.2000003, 0.3, 0.4])
    assert r.median == (0.2000003 + 0.3) / 2


def test_robust_sigma_recovers_sigma_and_ignores_an_outlier():
    x = np.random.default_rng(0).normal(10, 2.0, size=20000)
    assert abs(mad_stat(x).robust_sigma - 2.0) < 0.1
    base = np.random.default_rng(1).normal(size=40)
    spiked = np.append(base, 500.0)
    assert mad_stat(spiked).s > 10 * mad_stat(base).s
    assert mad_stat(spiked).robust_sigma < 2 * mad_stat(base).robust_sigma


# ---- edge cases ----

def test_mad_zero_gives_robust_sigma_zero_and_null_ratio():
    r = mad_stat([5, 5, 5, 5, 1, 9])          # four of six equal the median
    assert r.mad == 0.0 and r.robust_sigma == 0.0 and r.ratio_s_to_robust is None and r.s > 0
    r2 = mad_stat([3.0] * 5)
    assert r2.mad == 0.0 and r2.s == 0.0 and r2.ratio_s_to_robust is None


def test_exactly_half_equal_to_the_median_gives_mad_zero():
    assert mad_stat([4, 4, 4, 4, 1, 9]).mad == 0.0      # median 4, |dev| = 0 0 0 0 3 5: MAD (0 + 0) / 2
    assert mad_stat([4, 4, 4, 1, 2, 9]).mad > 0.0       # median 3: fewer than half equal it


def test_n_below_four_is_insufficient():
    for v, found in (([], 0), ([1.0], 1), ([1.0, 2.0], 2), ([1.0, 2.0, 3.0], 3)):
        with pytest.raises(InsufficientData) as e:
            mad_stat(v)
        assert (e.value.extra["n_found"], e.value.extra["n_required"]) == (found, 4)


# ---- route ----

def test_route_sample_a(monkeypatch):
    r = get(monkeypatch, SAMPLE_A)
    assert r.status_code == 200, r.text
    d, m = r.json()["data"], r.json()["meta"]
    assert set(d) == {"n", "median", "mad", "robust_sigma", "s", "ratio_s_to_robust", "reason_code"}
    assert d["n"] == 10 and d["median"] == 13.5 and d["mad"] == 1.5
    assert_close(d["robust_sigma"], 2.2239, TOL)
    assert_close(d["s"], 1.5811388300841898, 1e-9)
    assert_close(d["ratio_s_to_robust"], d["s"] / d["robust_sigma"], 1e-12)
    assert (m["n_used"], m["n_excluded"], m["n_null"]) == (10, 0, 0)


def test_route_sample_e_and_mad_zero(monkeypatch):
    d = get(monkeypatch, SAMPLE_E).json()["data"]
    assert (d["median"], d["mad"]) == (12.0, 1.0)
    d = get(monkeypatch, [5, 5, 5, 5, 1, 9]).json()["data"]
    assert d["mad"] == 0.0 and d["robust_sigma"] == 0.0 and d["ratio_s_to_robust"] is None


def test_route_n_below_four_is_422(monkeypatch):
    r = get(monkeypatch, [1.0, 2.0, 3.0])
    assert r.status_code == 422 and (r.json()["n_found"], r.json()["n_required"]) == (3, 4)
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
        assert c.get("/api/v1/parameters/9/stats/mad", params=Q).status_code == 404
        assert c.get(URL, params={**Q, "from": Q["to"], "to": Q["from"]}).status_code == 400
