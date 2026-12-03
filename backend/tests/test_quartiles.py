import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.errors import InsufficientData
from app.main import app
from app.spc.basic_stats import IQR_TO_SIGMA, median, percentile, quartiles_and_iqr
from tests.fakes import FakeRepo
from tests.fixtures import SAMPLE_A, SAMPLE_B, SAMPLE_C, SAMPLE_E
from tests.helpers import assert_close

TOL = 1e-9  # the TEST line's absolute tolerance
URL = "/api/v1/parameters/1/stats/quartiles"
Q = {"from": "2026-01-01T00:00:00Z", "to": "2026-01-02T00:00:00Z", "machine_id": "M1", "product_id": "P1"}


def get(monkeypatch, values):
    FakeRepo(monkeypatch, values=values)
    with TestClient(app) as c:
        return c.get(URL, params=Q)


# ---- pure function: the TEST line ----
# robust sigma 1.8532 in the TEST line is a 4-decimal display of 2.5 / 1.349 = 1.853224...; the exact value is
# checked at 1e-9 against the formula and the display at 4 decimals.

def test_sample_a():
    r = quartiles_and_iqr(SAMPLE_A)
    assert r.n == 10 and r.method == "linear_type7"
    assert_close(r.q1, 12.25, TOL)
    assert_close(r.q3, 14.75, TOL)
    assert_close(r.iqr, 2.5, TOL)
    assert_close(r.robust_sigma_iqr, 2.5 / 1.349, TOL)
    assert round(r.robust_sigma_iqr, 4) == 1.8532
    assert_close(r.median, 13.5, TOL)


def test_sample_b_twenty_readings():
    r = quartiles_and_iqr(SAMPLE_B)
    assert r.n == 20
    assert_close(r.q1, 12.0, TOL)
    assert_close(r.q3, 15.0, TOL)
    assert_close(r.iqr, 3.0, TOL)


def test_boundary_identical_readings_have_zero_iqr():
    r = quartiles_and_iqr([5, 5, 5, 5])
    assert r.q1 == r.q3 == r.median == 5.0 and r.iqr == 0.0 and r.robust_sigma_iqr is None


# ---- the method ----

@pytest.mark.parametrize("x", [SAMPLE_A, SAMPLE_B, SAMPLE_C, SAMPLE_E, np.random.default_rng(4).normal(size=77)])
def test_matches_numpy_linear_and_percentile(x):
    r = quartiles_and_iqr(x)
    q1, med, q3 = np.percentile(x, [25, 50, 75], method="linear")
    assert_close(r.q1, float(q1), 1e-9)
    assert_close(r.median, float(med), 1e-9)
    assert_close(r.q3, float(q3), 1e-9)
    assert_close(r.iqr, float(q3 - q1), 1e-9)
    assert [v.value for v in percentile(x, [25, 75]).values] == [r.q1, r.q3]


def test_median_agrees_with_the_median_function():
    assert_close(quartiles_and_iqr(SAMPLE_E).median, median(SAMPLE_E), 1e-6)


def test_iqr_is_never_negative_and_is_order_independent():
    rng = np.random.default_rng(12)
    for _ in range(30):
        x = rng.normal(size=int(rng.integers(4, 40)))
        assert quartiles_and_iqr(x).iqr >= 0
        assert quartiles_and_iqr(x).iqr == quartiles_and_iqr(rng.permutation(x)).iqr


def test_robust_sigma_recovers_sigma_for_normal_data():
    x = np.random.default_rng(0).normal(10, 2.0, size=20000)
    assert abs(quartiles_and_iqr(x).robust_sigma_iqr - 2.0) < 0.1
    assert IQR_TO_SIGMA == 1.349


def test_more_than_half_identical_gives_zero_iqr_and_is_valid():
    r = quartiles_and_iqr([7, 7, 7, 7, 7, 7, 1, 9])
    assert r.iqr == 0.0 and r.q1 == 7.0 and r.q3 == 7.0 and r.robust_sigma_iqr is None and r.iqr_zero


# ---- edge cases ----

def test_n_below_four_is_insufficient():
    for v, found in (([], 0), ([1.0], 1), ([1.0, 2.0], 2), ([1.0, 2.0, 3.0], 3)):
        with pytest.raises(InsufficientData) as e:
            quartiles_and_iqr(v)
        assert (e.value.extra["n_found"], e.value.extra["n_required"]) == (found, 4)
    with pytest.raises(ValueError):
        quartiles_and_iqr([1.0, 2.0, 3.0, float("nan")])


# ---- route ----

def test_route_sample_a(monkeypatch):
    r = get(monkeypatch, SAMPLE_A)
    assert r.status_code == 200, r.text
    d, m = r.json()["data"], r.json()["meta"]
    assert set(d) == {"n", "q1", "median", "q3", "iqr", "robust_sigma_iqr", "method", "iqr_zero", "robust_sigma_reason_code"}
    assert (d["n"], d["q1"], d["median"], d["q3"], d["iqr"], d["method"]) == (10, 12.25, 13.5, 14.75, 2.5, "linear_type7")
    assert_close(d["robust_sigma_iqr"], 2.5 / 1.349, TOL)
    assert (m["n_used"], m["n_excluded"], m["n_null"]) == (10, 0, 0)


def test_route_sample_b_and_boundary(monkeypatch):
    d = get(monkeypatch, SAMPLE_B).json()["data"]
    assert (d["q1"], d["q3"], d["iqr"]) == (12.0, 15.0, 3.0)
    d = get(monkeypatch, [5, 5, 5, 5]).json()["data"]
    assert d["iqr"] == 0.0 and d["robust_sigma_iqr"] is None and d["iqr_zero"] is True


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
        assert c.get("/api/v1/parameters/9/stats/quartiles", params=Q).status_code == 404
        assert c.get(URL, params={**Q, "from": Q["to"], "to": Q["from"]}).status_code == 400
