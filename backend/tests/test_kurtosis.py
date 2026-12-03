import numpy as np
import pytest
from fastapi.testclient import TestClient
from scipy import stats

from app.errors import InsufficientData
from app.main import app
from app.spc.basic_stats import classify_kurtosis, excess_kurtosis
from tests.fakes import FakeRepo
from tests.fixtures import SAMPLE_A, SAMPLE_C, SAMPLE_E
from tests.helpers import assert_close

TOL = 1e-4  # the TEST line's absolute tolerance
URL = "/api/v1/parameters/1/stats/kurtosis"
Q = {"from": "2026-01-01T00:00:00Z", "to": "2026-01-02T00:00:00Z", "machine_id": "M1", "product_id": "P1"}


def get(monkeypatch, values):
    FakeRepo(monkeypatch, values=values)
    with TestClient(app) as c:
        return c.get(URL, params=Q)


def g2_by_definition(x):
    x = np.asarray(x, dtype=float)
    n = len(x)
    z = (x - x.mean()) / x.std(ddof=1)
    return n * (n + 1) / ((n - 1) * (n - 2) * (n - 3)) * np.sum(z ** 4) - 3 * (n - 1) ** 2 / ((n - 2) * (n - 3))


# ---- pure function: the TEST line ----

def test_sample_e_step_by_step():
    x = SAMPLE_E
    z = (x - x.mean()) / x.std(ddof=1)
    assert_close(float((z ** 4).sum()), 32.2116, TOL)
    assert_close(90 / 336 * float((z ** 4).sum()), 8.6281, TOL)
    assert_close(3 * 64 / 42, 4.5714, TOL)
    r = excess_kurtosis(x)
    assert r.n == 9
    assert_close(r.excess_kurtosis, 4.0567, TOL)
    assert_close(r.excess_kurtosis, g2_by_definition(x), 1e-12)


def test_boundary_1_2_3_4_is_minus_1_point_2():
    assert_close(excess_kurtosis([1, 2, 3, 4]).excess_kurtosis, -1.2, TOL)


# ---- the formula ----

@pytest.mark.parametrize("x", [SAMPLE_A, SAMPLE_C, SAMPLE_E, np.random.default_rng(6).exponential(size=60)])
def test_matches_excel_kurt_and_minitab(x):
    assert_close(excess_kurtosis(x).excess_kurtosis, g2_by_definition(x), 1e-12)
    assert_close(excess_kurtosis(x).excess_kurtosis, float(stats.kurtosis(x, fisher=True, bias=False)), 1e-9)


def test_normal_data_is_near_zero_for_large_n():
    assert abs(excess_kurtosis(np.random.default_rng(1).normal(size=20000)).excess_kurtosis) < 0.15


def test_outlier_dominates_and_max_abs_z_is_shown():
    base = np.random.default_rng(3).normal(size=60)
    plain = excess_kurtosis(base)
    spiked = excess_kurtosis(np.append(base, 15.0))
    assert spiked.excess_kurtosis > plain.excess_kurtosis + 10
    assert spiked.max_abs_z > 5 > plain.max_abs_z
    assert_close(spiked.max_abs_z, float(np.max(np.abs((np.append(base, 15.0) - np.append(base, 15.0).mean())
                                                      / np.append(base, 15.0).std(ddof=1)))), 1e-12)


def test_max_abs_z_for_sample_e():
    z = (SAMPLE_E - SAMPLE_E.mean()) / SAMPLE_E.std(ddof=1)
    assert_close(excess_kurtosis(SAMPLE_E).max_abs_z, float(np.abs(z).max()), 1e-12)     # the reading 20


# ---- edge cases ----

def test_n_below_four_is_insufficient():
    for v, found in (([], 0), ([1.0], 1), ([1.0, 2.0], 2), ([1.0, 2.0, 3.0], 3)):
        with pytest.raises(InsufficientData) as e:
            excess_kurtosis(v)
        assert (e.value.extra["n_found"], e.value.extra["n_required"]) == (found, 4)


def test_zero_variance_is_null_with_reason():
    r = excess_kurtosis([4.0] * 6)
    assert r.excess_kurtosis is None and r.classification is None and r.max_abs_z is None
    assert r.reason_code == "ZERO_VARIANCE"
    assert excess_kurtosis([4.0] * 80).reason_code == "ZERO_VARIANCE"


def test_small_n_returns_the_value_without_classification():
    r = excess_kurtosis(SAMPLE_E)
    assert r.excess_kurtosis is not None and r.classification is None and r.reason_code is None
    assert excess_kurtosis(np.random.default_rng(2).normal(size=29)).classification is None


def test_classification_starts_at_n_30():
    r = excess_kurtosis(np.random.default_rng(2).normal(size=30))
    assert r.classification in {"light", "normal", "heavy"}


@pytest.mark.parametrize("g2,expected", [(0.0, "normal"), (1.0, "normal"), (-1.0, "normal"), (1.0001, "heavy"),
                                         (4.0, "heavy"), (-1.0001, "light"), (-1.2, "light")])
def test_classification_thresholds(g2, expected):
    assert classify_kurtosis(g2) == expected


def test_real_data_classes():
    assert excess_kurtosis(np.random.default_rng(9).normal(size=300)).classification == "normal"
    assert excess_kurtosis(np.random.default_rng(9).standard_t(3, size=300)).classification == "heavy"
    assert excess_kurtosis(np.random.default_rng(9).uniform(size=300)).classification == "light"   # uniform: -1.2


def test_large_offset_small_spread_keeps_the_shape():
    x = np.array([-0.003, -0.001, 0.0, 0.001, 0.010, 0.002])
    assert_close(excess_kurtosis(1_000_000.0 + x).excess_kurtosis, excess_kurtosis(x).excess_kurtosis, 1e-5)


# ---- route ----

def test_route_sample_e(monkeypatch):
    r = get(monkeypatch, SAMPLE_E)
    assert r.status_code == 200, r.text
    d, m = r.json()["data"], r.json()["meta"]
    assert d["n"] == 9 and d["classification"] is None and d["reason_code"] is None
    assert_close(d["excess_kurtosis"], 4.0567, TOL)
    assert_close(d["max_abs_z"], 2.3558, 1e-3)
    assert set(d) == {"n", "excess_kurtosis", "classification", "max_abs_z", "reason_code", "hint"}
    assert (m["n_used"], m["n_excluded"], m["n_null"]) == (9, 0, 0)


def test_route_boundary_and_zero_variance(monkeypatch):
    assert_close(get(monkeypatch, [1, 2, 3, 4]).json()["data"]["excess_kurtosis"], -1.2, TOL)
    d = get(monkeypatch, [5, 5, 5, 5]).json()["data"]
    assert d["excess_kurtosis"] is None and d["reason_code"] == "ZERO_VARIANCE" and d["max_abs_z"] is None


def test_route_classified_at_50_plus(monkeypatch):
    d = get(monkeypatch, np.random.default_rng(9).standard_t(3, size=200).tolist()).json()["data"]
    assert d["classification"] == "heavy" and d["max_abs_z"] > 3


def test_route_n_below_four_is_422(monkeypatch):
    r = get(monkeypatch, [1.0, 2.0, 3.0])
    assert r.status_code == 422 and (r.json()["n_found"], r.json()["n_required"]) == (3, 4)
    assert get(monkeypatch, []).status_code == 422


@pytest.mark.parametrize("missing", ["machine_id", "product_id"])
def test_machine_and_product_are_required(monkeypatch, missing):
    FakeRepo(monkeypatch, values=SAMPLE_E)
    with TestClient(app) as c:
        r = c.get(URL, params={k: v for k, v in Q.items() if k != missing})
    assert r.status_code == 400 and missing in r.json()["detail"]


def test_route_errors(monkeypatch):
    FakeRepo(monkeypatch, values=SAMPLE_E)
    with TestClient(app) as c:
        assert c.get("/api/v1/parameters/9/stats/kurtosis", params=Q).status_code == 404
        assert c.get(URL, params={**Q, "from": Q["to"], "to": Q["from"]}).status_code == 400
