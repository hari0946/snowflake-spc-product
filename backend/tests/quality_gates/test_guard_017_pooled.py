"""Guardrails item 17: Pooled standard deviation. One test per guardrail: test_g17_<n>."""
import numpy as np
import pytest
from fastapi.testclient import TestClient
from scipy.special import gammaln

from app.errors import InsufficientData
from app.main import app
from app.spc import basic_stats
from app.spc.sigma import estimate_sigma
from tests.fakes import FakeRepo

URL = "/api/v1/parameters/1/sigma/pooled"
Q = {"from": "2026-01-01T00:00:00Z", "to": "2026-01-02T00:00:00Z", "machine_id": "M1", "product_id": "P1"}


def _get(monkeypatch, values, size):
    FakeRepo(monkeypatch, values=values)
    with TestClient(app) as c:
        return c.get(URL, params={**Q, "subgroup_size": size})


def test_g17_1():
    groups = [[1.0, 2.0, 3.0], [5.0], [4.0, 6.0], [9.0]]                            # sizes 3, 1, 2, 1
    r = basic_stats.pooled_standard_deviation(groups)
    assert r.k == 2 and r.n_subgroups_skipped == 2 and r.df == 3
    expected = np.sqrt((2 * 1.0 + 1 * 2.0) / 3)                                     # s1^2 = 1, s3^2 = 2
    assert r.s_pooled == pytest.approx(expected, rel=1e-12)


def test_g17_2(monkeypatch):
    with pytest.raises(InsufficientData) as e:
        basic_stats.pooled_standard_deviation([[1.0], [2.0], [3.0]])
    assert e.value.extra["n_found"] == 1 and e.value.extra["n_required"] == 2
    r = _get(monkeypatch, [1.0, 2.0, 3.0, 4.0], 1)
    assert r.status_code == 422 and r.json()["code"] == "INSUFFICIENT_DATA"


def test_g17_3(monkeypatch):
    r = basic_stats.pooled_standard_deviation([[4.0, 4.0, 4.0], [7.0, 7.0], [9.0, 9.0, 9.0, 9.0]])
    assert r.s_pooled == 0.0 and r.sigma_unbiased == 0.0 and r.reason_code == "ZERO_VARIANCE"
    d = _get(monkeypatch, [4.0, 4.0, 4.0, 7.0, 7.0, 7.0], 3).json()["data"]
    assert d["s_pooled"] == 0.0 and d["sigma_unbiased"] == 0.0 and d["reason_code"] == "ZERO_VARIANCE"
    assert estimate_sigma([[4.0, 4.0, 4.0], [7.0, 7.0, 7.0]], "pooled") == 0.0       # the dependent estimator: 0.0, no division error
    assert basic_stats.pooled_standard_deviation([[1.0, 2.0], [2.0, 4.0]]).reason_code is None


def test_g17_4():
    rng = np.random.default_rng(8)
    groups = [rng.normal(size=2) for _ in range(5000)]                              # nu = 5,000
    r = basic_stats.pooled_standard_deviation(groups)
    assert r.df == 5000
    n = 5001
    exact = np.sqrt(2.0 / (n - 1)) * np.exp(gammaln(n / 2) - gammaln((n - 1) / 2))
    assert r.c4 == pytest.approx(float(exact), abs=1e-10) and 0.9999 < r.c4 < 1.0
    assert r.sigma_unbiased == pytest.approx(r.s_pooled / r.c4, rel=1e-12)
    big = [rng.normal(size=3) for _ in range(40000)]                                # nu = 80,000: still no KeyError
    assert 0.99999 < basic_stats.pooled_standard_deviation(big).c4 < 1.0


def test_g17_5(monkeypatch):
    r = _get(monkeypatch, [1.0, 3.0, float("nan"), 5.0, 9.0, float("inf"), 4.0, 6.0], 2)
    d, m = r.json()["data"], r.json()["meta"]
    assert r.status_code == 200 and m["n_null"] == 2 and np.isfinite(d["s_pooled"]) and d["k"] == 3
