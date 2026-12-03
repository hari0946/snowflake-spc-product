"""Guardrails item 21: Tolerance interval. One test per guardrail: test_g21_<n>."""
import numpy as np
import pytest
from fastapi.testclient import TestClient
from scipy import stats

from app.errors import InsufficientData
from app.main import app
from app.spc import basic_stats
from tests.fakes import FakeRepo
from tests.fixtures import SAMPLE_A

URL = "/api/v1/parameters/1/stats/tolerance-interval"
Q = {"from": "2026-01-01T00:00:00Z", "to": "2026-01-02T00:00:00Z", "machine_id": "M1", "product_id": "P1"}
SKEWED = np.random.default_rng(2).lognormal(0.0, 1.0, 600)


def _get(monkeypatch, values, params=None, **overrides):
    fake = FakeRepo(monkeypatch, values=values)
    fake.parameter_overrides = overrides
    monkeypatch.setenv("APP_CONFIG", '{"GOOD_QUALITY_CODES": [192], "MAX_ROWS": 200000}')
    with TestClient(app) as c:
        return c.get(URL, params={**Q, **(params or {}), "to": "2027-12-31T00:00:00Z"})


def test_g21_1(monkeypatch):
    r = _get(monkeypatch, [1.0, 2.0, 3.0, 4.0])
    assert r.status_code == 422 and r.json()["n_found"] == 4 and r.json()["n_required"] == 5
    for params in ({"coverage": "0"}, {"coverage": "1"}, {"confidence": "-1"}, {"coverage": "99"}, {"confidence": "95"}, {"coverage": "nan"}):
        r = _get(monkeypatch, SAMPLE_A, params)
        assert r.status_code == 400 and r.json()["code"] == "INVALID_INPUT", params
    r = _get(monkeypatch, SAMPLE_A, {"coverage": "99"})
    assert "percentage" in r.json()["detail"] and "0.99" in r.json()["detail"]


def test_g21_2(monkeypatch):
    d = _get(monkeypatch, SKEWED[:100]).json()["data"]
    assert d["normality_warning"] is True and d["distribution_free_available"] is False and d["distribution_free_min_n"] == 473
    r = _get(monkeypatch, SKEWED[:100], {"method": "distribution_free"})
    assert r.status_code == 422 and r.json()["n_found"] == 100 and r.json()["n_required"] == 473     # the required n is named
    r = _get(monkeypatch, SKEWED[:500], {"method": "distribution_free"})
    d = r.json()["data"]
    assert r.status_code == 200 and d["k_method"] == "distribution_free" and d["k"] is None
    assert d["lower"] == float(SKEWED[:500].min()) and d["upper"] == float(SKEWED[:500].max()) and d["distribution_free_available"] is True
    assert basic_stats.distribution_free_min_n(0.99, 0.95) == 473


def test_g21_3(monkeypatch):
    x = np.array(SAMPLE_A)
    r = basic_stats.tolerance_interval(x, 0.99, 0.95, "auto", lsl=8.0, usl=None, is_one_sided=True)
    k1 = float(stats.nct.ppf(0.95, 9, stats.norm.ppf(0.99) * np.sqrt(10)) / np.sqrt(10))
    assert r.k_method == "one_sided_noncentral_t" and r.k == pytest.approx(k1, rel=1e-9)
    assert r.lower == pytest.approx(x.mean() - k1 * x.std(ddof=1), rel=1e-9) and r.upper is None
    two = basic_stats.tolerance_interval(x, 0.99, 0.95, "auto", lsl=8.0, usl=19.0, is_one_sided=False)
    assert two.k != r.k and two.k_method == "exact_iso16269_6" and two.upper is not None          # the two-sided factor is not reused
    u = basic_stats.tolerance_interval(x, 0.99, 0.95, "auto", lsl=None, usl=19.0, is_one_sided=True)
    assert u.lower is None and u.upper == pytest.approx(x.mean() + k1 * x.std(ddof=1), rel=1e-9)
    d = _get(monkeypatch, SAMPLE_A, LSL=8.0, USL=None, IS_ONE_SIDED=True).json()["data"]
    assert d["k_method"] == "one_sided_noncentral_t" and d["upper"] is None and d["lower"] is not None


def test_g21_4(monkeypatch):
    d = _get(monkeypatch, SAMPLE_A, LSL=None, USL=None, IS_ONE_SIDED=False).json()["data"]
    assert d["inside_spec"] is None and d["reason_code"] == "SPEC_LIMITS_MISSING"
    for lsl, usl in ((19.0, 8.0), (8.0, 8.0)):
        r = _get(monkeypatch, SAMPLE_A, LSL=lsl, USL=usl, IS_ONE_SIDED=False)
        assert r.status_code == 409 and r.json()["code"] == "INVALID_SPEC_LIMITS"


def test_g21_5(monkeypatch):
    x = np.array(SAMPLE_A)
    ok = basic_stats.tolerance_interval(x, 0.99, 0.95, "exact")
    assert ok.method_fallback is False and ok.k_method == "exact_iso16269_6"
    # a failing integration: Howe's value is used and the response says so
    monkeypatch.setattr(basic_stats, "tolerance_factor_exact", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("no convergence")))
    r = basic_stats.tolerance_interval(x, 0.99, 0.95, "exact")
    assert r.method_fallback is True and r.k_method == "howe" and r.k == r.k_howe and r.k_exact is None
    # a time budget stops the integration
    monkeypatch.undo()
    with pytest.raises(TimeoutError):
        basic_stats.tolerance_factor_exact(10, 0.99, 0.95, budget_seconds=0.0)
    r = basic_stats.tolerance_interval(x, 0.99, 0.95, "exact", budget_seconds=0.0)
    assert r.method_fallback is True and r.k_method == "howe"
    # not a fallback when Howe was the requested method anyway
    assert basic_stats.tolerance_interval(x, 0.99, 0.95, "howe", budget_seconds=0.0).method_fallback is False


def test_g21_6(monkeypatch):
    from app import executor
    seen = {}
    real = executor.run_heavy

    async def spy(fn, *args):
        seen["heavy"] = fn.__name__
        return await real(fn, *args)

    monkeypatch.setattr(executor, "run_heavy", spy)
    d = _get(monkeypatch, SAMPLE_A, {"method": "exact"})
    assert d.status_code == 200 and seen.get("heavy") == "tolerance_interval"                    # the exact integration runs in the process pool
    seen.clear()
    d = _get(monkeypatch, SKEWED[:100], {"method": "howe"})
    assert d.status_code == 200 and "heavy" not in seen                                          # cheap path stays on the threadpool
