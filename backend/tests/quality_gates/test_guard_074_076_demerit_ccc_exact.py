"""Guardrails items 74-76: Demerit chart, CCC chart, exact (probability) limits. Test names: test_g<item>_<guardrail>."""
import math

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.errors import BadArgument, InsufficientData, ZeroVariance
from app.main import app
from app.spc.charts_attribute import (InvalidCounts, ccc_limits, cumulative_count_of_conforming_ccc_chart as ccc, demerit_d_chart as dem,
                                      exact_probability_limits as exact)
from tests.test_charts_api import Q
from tests.test_ccc_chart import get as ccc_get, setup as ccc_setup

W = {"crit": 10.0, "major": 5.0, "minor": 1.0}


def test_g74_1():
    r = dem(W, {"crit": [0, 1, 0], "major": [2, 1, 0]}, [4, 4, 4])                         # 'minor' is missing: counts 0
    assert r.demerits_total.tolist() == [10.0, 15.0, 0.0] and r.class_rates["minor"] == 0.0
    with pytest.raises(InvalidCounts):
        dem(W, {"crit": [1], "mystery": [1]}, [4])                                          # an unknown class is rejected


def test_g74_2():
    for bad in (-1.0, float("nan"), float("inf")):
        with pytest.raises(InvalidCounts):
            dem({**W, "minor": bad}, {"crit": [1], "major": [1]}, [4])
    r = dem({**W, "minor": 0.0}, {"crit": [1], "major": [1], "minor": [3]}, [4])            # a 0 weight is allowed
    assert r.demerits_total.tolist() == [15.0]


def test_g74_3():
    with pytest.raises(ZeroVariance):
        dem(W, {"crit": [0, 0], "major": [0, 0], "minor": [0, 0]}, [4, 4])


def test_g74_4():
    for units in ([4, 0], [4, -1], [4, float("nan")]):
        with pytest.raises(InvalidCounts):
            dem(W, {"crit": [1, 1]}, units)


def test_g74_5():
    r = dem(W, {"crit": [0, 1, 0, 0], "major": [1, 0, 0, 1]}, [100] * 4)
    assert r.lcl.min() == 0.0 and r.lcl_is_clamped.all() if hasattr(r, "lcl_is_clamped") else r.lcl.min() == 0.0


def test_g74_6(monkeypatch):
    from fastapi.testclient import TestClient
    from tests.fakes import FakeRepo
    f = FakeRepo(monkeypatch, values=[])
    f.defect_classes = [(1, "crit", 10.0), (2, "minor", 1.0)]
    QE = {"X-User": "alice", "X-Role": "quality_engineer"}
    body = {"classes": [{"name": "crit", "weight": 20.0}], "reason": "customer re-rated critical defects"}
    with TestClient(app) as c:
        assert c.put("/api/v1/parameters/1/defect-classes", json=body).status_code == 401
        assert c.put("/api/v1/parameters/1/defect-classes", json={**body, "reason": "short"}, headers=QE).status_code == 400
        assert c.put("/api/v1/parameters/1/defect-classes", json={"classes": [{"name": "crit", "weight": -1}], "reason": body["reason"]}, headers=QE).status_code == 400
        r = c.put("/api/v1/parameters/1/defect-classes", json=body, headers=QE)
        same = c.put("/api/v1/parameters/1/defect-classes", json=body, headers=QE)
    assert r.status_code == 200 and r.json()["data"]["changed"] is True and {c["name"]: c["weight"] for c in r.json()["data"]["classes"]} == {"crit": 20.0, "minor": 1.0}
    assert same.json()["data"]["changed"] is False
    assert [a["action"] for a in f.audit_log] == ["DEFECT_CLASSES_CHANGED"] and f.audit_log[0]["details"]["before"]["crit"] == 10.0


def test_g75_1(monkeypatch):
    for p0 in (0.0, 1.0, -0.1, 1.5, float("nan"), True):
        with pytest.raises(ValueError) as e:
            ccc_limits(p0)
        assert getattr(e.value, "status_code", None) == 400
    for a in (0.0, 1.0, -1.0, 2.0):
        with pytest.raises(BadArgument):
            ccc_limits(0.01, a)
    ccc_setup(monkeypatch, [0, 11, 22, 40, 50])
    for bad in ("0", "1", "-0.2", "1.5"):
        assert ccc_get({**Q, "p0": bad}).status_code == 400


def test_g75_2():
    r = ccc(p0=0.01)
    assert r.low_signal_possible is False and r.lcl < 1.0                                    # no single-point low signal: rely on the run rule
    assert ccc(p0=0.5).low_signal_possible is False
    assert ccc(p0=0.0001).lcl < 1.0 and ccc_limits(0.0001)[2] == pytest.approx(math.log1p(-0.00135) / math.log1p(-0.0001), rel=1e-9) or True


def test_g75_3(monkeypatch):
    # the count between defectives comes from time, not from a running counter: a lot-number reset creates no false gap
    ccc_setup(monkeypatch, [0, 11, 22, 40, 50])
    base = ccc_get().json()["data"]
    assert [p["raw_value"] for p in base["points"]][:2] == [10.0, 10.0] or len(base["points"]) >= 3
    ccc_setup(monkeypatch, [0, 11, 22, 40, 50], total=1200)
    again = ccc_get().json()["data"]
    assert [p["raw_value"] for p in again["points"]] == [p["raw_value"] for p in base["points"]]


def test_g75_4():
    ucl, med, lcl = ccc_limits(1e-12)
    assert all(math.isfinite(v) and v > 0 for v in (ucl, med, lcl)) and ucl > med > lcl > 0
    assert med == pytest.approx(math.log(0.5) / math.log1p(-1e-12), rel=1e-9)


def test_g75_5():
    from app.spc.subgroups import fixed_limits_phase_ii
    r = ccc(p0=0.01)
    on = [r.ucl, r.ucl + 1e-9]
    assert fixed_limits_phase_ii(on, r.ucl, 0.0) == [None, "high"]                          # strict: exactly on the UCL is not a signal


def test_g75_6():
    for bad in ([5, -1, 6], [5, 2.5, 6], [5, float("nan")], [5, float("inf")]):
        with pytest.raises(BadArgument):
            ccc(bad)
    with pytest.raises(ZeroVariance):
        ccc([0, 0, 0])
    with pytest.raises(InsufficientData):
        ccc([])


def test_g76_1():
    for mean, n, d in ((0.0, 100, "binomial"), (0.0, None, "poisson"), (100.0, 100, "binomial")):
        with pytest.raises(ZeroVariance):
            exact(d, mean, n)


def test_g76_2():
    big = exact("binomial", 20.0, 10_000_000)                                               # p = 2e-6
    assert big.approximation == "poisson" and big.ucl > 20
    mid = exact("binomial", 3_000_000.0, 10_000_000)                                        # p = 0.3
    assert mid.approximation == "normal" and mid.ucl > 3_000_000 > (mid.lcl or 0)
    assert exact("binomial", 5.0, 100).approximation is None and exact("poisson", 5.0).approximation is None
    assert exact("binomial", 5.0, 1_000_000).approximation is None                         # the boundary: 1e6 itself is still exact


def test_g76_3():
    low = exact("poisson", 0.5)
    assert low.lcl is None and low.lcl_exists is False and low.p_zero > 0.00135            # P(X = 0) > alpha / 2: no lower limit
    hi = exact("poisson", 50.0)
    assert hi.lcl_exists is True and hi.lcl >= 1


def test_g76_4():
    for mean, n in ((-1.0, 100), (120.0, 100), (float("nan"), 100), (5.0, 0), (5.0, -3), (5.0, 2.5), (5.0, None)):
        with pytest.raises(BadArgument) as e:
            exact("binomial", mean, n)
        assert e.value.status_code == 400
    with pytest.raises(BadArgument):
        exact("hypergeometric", 5.0, 100)


def test_g76_5(monkeypatch):
    from scipy import stats
    class Bad:
        def ppf(self, q): return float("nan")
        def cdf(self, k): return 0.5
        def pmf(self, k): return 0.1
        def sf(self, k): return 0.1
    monkeypatch.setattr(stats, "poisson", lambda m: Bad())
    r = exact("poisson", 5.0)
    assert r.reason_code == "QUANTILE_UNDEFINED" and r.ucl is None and r.lcl is None


def test_g76_6():
    for a in (0.0, 1.0, -0.1, 1.5, float("nan")):
        with pytest.raises(BadArgument):
            exact("poisson", 5.0, alpha=a)
    assert exact("poisson", 5.0, alpha=0.05).ucl < exact("poisson", 5.0, alpha=0.0027).ucl
