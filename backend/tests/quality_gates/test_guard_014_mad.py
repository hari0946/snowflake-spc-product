"""Guardrails item 14: Median absolute deviation. One test per guardrail: test_g14_<n>."""
import numpy as np
from fastapi.testclient import TestClient

from app.main import app
from app.spc import basic_stats, distribution_checks as dc
from tests.fakes import FakeRepo

URL = "/api/v1/parameters/1/stats/mad"
Q = {"from": "2026-01-01T00:00:00Z", "to": "2026-01-02T00:00:00Z", "machine_id": "M1", "product_id": "P1"}
MAD0 = [5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 12.0]       # more than half equal the median


def _get(monkeypatch, values):
    FakeRepo(monkeypatch, values=values)
    with TestClient(app) as c:
        return c.get(URL, params=Q)


def test_g14_1(monkeypatch):
    for vals in ([], [1.0, 2.0, 3.0]):
        r = _get(monkeypatch, vals)
        assert r.status_code == 422 and r.json()["code"] == "INSUFFICIENT_DATA" and r.json()["n_required"] == 4
    assert _get(monkeypatch, [1.0, 2.0, 3.0, 9.0]).status_code == 200


def test_g14_2(monkeypatch):
    d = _get(monkeypatch, MAD0).json()["data"]
    assert d["mad"] == 0.0 and d["robust_sigma"] == 0.0
    assert d["ratio_s_to_robust"] is None and d["reason_code"] == "MAD_ZERO"
    # the modified z-score switches to the mean-absolute-deviation form: no division by zero, no NaN
    r = dc.modified_z_score(MAD0, 3.5)
    assert r["mad"] == 0.0 and r["scale_used"] == "mean_ad"
    assert all(np.isfinite(p["m"]) for p in r["points"]) and r["n_flagged"] == 1
    assert [p["flagged"] for p in r["points"]][-1] is True
    r = dc.modified_z_score([5.0] * 12, 3.5)                                      # both scales zero: no scores at all, no crash
    assert r["points"] == [] and r["scale_used"] is None


def test_g14_3():
    x = [1.0, 2.0, 4.0, 10.0]                                                    # even n: medians are midpoints
    r = basic_stats.median_absolute_deviation_mad(x)
    assert r.median == 3.0                                                       # (2 + 4) / 2
    assert r.mad == 1.5                                                          # |dev| = 2, 1, 1, 7 -> sorted 1, 1, 2, 7 -> (1 + 2) / 2
    assert abs(r.robust_sigma - 1.5 * basic_stats.MAD_TO_SIGMA) < 1e-12


def test_g14_4(monkeypatch):
    r = _get(monkeypatch, [1.0, 2.0, float("nan"), 4.0, 10.0, float("inf")])
    d, m = r.json()["data"], r.json()["meta"]
    assert r.status_code == 200 and d["n"] == 4 and d["median"] == 3.0 and d["mad"] == 1.5 and m["n_null"] == 2
