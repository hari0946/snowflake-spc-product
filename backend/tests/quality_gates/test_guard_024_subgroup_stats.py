"""Guardrails item 24: Subgroup mean, range and standard deviation. One test per guardrail: test_g24_<n>."""
import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from app.main import app
from app.spc import subgroups as sg
from tests.fakes import FakeRepo

URL = "/api/v1/parameters/1/subgroup-stats"
Q = {"from": "2026-01-01T00:00:00Z", "to": "2026-01-02T00:00:00Z", "machine_id": "M1", "product_id": "P1"}


def _get(monkeypatch, values, size):
    FakeRepo(monkeypatch, values=values)
    with TestClient(app) as c:
        return c.get(URL, params={**Q, "subgroup_size": size})


def test_g24_1(monkeypatch):
    vals = [10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0, 17.0, 18.0, 19.0, 7.0]       # last subgroup holds the single reading 7
    d = _get(monkeypatch, vals, 5).json()["data"]
    last = d["points"][-1]
    assert last["n"] == 1 and last["xbar"] == 7.0 and last["r"] is None and last["s"] is None
    assert last["hollow"] is True and d["points"][0]["hollow"] is False


def test_g24_2(monkeypatch):
    t = pd.date_range("2026-01-01", periods=19, freq="min")
    keys = [1] * 5 + [2] * 5 + [3] * 4 + [4] * 5
    r = sg.subgroup_mean_range_and_standard_deviation(np.arange(19, dtype=float), keys, t)
    assert [p.n for p in r.points] == [5, 5, 4, 5] and r.has_unequal_n is True
    assert [p.hollow for p in r.points] == [False, False, True, False]
    same = sg.subgroup_mean_range_and_standard_deviation(np.arange(10, dtype=float), [1] * 5 + [2] * 5, t[:10])
    assert same.has_unequal_n is False


def test_g24_3(monkeypatch):
    # NaN readings are dropped, the subgroup size is recomputed, and the drops are counted
    vals = [1.0, 2.0, float("nan"), 4.0, 5.0, 6.0, float("inf"), 8.0, 9.0, 10.0]
    r = _get(monkeypatch, vals, 4)
    d, m = r.json()["data"], r.json()["meta"]
    assert r.status_code == 200 and m["n_null"] == 2 and m["n_used"] == 8
    assert [p["n"] for p in d["points"]] == [4, 4] and all(np.isfinite(p["xbar"]) and np.isfinite(p["r"]) for p in d["points"])
    # an all-NaN window gives no empty subgroup and no zero division
    r = _get(monkeypatch, [float("nan")] * 4, 4)
    assert r.status_code == 422 and r.json()["code"] == "INSUFFICIENT_DATA"
    t = pd.date_range("2026-01-01", periods=3, freq="min")
    out = sg.subgroup_mean_range_and_standard_deviation([1.0, 2.0, 3.0], ["a", "a", None], t)
    assert [p.n for p in out.points] == [2]                                      # the unkeyed reading forms no subgroup


def test_g24_4(monkeypatch):
    t = pd.date_range("2026-01-01", periods=3, freq="min")
    out = sg.subgroup_mean_range_and_standard_deviation([5.0, 6.0, 8.0], ["a", "a", "b"], t)
    assert out.points[1].n == 1 and out.points[1].s is None and out.points[1].s != 0     # null, never 0 (divisor n - 1 = 0)
    assert out.points[0].s == np.std([5.0, 6.0], ddof=1)
    r = _get(monkeypatch, [5.0, 6.0, 8.0], 2).json()["data"]
    assert r["points"][1]["s"] is None and r["points"][1]["r"] is None


def test_g24_5(monkeypatch):
    d = _get(monkeypatch, [float(i) for i in range(11)] + [float(i) for i in range(12)], 11).json()["data"]
    assert d["points"][0]["n"] == 11 and d["points"][0]["range_not_recommended"] is True
    assert d["points"][0]["r"] == 10.0                                           # still computed
    d = _get(monkeypatch, [float(i) for i in range(10)], 10).json()["data"]
    assert d["points"][0]["range_not_recommended"] is False
